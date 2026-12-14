#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Architecture 3 — RAG-Anchored Section Routing Pipeline
========================================================================================
- Purpose:
    A clever, token-efficient hybrid extraction pipeline that avoids dumping noisy
    full-text PDFs while solving the cross-section context loss of blind chunking.

- Pipeline Stages:
    1. Structural Section Routing (0 LLM tokens):
       Uses `extract_semantic_sections` (PyMuPDF) to keep only high-signal sections
       (Abstract, Study Area & Methods, Results & Findings), discarding References,
       Acknowledgments, and noisy boilerplate (~50-60% token reduction).
    2. Dynamic kNN Few-Shot Anchoring (TF-IDF over 908 Train Papers):
       Retrieves the Top-2 most similar training papers for each Dev document and
       injects their Gold JSON labels as formatting and convention anchors (teaches
       Auen->Fließende Gewässer, collective Latin terms, and sparse-field restraint).
    3. Single Focused Extraction Call:
       Runs 1 precision-focused call with full field guidelines + 46/67 term enums
       using `RobustOpenAICompatClient` (with exponential backoff & checkpointing).
    4. Deterministic Schema Normalization & Micro-Cleanup:
       Normalizes enums, enforces collective-term '-' rules, and packages CodaBench ZIP.

- Expected Runtime:
    100 API calls total (~5-10 min with `deepseek-v4.1-flash-1017` on SAIA, ~45 min
    with `hu-reasoning` on HU Bridge).
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import (
    evaluate_predictions,
    load_jsonl_by_id,
    print_report,
    save_reproducible_run,
)
from src.models.architectures.llm_parallel_chunking import (
    extract_grobid_chunks,
    micronormalize_taxon_name,
    verify_verbatim_quote,
)
from src.models.architectures.llm_sections_pipeline import (
    RobustOpenAICompatClient,
    extract_semantic_sections,
)
from src.models.architectures.llm_zeroshot_guidelines import (
    DryRunMockClient,
    PROVIDERS,
    SYSTEM_PROMPT,
    extract_json_block,
    format_field_spec,
    load_field_spec,
    normalize_prediction,
)
from src.models.base_models.majority_baseline import fit_majority_model

MODEL_BASE_ID = "llm_rag_sections"
CATEGORY = "architectures"
SEED = 42


def _load_corpus_text(zot_id: str, rec: dict[str, Any], text_dir: Path, first_pages: bool = False) -> str:
    """Loads pre-parsed text if available, otherwise falls back to title + abstract.

    `first_pages` (OFAT --knn-real-text): also looks for the cached first-pages file
    `<id>_p2.txt`. Without it the helper only finds `<id>.txt`, which the Train cache
    does not store - so every Train paper fell back to its TITLE (~110 chars; the gold
    records carry no abstract). That is the behaviour every existing baseline was run
    with; the flag makes real-text retrieval testable without moving those baselines.
    """
    names = (f"{zot_id}_p2.txt", f"{zot_id}.txt") if first_pages else (f"{zot_id}.txt",)
    for name in names:
        txt_file = text_dir / name
        if txt_file.exists():
            return txt_file.read_text(encoding="utf-8", errors="ignore")[:12000]
    return f"{rec.get('bibtex_title') or ''} {rec.get('bibtex_abstractNote') or ''}".strip()


class TrainKNNRetriever:
    """Lightweight TF-IDF retriever over the 908 training papers for dynamic few-shot."""

    def __init__(
        self,
        train_records: dict[str, dict[str, Any]],
        train_text_dir: Path,
        detox_rag: bool = False,
        bilingual_knn: bool = False,
        doctype_knn: bool = False,
        real_train_text: bool = False,
        near_dup_threshold: float = 0.0,
    ):
        self.train_ids = sorted(train_records.keys())
        self.train_records = train_records
        self.detox_rag = detox_rag
        self.doctype_knn = doctype_knn
        self.real_train_text = real_train_text
        # Near-duplicate guard for train-split scoring (0.0 = off): neighbours whose
        # cosine similarity to the query reaches this value are skipped. A by-title or
        # by-first-page twin (same study, preprint, series volume) would hand its gold
        # labels to the model. Measured rate on the Train-300 sample: 0 of 300 papers
        # in title space, 1 of 300 in first-page space.
        self.near_dup_threshold = float(near_dup_threshold)
        self.is_article = np.array(
            [str(train_records[zid].get("bibtex_type") or "").strip().lower() == "article" for zid in self.train_ids],
            dtype=bool,
        )
        docs = [
            _load_corpus_text(zid, train_records[zid], train_text_dir, first_pages=real_train_text)
            for zid in self.train_ids
        ]
        if detox_rag or bilingual_knn:
            # Bilingual char n-grams match both German/English text and Latin taxon stems
            self.vectorizer = TfidfVectorizer(
                max_features=20000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
            )
        else:
            self.vectorizer = TfidfVectorizer(max_features=15000, stop_words="english", sublinear_tf=True)
        self.train_matrix = self.vectorizer.fit_transform(docs)

    def retrieve_top_k(
        self,
        query_text: str,
        k: int = 2,
        exclude_id: str | None = None,
        query_bibtex_type: str | None = None,
    ) -> list[dict[str, Any]]:
        q_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(q_vec, self.train_matrix).ravel()
        if exclude_id and exclude_id in self.train_ids:
            # Required when scoring train-split papers: never retrieve the paper itself.
            sims[self.train_ids.index(exclude_id)] = -1e9
        if exclude_id and self.near_dup_threshold > 0:
            # Near-duplicate guard: drop every neighbour that is a near-twin of the query
            # paper, not only the paper itself.
            sims[sims >= self.near_dup_threshold] = -1e9
        if self.doctype_knn and query_bibtex_type is not None and k >= 2:
            # Stratum-aware retrieval: reserve k-1 slots for the same article/non-article
            # document regime and 1 slot for the best remaining topical match globally.
            q_is_article = str(query_bibtex_type).strip().lower() == "article"
            same_mask = self.is_article == q_is_article
            same_scores = np.where(same_mask, sims, -1e9)
            n_same = k - 1
            same_top = [int(i) for i in np.argsort(-same_scores)[:n_same] if same_scores[int(i)] > -1e8]
            chosen = list(same_top)
            for idx in np.argsort(-sims):
                i_int = int(idx)
                if i_int not in chosen and sims[i_int] > -1e8:
                    chosen.append(i_int)
                    if len(chosen) >= k:
                        break
            top_idx = chosen[:k]
        else:
            top_idx = [int(i) for i in np.argsort(-sims)[:k]]
        examples = []
        for idx in top_idx:
            zid = self.train_ids[int(idx)]
            rec = self.train_records[zid]
            taxa_val = rec.get("taxa", [])
            if self.detox_rag and isinstance(taxa_val, list):
                # Strip specific species names from anchors to prevent copying neighbor taxa
                taxa_val = [
                    {"species_group": t.get("species_group"), "collective_term": t.get("collective_term")}
                    for t in taxa_val
                    if isinstance(t, dict) and t.get("species_group")
                ]
            gold_compact = {
                "habitat": rec.get("habitat", []),
                "biodiversity_level": rec.get("biodiversity_level", []),
                "ecosystem_type": rec.get("ecosystem_type", []),
                "taxa": taxa_val,
                "ecosystem_service": rec.get("ecosystem_service", []),
            }
            examples.append(
                {
                    "title": str(rec.get("bibtex_title") or "")[:180],
                    "bibtex_type": str(rec.get("bibtex_type") or "unknown"),
                    "gold_json": gold_compact,
                }
            )
        return examples


def _section_role_weight(name: str) -> float:
    """Assigns generic role weights (Methods/Results prioritized over Intro/Background)."""
    low = name.lower()
    if any(k in low for k in ("method", "study area", "material", "untersuchungsgebiet", "erhebung")):
        return 0.35
    if any(k in low for k in ("result", "ergebnis", "finding", "befund")):
        return 0.35
    if any(k in low for k in ("abstract", "title")):
        return 0.15
    if any(k in low for k in ("discussion", "diskussion", "conclusion", "fazit")):
        return 0.15
    if any(k in low for k in ("intro", "einleitung", "background", "hintergrund")):
        return 0.10
    return 0.20


def build_rag_user_prompt(
    rec: dict[str, Any],
    sections: list[dict[str, Any]],
    few_shot_examples: list[dict[str, Any]],
    field_spec: dict[str, Any],
    max_total_chars: int = 16000,
    role_budget: bool = False,
    evidence_gates: bool = False,
    full_text: bool = False,
    focus_prompt: bool = False,
    train_rates_note: str = "",
    self_check_reasoning: bool = False,
    per_label_quotes: bool = False,
    eco_category_map_str: str = "",
    level_systematics_v2: bool = False,
) -> str:
    """Builds a compact, RAG-anchored user prompt with filtered sections and few-shot gold."""
    title = str(rec.get("bibtex_title") or "").strip()

    # 1. Condense few-shot anchors
    examples_block = []
    for i, ex in enumerate(few_shot_examples, 1):
        examples_block.append(
            f"Example {i} (Title: {ex['title']}):\n{json.dumps(ex['gold_json'], ensure_ascii=False)}"
        )
    examples_str = "\n\n".join(examples_block)

    # 2. Pack semantic sections (untruncated when full_text=True)
    sec_blocks = []
    if full_text:
        for sec in sections:
            sec_blocks.append(f"### SECTION: {sec['section_name']}\n{sec['text']}")
    elif role_budget:
        budget_total = 28000
        weights = [_section_role_weight(s["section_name"]) for s in sections]
        w_sum = sum(weights) or 1.0
        for sec, w in zip(sections, weights):
            sec_cap = max(2500, int(budget_total * (w / w_sum)))
            sec_blocks.append(f"### SECTION: {sec['section_name']}\n{sec['text'][:sec_cap]}")
    else:
        budget_per_sec = max(2500, max_total_chars // max(1, len(sections)))
        for sec in sections:
            sec_blocks.append(f"### SECTION: {sec['section_name']}\n{sec['text'][:budget_per_sec]}")
    doc_text = "\n\n".join(sec_blocks)

    # 3. Term enums reminder (high-leverage E1 finding)
    eco_terms = field_spec["ecosystem_type"]["subfields"]["term"]["values"]
    srv_terms = field_spec["ecosystem_service"]["subfields"]["term"]["values"]
    eco_block = (
        f"ALLOWED ECOSYSTEM_TYPE TERMS BY CATEGORY (pair each term ONLY with its matching category):\n{eco_category_map_str}"
        if eco_category_map_str
        else f"ALLOWED ECOSYSTEM_TYPE.TERM VALUES:\n{json.dumps(eco_terms, ensure_ascii=False)}"
    )

    evidence_note = ""
    if evidence_gates and not per_label_quotes:
        evidence_note = (
            "\n\nEVIDENCE REQUIREMENT FOR SPARSE FIELDS:\n"
            "If you output `ecosystem_service` or `biodiversity_level`, also include an optional "
            "`_evidence` object with short verbatim quotes from the document proving them:\n"
            '`"_evidence": {"ecosystem_service": "<verbatim quote>", "biodiversity_level": ["<verbatim quote>"]}`\n'
            "If no verbatim evidence exists in the text, leave those fields as [].\n"
        )

    if focus_prompt:
        task_instruction = (
            "Extract what THIS document is mainly about (applies to ALL document types: empirical studies, "
            "reports, guidelines, policy papers, and books — never leave fields empty just because it is not a study; "
            "ignore mere background citations). Output at most 10 focal taxa."
            f"{train_rates_note}"
        )
    else:
        task_instruction = "Extract the main studied/focused attributes of THIS document (ignore background citations)."

    reasoning_note = ""
    if self_check_reasoning:
        reasoning_note = (
            "\n\nTAXA SPELLING & REASONING SELF-CHECK (R7 + S1-S5):\n"
            "- Scientific names WITHOUT author names/years (e.g. 'Fagus sylvatica', NOT 'Fagus sylvatica L.').\n"
            "- If only genus is known, write 'Genus spp.' (with period). At most 10 focal taxa; if >10, give higher group(s).\n"
            "- German names capitalized with normal German spelling (e.g. 'Rot-Buche').\n"
            "- Before final fields, include a compact `\"reasoning\"` string (max 120 words): "
            "'S1 (habitat/eco): ... S2 (taxa): ... S3 (bio_level): ... S4 (services): ... "
            "S5 (self-check: verify allowed list, main subject, exact text support; drop failures).' "
        )

    output_note = " Return a single valid JSON object matching the schema."
    if per_label_quotes:
        output_note = (
            "\n\nOUTPUT FORMAT (PER-LABEL VERBATIM QUOTES):\n"
            "Every single label MUST carry a verbatim `\"quote\"` (3 to 60 words copied character-by-character from TARGET DOCUMENT above).\n"
            "Return ONE JSON object only:\n"
            '{"reasoning": "S1: ... S2: ... S3: ... S4: ... S5: ...", "labels": ['
            '{"field": "habitat", "value": "<allowed>", "quote": "<3-60 words>"}, '
            '{"field": "ecosystem_type", "category": "<allowed>", "term": "<allowed or null>", "quote": "<3-60 words>"}, '
            '{"field": "biodiversity_level", "value": "<allowed>", "quote": "<3-60 words>"}, '
            '{"field": "taxa", "species_group": "<allowed>", "scientific_name": "<name or null>", "german_name": "<name or null>", "collective_term": false, "quote": "<3-60 words>"}, '
            '{"field": "ecosystem_service", "category": "<allowed>", "term": "<allowed or null>", "quote": "<3-60 words>"}'
            "]}"
        )

    lvl_sys_note = ""
    if level_systematics_v2:
        lvl_sys_note = (
            "\n\nBIODIVERSITY_LEVEL SYSTEMATICS:\n"
            "- Only output allowed `biodiversity_level` values directly studied or evaluated:\n"
            "  * `Artenvielfalt`: species richness, species numbers, Shannon/Simpson diversity, red-list species.\n"
            "  * `Zusammensetzung der Artengemeinschaft`: species composition, community structure, turnover, beta-diversity.\n"
            "  * `Habitatdiversität`: diversity/heterogeneity of habitats, biotopes, or landscapes.\n"
            "  * `Strukturelle Diversität`: structural complexity (vegetation layers, deadwood, canopy structure).\n"
            "  * `Funktionelle Diversität`: functional traits, functional groups, trophic guilds.\n"
            "  * `Genetische Diversität`: genetic diversity, alleles, haplotypes, DNA/population genetics.\n"
            "  * `Phylogenetische Diversität`: phylogenetic diversity, evolutionary distinctiveness.\n"
            "- A paper can legitimately study MULTIPLE levels (e.g. `Artenvielfalt` AND `Zusammensetzung der Artengemeinschaft`).\n"
        )

    return (
        f"SIMILAR ANNOTATED EXAMPLES (follow their exact label conventions & sparsity; NEVER copy taxa from examples):\n"
        f"{examples_str}\n\n"
        f"{eco_block}\n\n"
        f"ALLOWED ECOSYSTEM_SERVICE.TERM VALUES:\n{json.dumps(srv_terms, ensure_ascii=False)}\n\n"
        f"TARGET DOCUMENT\n"
        f"Title: {title}\n\n"
        f"{doc_text}\n\n"
        f"{task_instruction}"
        f"{lvl_sys_note}{reasoning_note}{evidence_note}{output_note}"
    )


_DOCLING_CONVERTER: Any = None


def _get_docling_converter() -> Any:
    """Lazily initializes one Docling DocumentConverter (no OCR, fast CPU)."""
    global _DOCLING_CONVERTER
    if _DOCLING_CONVERTER is None:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True, document_timeout=120.0)
        _DOCLING_CONVERTER = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )
    return _DOCLING_CONVERTER


def _split_markdown_to_sections(
    md_text: str,
    zot_id: str,
    rec: dict[str, Any],
    pdf_dir: Path,
) -> list[dict[str, Any]]:
    """Splits Markdown by headings, strips References/Appendices, and groups into <= 4 blocks."""
    if not md_text.strip():
        return extract_semantic_sections(zot_id, rec, pdf_dir)

    stop_re = re.compile(
        r"^(references|bibliography|literatur(?:verzeichnis)?|acknowledg?ments?|danksagung|appendix|anhang)\b",
        re.IGNORECASE,
    )
    raw_sections: list[tuple[str, str]] = []
    cur_head = "Abstract & Introduction"
    cur_lines: list[str] = []
    for line in md_text.splitlines():
        m = re.match(r"^#{1,3}\s+(.*)$", line.strip())
        if m:
            body = "\n".join(cur_lines).strip()
            if len(body) > 100:
                raw_sections.append((cur_head, body))
            cur_head = m.group(1).strip()
            cur_lines = []
            if stop_re.match(cur_head):
                break
        else:
            cur_lines.append(line)
    else:
        body = "\n".join(cur_lines).strip()
        if len(body) > 100:
            raw_sections.append((cur_head, body))

    if not raw_sections:
        return extract_semantic_sections(zot_id, rec, pdf_dir)

    if len(raw_sections) <= 4:
        return [{"section_name": h[:60], "text": t} for h, t in raw_sections]

    step = max(1, (len(raw_sections) + 3) // 4)
    grouped: list[dict[str, Any]] = []
    for i in range(0, len(raw_sections), step):
        chunk = raw_sections[i : i + step]
        names = " / ".join(h[:25] for h, _ in chunk)
        text = "\n\n".join(f"## {h}\n{t}" for h, t in chunk)
        grouped.append({"section_name": names[:60], "text": text})
    return grouped[:4]


def extract_markdown_cached_sections(
    zot_id: str,
    rec: dict[str, Any],
    pdf_dir: Path,
    cache_subdir: str,
    convert_fn: Any = None,
) -> list[dict[str, Any]]:
    """Loads cached Markdown from `data/parsed_text/<cache_subdir>/` or runs `convert_fn`."""
    cache_dir = pdf_dir.parent.parent / "parsed_text" / cache_subdir
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{zot_id}.md"
    pdf_path = pdf_dir / f"{zot_id}.pdf"

    md_text = ""
    if cache_file.exists():
        md_text = cache_file.read_text(encoding="utf-8", errors="ignore")
    elif convert_fn is not None and pdf_path.exists():
        try:
            md_text = convert_fn(pdf_path)
            if md_text.strip():
                cache_file.write_text(md_text, encoding="utf-8")
        except Exception as exc:
            print(f"[{cache_subdir} fallback for {zot_id}: {exc}]", flush=True)

    return _split_markdown_to_sections(md_text, zot_id, rec, pdf_dir)


def extract_docling_sections(
    zot_id: str,
    rec: dict[str, Any],
    pdf_dir: Path,
) -> list[dict[str, Any]]:
    """Uses cached Docling Markdown (`docling_dev/` or `docling_train/`) or runs Docling on the fly."""
    cache_subdir = "docling_train" if pdf_dir.name == "train" else "docling_dev"
    return extract_markdown_cached_sections(
        zot_id,
        rec,
        pdf_dir,
        cache_subdir,
        lambda p: _get_docling_converter().convert(str(p)).document.export_to_markdown(),
    )


def extract_minh_json_sections(
    zot_id: str,
    rec: dict[str, Any],
    pdf_dir: Path,
) -> list[dict[str, Any]]:
    """Builds sections from Minh's full Docling JSON (`data/processed/docling/dev/`).

    Walks the document body in reading order, starts a new section on every
    `section_header`, and prefixes text with `[page N]` markers when the page
    changes (same markers Minh's own pipeline uses for quote tracing).
    Footers are skipped; over-long section lists are grouped into <= 4 blocks.
    Falls back to the AutoParser router when the JSON is missing or unreadable.
    """
    try:
        doc = json.loads(
            (REPO_ROOT / "data" / "processed" / "docling" / "dev" / f"{zot_id}.json").read_text(
                encoding="utf-8"
            )
        )
        texts = {t.get("self_ref"): t for t in doc.get("texts", []) if isinstance(t, dict)}
        raw_sections: list[tuple[str, list[str]]] = []
        cur_head, cur_lines, cur_page = "Front matter", [], None
        for child in doc.get("body", {}).get("children", []):
            ref = child.get("$ref") if isinstance(child, dict) else None
            item = texts.get(ref) if ref else None
            if not isinstance(item, dict):
                continue
            label = item.get("label")
            if label == "page_footer":
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            if label == "section_header":
                body = " ".join(cur_lines).strip()
                if len(body) > 100:
                    raw_sections.append((cur_head, [body]))
                cur_head = text[:80]
                cur_lines = []
                continue
            prov = item.get("prov") or []
            page = prov[0].get("page_no") if prov and isinstance(prov[0], dict) else None
            if page != cur_page and page is not None:
                cur_lines.append(f"[page {page}]")
                cur_page = page
            cur_lines.append(text)
        tail = " ".join(cur_lines).strip()
        if len(tail) > 100:
            raw_sections.append((cur_head, [tail]))
        if len(raw_sections) <= 4:
            return [{"section_name": h[:60], "text": t[0]} for h, t in raw_sections]
        step = max(1, (len(raw_sections) + 3) // 4)
        grouped: list[dict[str, Any]] = []
        for i in range(0, len(raw_sections), step):
            chunk = raw_sections[i : i + step]
            names = " / ".join(h[:25] for h, _ in chunk)
            text = "\n\n".join(f"## {h}\n{t[0]}" for h, t in chunk)
            grouped.append({"section_name": names[:60], "text": text})
        return grouped[:4]
    except Exception as exc:
        print(f"[minh-json fallback for {zot_id}: {exc}]", flush=True)
        return extract_auto_routed_sections(
            zot_id, rec, pdf_dir, "http://127.0.0.1:8070"
        )


def extract_marker_sections(
    zot_id: str,
    rec: dict[str, Any],
    pdf_dir: Path,
) -> list[dict[str, Any]]:
    """Uses cached Marker Markdown (`marker_dev/` or `marker_train/`), falling back to PyMuPDF if missing."""
    cache_subdir = "marker_train" if pdf_dir.name == "train" else "marker_dev"
    return extract_markdown_cached_sections(zot_id, rec, pdf_dir, cache_subdir, None)


def build_german_vocab(train_records: dict[str, dict[str, Any]]) -> set[str]:
    """Collects every german_name the database ever used (train gold only)."""
    vocab = set()
    for rec in train_records.values():
        for tax in rec.get("taxa") or []:
            if isinstance(tax, dict) and tax.get("german_name"):
                vocab.add(str(tax["german_name"]).strip())
    return vocab


def apply_german_plural_norm(norm: dict[str, Any], vocab: set[str]) -> None:
    """
    Maps a predicted German taxa name that is NOT in the train vocabulary to its
    unique vocabulary variant (e.g. 'Seehund' -> 'Seehunde'). Smallest safe
    adjustment: only fires when exactly ONE candidate exists in the vocabulary,
    never touches names already in it (so per-name conventions like the
    singular-only 'Kegelrobbe' are preserved). Train-derived, no dev fitting.
    """
    for tax in norm.get("taxa") or []:
        name = tax.get("german_name")
        if not name or name in vocab:
            continue
        stems = {name}
        for suf in ("e", "n", "en"):
            if name.endswith(suf) and len(name) > len(suf) + 3:
                stems.add(name[: -len(suf)])
        candidates = set()
        umlauted = {
            stem[:i] + {"a": "ä", "o": "ö", "u": "ü"}[ch] + stem[i + 1:]
            for stem in stems
            for i, ch in enumerate(stem)
            if ch in "aou"
        }  # single-vowel umlaut only ("Baum"->"Bäum"+e, never "Bäüm")
        for stem in stems | umlauted:
            for variant in (stem + "e", stem + "n", stem + "en", stem + "s", stem):
                if variant != name and variant in vocab:
                    candidates.add(variant)
        if len(candidates) == 1:
            tax["german_name"] = candidates.pop()


LAND_ONLY_HABITATS = {"Agrar- und Offenland", "Boden", "Urbane Räume"}


def build_german_glossary(train_records: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Latin -> German name pairs from train gold; keeps unambiguous pairs only."""
    pairs: dict[str, set[str]] = {}
    for rec in train_records.values():
        for tax in rec.get("taxa") or []:
            if isinstance(tax, dict) and tax.get("scientific_name") and tax.get("german_name"):
                pairs.setdefault(str(tax["scientific_name"]).strip(), set()).add(str(tax["german_name"]).strip())
    return {sci: next(iter(gs)) for sci, gs in pairs.items() if len(gs) == 1}


def apply_german_glossary(norm: dict[str, Any], glossary: dict[str, str]) -> int:
    """
    Fills missing german_name labels from the train-derived Latin -> German
    glossary when the paper's scientific_name was predicted correctly. Train
    gold pairs 93 % of taxa entries with a German name (0 latin-only), so a
    correctly detected species with no German label is a translation miss.
    Measured: +8 dev labels on the best run.
    """
    filled = 0
    for tax in norm.get("taxa") or []:
        sci = str(tax.get("scientific_name") or "").strip()
        if sci and not tax.get("german_name") and sci in glossary:
            tax["german_name"] = glossary[sci]
            filled += 1
    return filled


def build_taxon_group_maps(
    train_records: dict[str, dict[str, Any]],
    min_papers: int = 2,
) -> tuple[dict[str, str], dict[str, str]]:
    """Extracts 100%-pure train scientific_name/german_name -> species_group maps (>=min_papers)."""
    from collections import Counter, defaultdict

    sci_counts: dict[str, Counter[str]] = defaultdict(Counter)
    ger_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in train_records.values():
        seen_sci: set[tuple[str, str]] = set()
        seen_ger: set[tuple[str, str]] = set()
        for tax in rec.get("taxa") or []:
            if not isinstance(tax, dict):
                continue
            sg = str(tax.get("species_group") or "").strip()
            if not sg:
                continue
            sci = str(tax.get("scientific_name") or "").strip()
            ger = str(tax.get("german_name") or "").strip()
            if sci and sci != "-" and (sci, sg) not in seen_sci:
                seen_sci.add((sci, sg))
                sci_counts[sci][sg] += 1
            if ger and ger != "-" and (ger, sg) not in seen_ger:
                seen_ger.add((ger, sg))
                ger_counts[ger][sg] += 1

    sci_map = {
        k: next(iter(cnt))
        for k, cnt in sci_counts.items()
        if len(cnt) == 1 and next(iter(cnt.values())) >= min_papers
    }
    ger_map = {
        k: next(iter(cnt))
        for k, cnt in ger_counts.items()
        if len(cnt) == 1 and next(iter(cnt.values())) >= min_papers
    }
    return sci_map, ger_map


def apply_taxon_group_map(
    norm: dict[str, Any],
    sci_map: dict[str, str],
    ger_map: dict[str, str],
) -> int:
    """Fixes taxa.species_group via unambiguous train-derived taxon -> group maps."""
    fixed = 0
    new_taxa = []
    seen_keys: set[tuple[Any, Any, Any, bool]] = set()
    for tax in norm.get("taxa") or []:
        if not isinstance(tax, dict):
            continue
        sci = str(tax.get("scientific_name") or "").strip()
        ger = str(tax.get("german_name") or "").strip()
        mapped = sci_map.get(sci) if sci in sci_map else (ger_map.get(ger) if ger in ger_map else None)
        if mapped and mapped != tax.get("species_group"):
            tax["species_group"] = mapped
            fixed += 1
        key = (
            tax.get("species_group"),
            tax.get("scientific_name"),
            tax.get("german_name"),
            bool(tax.get("collective_term", False)),
        )
        if key not in seen_keys:
            seen_keys.add(key)
            new_taxa.append(tax)
    norm["taxa"] = new_taxa
    return fixed


def apply_eco_type_land_rule(norm: dict[str, Any]) -> int:
    """
    Drops ecosystem_type entries with term 'Äcker und Ackerbrachen' (or no term)
    when every predicted habitat is land-only. Train-derived convention rule
    (same rule Minh's pipeline adopted; 95 % bootstrap robustness there; on our
    best run the offline counterfactual removes 13 pure FPs, +6.9 category /
    +5.1 term F1). Threshold-free.
    """
    habs = set(norm.get("habitat") or [])
    entries = norm.get("ecosystem_type") or []
    if not habs or not entries or not habs.issubset(LAND_ONLY_HABITATS):
        return 0
    kept = []
    for entry in entries:
        term = str(entry.get("term")).strip() if entry.get("term") else None
        if term == "Äcker und Ackerbrachen" or term is None:
            continue
        kept.append(entry)
    norm["ecosystem_type"] = kept
    return len(entries) - len(kept)


def build_sparse_level_doctypes(
    train_records: dict[str, dict[str, Any]],
    min_count: int = 10,
    min_empty_rate: float = 0.80,
) -> set[str]:
    """Selects bibtex_types whose biodiversity_level is >=min_empty_rate empty on Train-908."""
    from collections import defaultdict

    by_bt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in train_records.values():
        bt = str(rec.get("bibtex_type") or "unknown").strip().lower()
        by_bt[bt].append(rec)
    return {
        bt
        for bt, recs in by_bt.items()
        if len(recs) >= min_count
        and (sum(1 for r in recs if not r.get("biodiversity_level")) / len(recs)) >= min_empty_rate
    }


class FieldShotRetriever:
    """
    Per-field few-shot retrieval over ONLY the train papers that carry a given
    field (e.g. the 199/908 papers with ecosystem_service). Standard kNN
    retrieves document-similar papers whose labels may be empty, which starves
    the sparse fields of positive examples; this index guarantees every field
    shot is a positive one.
    """

    def __init__(
        self,
        train_records: dict[str, dict[str, Any]],
        train_text_dir: Path,
        fields: tuple[str, ...] = ("ecosystem_service", "biodiversity_level"),
    ):
        self.train_records = train_records
        self.indexes: dict[str, tuple[list[str], Any, Any]] = {}
        for field in fields:
            ids = [zid for zid, rec in sorted(train_records.items()) if rec.get(field)]
            if len(ids) < 20:
                continue  # too few positives to be useful
            docs = [_load_corpus_text(zid, train_records[zid], train_text_dir) for zid in ids]
            vectorizer = TfidfVectorizer(max_features=15000, stop_words="english", sublinear_tf=True)
            self.indexes[field] = (ids, vectorizer.fit_transform(docs), vectorizer)

    def retrieve(self, query_text: str, field: str, k: int = 1) -> list[dict[str, Any]]:
        """Returns up to k positive few-shot examples for `field`, best match first.

        The examples follow the exact TrainKNNRetriever shape (title, bibtex_type,
        compact gold_json) so format_v4_examples can render them unchanged.
        """
        if field not in self.indexes:
            return []
        ids, matrix, vectorizer = self.indexes[field]
        sims = cosine_similarity(vectorizer.transform([query_text]), matrix).ravel()
        top = np.argsort(-sims)[:k]
        examples = []
        for i in top:
            rec = self.train_records[ids[int(i)]]
            gold_compact = {
                "habitat": rec.get("habitat", []),
                "biodiversity_level": rec.get("biodiversity_level", []),
                "ecosystem_type": rec.get("ecosystem_type", []),
                "taxa": rec.get("taxa", []),
                "ecosystem_service": rec.get("ecosystem_service", []),
            }
            examples.append(
                {
                    "title": str(rec.get("bibtex_title") or "")[:180],
                    "bibtex_type": str(rec.get("bibtex_type") or "unknown"),
                    "gold_json": gold_compact,
                }
            )
        return examples


class NegativeShotRetriever:
    """Mirror image of FieldShotRetriever: retrieves the MOST SIMILAR Train papers
    whose gold is EMPTY in a given field (OFAT --negative-few-shots).

    Standard kNN anchors are document-similar papers, and the field-focused index only
    contains positives, so the prompt never shows the far more common database decision
    "this field stays empty". Gold-emptiness is taken from `data/gold/train.jsonl`
    (no Dev fitting); the index is a plain TF-IDF neighbour search over the empty-only
    sub-corpus, i.e. the same retrieval mechanics as the positive index.
    """

    def __init__(
        self,
        train_records: dict[str, dict[str, Any]],
        train_text_dir: Path,
        fields: tuple[str, ...] = ("biodiversity_level", "ecosystem_service"),
        min_pool: int = 50,
    ):
        self.train_records = train_records
        self.train_text_dir = train_text_dir
        self.indexes: dict[str, tuple[list[str], Any, Any]] = {}
        for field in fields:
            # Empty gold = [] / missing / only empty strings.
            ids = [
                zid for zid, rec in sorted(train_records.items())
                if not [v for v in (rec.get(field) or []) if str(v).strip()]
            ]
            if len(ids) < min_pool:
                continue  # too few negatives to be representative
            docs = [_load_corpus_text(zid, train_records[zid], train_text_dir) for zid in ids]
            vectorizer = TfidfVectorizer(
                max_features=15000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
            )
            self.indexes[field] = (ids, vectorizer.fit_transform(docs), vectorizer)

    def retrieve(self, query_text: str, field: str, k: int = 1) -> list[dict[str, Any]]:
        """Returns up to k negative examples: {title, field, text} for `field`."""
        if field not in self.indexes:
            return []
        ids, matrix, vectorizer = self.indexes[field]
        sims = cosine_similarity(vectorizer.transform([query_text]), matrix).ravel()
        top = np.argsort(-sims)[:k]
        examples = []
        for i in top:
            rec = self.train_records[ids[int(i)]]
            examples.append(
                {
                    "title": str(rec.get("bibtex_title") or "")[:180],
                    "field": field,
                    # Short excerpt only: the block must stay compact (<= 800 chars).
                    "text": self._excerpt(ids[int(i)], rec)[:800],
                }
            )
        return examples

    def _excerpt(self, zot_id: str, rec: dict[str, Any]) -> str:
        """Compact excerpt for the prompt block, independent of the retrieval text.

        The shared `_load_corpus_text` helper only reads `<id>.txt`; the Train cache
        stores first pages as `<id>_p2.txt`, so the retriever's own similarity matrix
        would otherwise fall back to title+abstract (~100 chars). For the *shown*
        example a real first-page excerpt is much more informative, and touching only
        this loader keeps the existing kNN anchors (and therefore the no-flag
        baselines DS 0.6102 / Qwen 0.6163) bit-identical.
        """
        for name in (f"{zot_id}_p2.txt", f"{zot_id}.txt"):
            p = self.train_text_dir / name
            if p.exists():
                raw = p.read_text(encoding="utf-8", errors="ignore")[:4000]
                # First pages start with journal/header boilerplate; start at the
                # abstract marker when there is one, otherwise keep the opening.
                m = re.search(r"\b(Abstract|ABSTRACT|Summary|Zusammenfassung|Kurzfassung)\b", raw)
                if m and m.start() < 3000:
                    raw = raw[m.start():]
                return " ".join(raw.split())
        return " ".join(str(_load_corpus_text(zot_id, rec, self.train_text_dir)).split())


class EcoTermMenuPredictor:
    """
    Train-only char_wb (3-5) TF-IDF + OneVsRest balanced LogisticRegression model
    that produces a per-document Top-K shortlist of likely `(category, term)`
    ecosystem_type candidates (84.9% Top-8 recall on Dev-100; zero Dev fitting).
    Used by `--eco-term-menu` to focus LLM attention without blocking rare terms.
    """

    def __init__(self, train_records: dict[str, dict[str, Any]], train_text_dir: Path):
        from collections import Counter, defaultdict
        from sklearn.linear_model import LogisticRegression
        from sklearn.multiclass import OneVsRestClassifier
        from sklearn.preprocessing import MultiLabelBinarizer

        train_ids = sorted(train_records.keys())
        docs = [_load_corpus_text(zid, train_records[zid], train_text_dir) for zid in train_ids]
        term_cats: dict[str, Counter[str]] = defaultdict(Counter)
        y_lists: list[list[str]] = []
        for zid in train_ids:
            terms = []
            for e in train_records[zid].get("ecosystem_type") or []:
                if isinstance(e, dict) and e.get("term"):
                    t = str(e["term"]).strip()
                    terms.append(t)
                    if e.get("category"):
                        term_cats[t][str(e["category"]).strip()] += 1
            y_lists.append(terms)

        self.term_to_cat = {t: cnt.most_common(1)[0][0] for t, cnt in term_cats.items()}
        self.mlb = MultiLabelBinarizer()
        y_mat = self.mlb.fit_transform(y_lists)
        self.classes = list(self.mlb.classes_)
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=20000, sublinear_tf=True
        )
        x_mat = self.vectorizer.fit_transform(docs)
        self.clf = OneVsRestClassifier(
            LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=SEED)
        )
        self.clf.fit(x_mat, y_mat)

    def predict_top_k(self, query_text: str, k: int = 8) -> list[tuple[str, str, float]]:
        """Returns up to k `(category, term, prob)` tuples ranked by descending probability."""
        x_q = self.vectorizer.transform([query_text[:16000]])
        probs = self.clf.predict_proba(x_q)[0]
        top_idx = np.argsort(-probs)[:k]
        out: list[tuple[str, str, float]] = []
        for idx in top_idx:
            term = self.classes[int(idx)]
            cat = self.term_to_cat.get(term, "")
            out.append((cat, term, float(probs[int(idx)])))
        return out


def apply_clean_taxa(raw_pred: dict[str, Any], norm: dict[str, Any]) -> None:
    """
    Removes fabricated '-' / species_group fallbacks when the LLM left fields null/empty,
    and canonicalizes author epithets & spp. formatting without inventing labels.
    """
    raw_taxa = raw_pred.get("taxa") or []
    cleaned = []
    for idx, t in enumerate(norm.get("taxa") or []):
        raw_t = raw_taxa[idx] if idx < len(raw_taxa) and isinstance(raw_taxa[idx], dict) else {}
        sci = t.get("scientific_name")
        ger = t.get("german_name")
        # Drop fabricated '-' unless model explicitly emitted '-'
        if sci == "-" and str(raw_t.get("scientific_name") or "").strip() != "-":
            sci = None
        elif sci and sci != "-":
            sci = micronormalize_taxon_name(sci)
        # Drop fabricated species_group echo in german_name unless model explicitly emitted it
        if ger == t.get("species_group") and not str(raw_t.get("german_name") or "").strip():
            ger = None
        cleaned.append(
            {
                "species_group": t.get("species_group"),
                "scientific_name": sci,
                "german_name": ger,
                "collective_term": t.get("collective_term", False),
            }
        )
    norm["taxa"] = cleaned


def apply_evidence_gates(
    raw_pred: dict[str, Any],
    norm: dict[str, Any],
    source_text: str,
) -> None:
    """Verifies optional `_evidence` quotes for sparse fields and drops ungrounded entries."""
    ev = raw_pred.get("_evidence")
    if not isinstance(ev, dict):
        return
    if norm.get("ecosystem_service"):
        srv_q = str(ev.get("ecosystem_service") or "").strip()
        if not verify_verbatim_quote(srv_q, source_text):
            norm["ecosystem_service"] = []
    if norm.get("biodiversity_level"):
        lvl_quotes = ev.get("biodiversity_level") or []
        if isinstance(lvl_quotes, str):
            lvl_quotes = [lvl_quotes]
        if not any(verify_verbatim_quote(str(q), source_text) for q in lvl_quotes):
            norm["biodiversity_level"] = []


def extract_auto_routed_sections(
    zot_id: str,
    rec: dict[str, Any],
    pdf_dir: Path,
    grobid_url: str,
) -> list[dict[str, Any]]:
    """Routes to Marker when GROBID TEI structure is sparse or drops text; else uses GROBID."""
    py_path = REPO_ROOT / "data/parsed_text/dev_full" / f"{zot_id}.txt"
    if not py_path.exists():
        py_path = REPO_ROOT / "data/parsed_text/dev" / f"{zot_id}.txt"
    if py_path.exists():
        py_len = len(py_path.read_text(errors="ignore"))
    else:
        py_secs = extract_semantic_sections(zot_id, rec, pdf_dir)
        py_len = sum(len(s["text"]) for s in py_secs)

    grobid_secs = extract_grobid_chunks(zot_id, rec, pdf_dir, grobid_url)
    g_files = list((REPO_ROOT / "data/parsed_text/grobid_dev").glob(f"{zot_id}*.xml"))
    if g_files:
        g_xml = g_files[0].read_text(errors="ignore")
        g_divs = len(re.findall(r"<div[\s>]", g_xml))
        g_len = len(re.sub(r"<[^>]+>", " ", g_xml))
    else:
        g_divs = len(grobid_secs)
        g_len = sum(len(s["text"]) for s in grobid_secs)

    g_sample = " ".join(s["text"] for s in grobid_secs)[:15000].split()
    g_scr = sum(1 for t in g_sample if len(t) == 1 and t.isalpha()) / max(len(g_sample), 1)
    if g_divs <= 3 or (g_len / max(1, py_len)) < 0.65 or g_scr > 0.12:
        marker_secs = extract_marker_sections(zot_id, rec, pdf_dir)
        if marker_secs:
            return marker_secs
    return grobid_secs


def extract_raw_auto_text(
    zot_id: str,
    rec: dict[str, Any],
    pdf_dir: Path,
    grobid_url: str,
) -> list[dict[str, Any]]:
    """Returns the unfiltered full AutoParser document text in one section (no 4-section filtering)."""
    py_path = REPO_ROOT / "data/parsed_text/dev_full" / f"{zot_id}.txt"
    if not py_path.exists():
        py_path = REPO_ROOT / "data/parsed_text/dev" / f"{zot_id}.txt"
    py_txt = py_path.read_text(errors="ignore") if py_path.exists() else ""
    py_len = len(py_txt)

    g_files = list((REPO_ROOT / "data/parsed_text/grobid_dev").glob(f"{zot_id}*.xml"))
    if not g_files:
        extract_grobid_chunks(zot_id, rec, pdf_dir, grobid_url)
        g_files = list((REPO_ROOT / "data/parsed_text/grobid_dev").glob(f"{zot_id}*.xml"))
    g_xml = g_files[0].read_text(errors="ignore") if g_files else ""
    g_divs = len(re.findall(r"<div[\s>]", g_xml))
    g_body_m = re.search(r"<body[^>]*>(.*?)</body>", g_xml, flags=re.S)
    g_body_txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", g_body_m.group(1) if g_body_m else g_xml)).strip()

    use_marker = g_divs <= 3 or (len(g_body_txt) / max(1, py_len)) < 0.65
    if use_marker:
        m_path = REPO_ROOT / "data/parsed_text/marker_dev" / f"{zot_id}.md"
        if m_path.exists():
            m_txt = m_path.read_text(errors="ignore").strip()
            if m_txt:
                return [{"section_name": "Full Document (Marker)", "text": m_txt}]
    if g_body_txt:
        return [{"section_name": "Full Document (GROBID)", "text": g_body_txt}]
    return [{"section_name": "Full Document (PyMuPDF)", "text": py_txt}]


def strict_normalize_prediction(
    parsed: dict[str, Any],
    field_spec: dict[str, Any],
) -> dict[str, Any]:
    """Exact-enum normalization without fuzzy substring guessing (matches Minh Anh's verifier)."""
    hab_set = set(field_spec["habitat"]["values"])
    lvl_set = set(field_spec["biodiversity_level"]["values"])
    ecat_set = set(field_spec["ecosystem_type"]["subfields"]["category"]["values"])
    eterm_set = set(field_spec["ecosystem_type"]["subfields"]["term"]["values"])
    grp_set = set(field_spec["taxa"]["subfields"]["species_group"]["values"])
    scat_set = set(field_spec["ecosystem_service"]["subfields"]["category"]["values"])
    sterm_set = set(field_spec["ecosystem_service"]["subfields"]["term"]["values"])

    hab = list(dict.fromkeys(v for v in (parsed.get("habitat") or []) if v in hab_set))
    lvl = list(dict.fromkeys(v for v in (parsed.get("biodiversity_level") or []) if v in lvl_set))

    eco = []
    seen_eco = set()
    for e in parsed.get("ecosystem_type") or []:
        if not isinstance(e, dict):
            continue
        c = e.get("category") if e.get("category") in ecat_set else None
        t = e.get("term") if e.get("term") in eterm_set else None
        if (c or t) and (c, t) not in seen_eco:
            seen_eco.add((c, t))
            eco.append({"category": c, "term": t})

    srv = []
    seen_srv = set()
    for e in parsed.get("ecosystem_service") or []:
        if not isinstance(e, dict):
            continue
        c = e.get("category") if e.get("category") in scat_set else None
        t = e.get("term") if e.get("term") in sterm_set else None
        if (c or t) and (c, t) not in seen_srv:
            seen_srv.add((c, t))
            srv.append({"category": c, "term": t})

    taxa = []
    seen_t = set()
    for t in parsed.get("taxa") or []:
        if not isinstance(t, dict):
            continue
        sg = t.get("species_group")
        if sg not in grp_set:
            continue
        sci = str(t.get("scientific_name")).strip() if t.get("scientific_name") else None
        if sci and sci != "-":
            sci = micronormalize_taxon_name(sci)
        ger = str(t.get("german_name")).strip() if t.get("german_name") else None
        k = (sg, sci, ger, bool(t.get("collective_term", False)))
        if k not in seen_t:
            seen_t.add(k)
            taxa.append({"species_group": sg, "scientific_name": sci, "german_name": ger, "collective_term": k[3]})

    return {
        "habitat": hab,
        "ecosystem_type": eco,
        "biodiversity_level": lvl,
        "taxa": taxa,
        "ecosystem_service": srv,
    }


def _split_sections_by_chars(
    sections: list[dict[str, Any]],
    max_chars: int = 80000,
) -> list[list[dict[str, Any]]]:
    """Splits sections into minimal contiguous parts without truncating long papers."""
    parts: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    for sec in sections:
        text = sec["text"]
        if len(text) > max_chars:
            if cur:
                parts.append(cur)
                cur, cur_len = [], 0
            for start in range(0, len(text), max_chars):
                parts.append([{"section_name": sec["section_name"], "text": text[start : start + max_chars]}])
            continue
        if cur and cur_len + len(text) > max_chars:
            parts.append(cur)
            cur, cur_len = [], 0
        cur.append(sec)
        cur_len += len(text)
    if cur:
        parts.append(cur)
    return parts or [sections]


def _union_merge_predictions(preds: list[dict[str, Any]]) -> dict[str, Any]:
    """Merges verified predictions across minimal full-text parts via deduplicated union."""
    if len(preds) == 1:
        return preds[0]
    merged: dict[str, Any] = {}
    for f in ("habitat", "biodiversity_level"):
        seen: list[str] = []
        for p in preds:
            for v in p.get(f) or []:
                if v not in seen:
                    seen.append(v)
        merged[f] = seen
    for f in ("ecosystem_type", "ecosystem_service"):
        seen_pairs: set[tuple[Any, Any]] = set()
        items: list[dict[str, Any]] = []
        for p in preds:
            for item in p.get(f) or []:
                k = (item.get("category"), item.get("term"))
                if k not in seen_pairs:
                    seen_pairs.add(k)
                    items.append(item)
        merged[f] = items
    seen_taxa: set[tuple[Any, Any, Any, bool]] = set()
    taxa_items: list[dict[str, Any]] = []
    for p in preds:
        for t in p.get("taxa") or []:
            k = (t.get("species_group"), t.get("scientific_name"), t.get("german_name"), bool(t.get("collective_term", False)))
            if k not in seen_taxa:
                seen_taxa.add(k)
                taxa_items.append(t)
    merged["taxa"] = taxa_items
    return merged


def _numbered_enum_str(values: list[str]) -> str:
    """Formats enum values as 1-based indexed options: `[1] val1, [2] val2, ...`."""
    return ", ".join(f"[{i}] {v}" for i, v in enumerate(values, 1))


def _resolve_enum_index(val: Any, allowed: list[str]) -> str | None:
    """Maps a 1-based integer (or numeric string) to an official enum string; tolerates raw strings."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return allowed[val - 1] if 1 <= val <= len(allowed) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.isdigit():
            idx = int(s)
            return allowed[idx - 1] if 1 <= idx <= len(allowed) else None
        return s
    return None


def decode_indexed_labels(raw_pred: dict[str, Any], field_spec: dict[str, Any]) -> dict[str, Any]:
    """Maps 1-based enum indices in flat `labels` back to official strings before quote verification."""
    if not isinstance(raw_pred, dict) or not isinstance(raw_pred.get("labels"), list):
        return raw_pred
    hab_vals = field_spec["habitat"]["values"]
    lvl_vals = field_spec["biodiversity_level"]["values"]
    ecat_vals = field_spec["ecosystem_type"]["subfields"]["category"]["values"]
    eterm_vals = field_spec["ecosystem_type"]["subfields"]["term"]["values"]
    grp_vals = field_spec["taxa"]["subfields"]["species_group"]["values"]
    scat_vals = field_spec["ecosystem_service"]["subfields"]["category"]["values"]
    sterm_vals = field_spec["ecosystem_service"]["subfields"]["term"]["values"]

    decoded_labels: list[dict[str, Any]] = []
    for item in raw_pred["labels"]:
        if not isinstance(item, dict):
            continue
        fld = item.get("field")
        new_item = dict(item)
        if fld == "habitat":
            raw_v = item.get("value")
            if isinstance(raw_v, list):
                for sub_v in raw_v:
                    resolved = _resolve_enum_index(sub_v, hab_vals)
                    if resolved:
                        sub_item = dict(new_item)
                        sub_item["value"] = resolved
                        decoded_labels.append(sub_item)
                continue
            resolved = _resolve_enum_index(raw_v, hab_vals)
            if not resolved:
                continue
            new_item["value"] = resolved
        elif fld == "biodiversity_level":
            raw_v = item.get("value")
            if isinstance(raw_v, list):
                for sub_v in raw_v:
                    resolved = _resolve_enum_index(sub_v, lvl_vals)
                    if resolved:
                        sub_item = dict(new_item)
                        sub_item["value"] = resolved
                        decoded_labels.append(sub_item)
                continue
            resolved = _resolve_enum_index(raw_v, lvl_vals)
            if not resolved:
                continue
            new_item["value"] = resolved
        elif fld == "ecosystem_type":
            cat = _resolve_enum_index(item.get("category"), ecat_vals)
            term = _resolve_enum_index(item.get("term"), eterm_vals)
            if not cat and not term:
                continue
            new_item["category"] = cat
            new_item["term"] = term
        elif fld == "ecosystem_service":
            cat = _resolve_enum_index(item.get("category"), scat_vals)
            term = _resolve_enum_index(item.get("term"), sterm_vals)
            if not cat and not term:
                continue
            new_item["category"] = cat
            new_item["term"] = term
        elif fld == "taxa":
            sg = _resolve_enum_index(item.get("species_group"), grp_vals)
            if not sg:
                continue
            new_item["species_group"] = sg
        decoded_labels.append(new_item)

    out = dict(raw_pred)
    out["labels"] = decoded_labels
    return out


def parse_and_verify_flat_labels(
    raw_pred: dict[str, Any],
    source_text: str,
    verify_quotes: bool = True,
    drop_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Converts Minh Anh's flat `labels` output to schema dict, dropping invalid 3-60 word quotes.

    `drop_log` (audit only, --log-quote-drops): collects every label the quote check
    removed, with the reason (too short / too long / not verbatim), so the check can be
    measured against gold instead of guessed at. It never changes which labels survive.
    """
    if not isinstance(raw_pred.get("labels"), list):
        return raw_pred
    out: dict[str, Any] = {
        "habitat": [],
        "ecosystem_type": [],
        "biodiversity_level": [],
        "taxa": [],
        "ecosystem_service": [],
    }
    for item in raw_pred["labels"]:
        if not isinstance(item, dict):
            continue
        if verify_quotes:
            q = str(item.get("quote") or "").strip()
            wc = len(q.split())
            if wc < 3 or wc > 60 or not verify_verbatim_quote(q, source_text):
                if drop_log is not None:
                    drop_log.append({
                        "field": item.get("field"),
                        "value": item.get("value"),
                        "category": item.get("category"),
                        "term": item.get("term"),
                        "scientific_name": item.get("scientific_name"),
                        "german_name": item.get("german_name"),
                        "quote_words": wc,
                        "reason": "short" if wc < 3 else ("long" if wc > 60 else "not_verbatim"),
                    })
                continue
        fld = item.get("field")
        if fld in ("habitat", "biodiversity_level"):
            val = item.get("value")
            if isinstance(val, str) and val.strip():
                out[fld].append(val.strip())
        elif fld in ("ecosystem_type", "ecosystem_service"):
            out[fld].append({"category": item.get("category"), "term": item.get("term")})
        elif fld == "taxa":
            out["taxa"].append({
                "species_group": item.get("species_group"),
                "scientific_name": item.get("scientific_name"),
                "german_name": item.get("german_name"),
                "collective_term": bool(item.get("collective_term", False)),
            })
    return out


def collect_label_features(
    zot_id: str,
    part_idx: int,
    parsed: dict[str, Any],
    part_text: str,
    user_prompt: str,
    few_shots: list[dict[str, Any]],
) -> dict[str, Any]:
    """One audit record per paper part: every label the model claimed, with its quote and position.

    Written by `--log-label-features` to `<run_id>_label_features.jsonl` and never used
    for a prediction. The labels are taken BEFORE the verbatim-quote filter, so the
    record shows what the model claimed and what the filter did with it (`quote_ok`).

    Field per label: the raw enum values, `quote`, `quote_words`, `quote_method`
    (`exact` / `anchor32` / `fuzzy` / `none`, mirroring the pipeline's verifier),
    `quote_pos` and `quote_rel_pos` (character offset and relative position in the
    whitespace-normalised text, -1 if absent), `quote_in_prompt` (the quote also occurs
    in the prompt text the model actually saw; False means the model wrote a quote it
    could not have read there), `quote_ok` (what the pipeline's quote filter decided)
    and the model's own `confidence` when it returned one. Per paper part:
    text and prompt length, the model's reasoning (truncated), the few-shot neighbour
    titles and the number of raw labels per field. Stacker scores and the provider
    agreement are joined offline later, so the run itself costs nothing extra.
    """
    norm_text = " ".join(part_text.lower().split())
    labels_out: list[dict[str, Any]] = []
    raw_labels = parsed.get("labels") if isinstance(parsed, dict) else None
    for item in raw_labels if isinstance(raw_labels, list) else []:
        if not isinstance(item, dict):
            continue
        q = str(item.get("quote") or "").strip()
        wc = len(q.split())
        qn = " ".join(q.lower().split())
        if q and q in part_text:
            method = "exact"
        elif qn and qn in norm_text:
            method = "exact_norm"
        elif len(qn) >= 32 and qn[:32] in norm_text:
            method = "anchor32"
        elif verify_verbatim_quote(q, part_text):
            method = "fuzzy"
        else:
            method = "none"
        pos = norm_text.find(qn) if qn else -1
        labels_out.append({
            "field": item.get("field"),
            "value": item.get("value"),
            "category": item.get("category"),
            "term": item.get("term"),
            "species_group": item.get("species_group"),
            "scientific_name": item.get("scientific_name"),
            "german_name": item.get("german_name"),
            "collective_term": item.get("collective_term"),
            "confidence": item.get("confidence"),
            "quote": q,
            "quote_words": wc,
            "quote_method": method,
            "quote_pos": pos,
            "quote_rel_pos": round(pos / len(norm_text), 4) if pos >= 0 and norm_text else -1.0,
            "quote_in_prompt": bool(q) and q in user_prompt,
            "quote_ok": bool(3 <= wc <= 60 and method != "none"),
        })
    counts: dict[str, int] = {}
    for lab in labels_out:
        counts[str(lab.get("field"))] = counts.get(str(lab.get("field")), 0) + 1
    return {
        "zotitem_ptr_id": zot_id,
        "part": part_idx,
        "text_chars": len(part_text),
        "prompt_chars": len(user_prompt),
        "reasoning": (str(parsed.get("reasoning") or "")[:4000] if isinstance(parsed, dict) else ""),
        "neighbor_titles": [str(fs.get("title") or "")[:120] for fs in few_shots],
        "raw_labels_per_field": counts,
        "labels": labels_out,
    }


def run_level_prompt_call(
    client: Any,
    rec: dict[str, Any],
    part_text: str,
    few_shots: list[dict[str, Any]],
    allowed_levels: list[str],
    min_confidence: float = 0.5,
) -> list[str] | None:
    """Focused second call (level_v1 style) for biodiversity_level with quote verification."""
    ex_lines = []
    for idx, ex in enumerate(few_shots, 1):
        lvls = ex["gold_json"].get("biodiversity_level") or []
        ex_lines.append(f"Example {idx} ({ex['title']}): {json.dumps(lvls, ensure_ascii=False)}")
    user_p = (
        "Decide which biodiversity_level values THIS document examines as a main subject (ignore background citations). "
        "About 40% of documents have no level ([]). Allowed values (copy character by character):\n"
        "- Artenvielfalt (species richness, diversity indices, species lists)\n"
        "- Zusammensetzung der Artengemeinschaft (community composition, assemblages, abundance comparisons)\n"
        "- Habitatdiversität (variety of habitats/biotopes, habitat heterogeneity/mosaics)\n"
        "- Funktionelle Diversität (functional traits/groups, ecosystem functions)\n"
        "- Genetische Diversität (genetic variation, populations, molecular markers)\n"
        "- Strukturelle Diversität (stand/vegetation structure, layers, deadwood)\n"
        "- Phylogenetische Diversität (phylogenetic diversity/trees)\n\n"
        "Similar training examples (biodiversity_level):\n" + "\n".join(ex_lines) + "\n\n"
        f"Title: {str(rec.get('bibtex_title') or '').strip()}\n"
        f"Text:\n{part_text[:16000]}\n\n"
        'Return ONE JSON object only: {"reasoning": "S1: ... S2: ...", "labels": '
        '[{"field": "biodiversity_level", "value": "<allowed>", "confidence": 0.5, "quote": "<3-60 words verbatim>"}]}'
    )
    raw = client.chat(LEVEL_V1_SYSTEM, user_p)
    parsed = extract_json_block(raw)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("labels"), list):
        return None
    allowed_set = set(allowed_levels)
    verified: list[str] = []
    for item in parsed["labels"]:
        if not isinstance(item, dict):
            continue
        val = str(item.get("value") or "").strip()
        if val not in allowed_set:
            continue
        conf = float(item.get("confidence", 1.0) or 0.0)
        q = str(item.get("quote") or "").strip()
        wc = len(q.split())
        if conf >= min_confidence and 3 <= wc <= 60 and verify_verbatim_quote(q, part_text):
            if val not in verified:
                verified.append(val)
    return verified


V4_SYSTEM_PROMPT = (
    "You are an ecologist who annotates scientific studies for a German literature database on biodiversity. "
    "You extract what THIS document is mainly about, and you prove every answer with an exact quote from the text you are given."
)


def format_v4_examples(few_shot_examples: list[dict[str, Any]], max_taxa: int = 5) -> str:
    """Formats kNN examples cleanly in Minh Anh's compact v4 style (with bibtex_type)."""
    blocks = []
    for idx, ex in enumerate(few_shot_examples, 1):
        g = ex["gold_json"]
        btype = ex.get("bibtex_type") or "unknown"
        lines = [f"Example {idx}: {json.dumps(ex['title'], ensure_ascii=False)} (bibtex_type: {btype})"]
        for fld in ("habitat", "biodiversity_level"):
            vals = g.get(fld) or []
            lines.append(f"- {fld}: {'; '.join(json.dumps(v, ensure_ascii=False) for v in vals) if vals else '(empty)'}")
        for fld in ("ecosystem_type", "ecosystem_service"):
            vals = g.get(fld) or []
            if vals:
                parts = [f"{json.dumps(e.get('category'), ensure_ascii=False)} / {json.dumps(e.get('term'), ensure_ascii=False)}" for e in vals]
                lines.append(f"- {fld} (category / term): {'; '.join(parts)}")
            else:
                lines.append(f"- {fld} (category / term): (empty)")
        taxa = g.get("taxa") or []
        if taxa:
            shown = taxa[:max_taxa]
            tparts = [
                " / ".join(
                    json.dumps(t.get(k), ensure_ascii=False) if t.get(k) else "null"
                    for k in ("scientific_name", "german_name", "species_group")
                )
                for t in shown
            ]
            more = f" (and {len(taxa) - len(shown)} more)" if len(taxa) > len(shown) else ""
            lines.append(f"- taxa (scientific_name / german_name / species_group): {'; '.join(tparts)}{more}")
        else:
            lines.append("- taxa (scientific_name / german_name / species_group): (empty)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# Why the database leaves a field empty - one plain-language sentence per field,
# used by the negative few-shot block so the model sees a CONVENTION, not just [].
NEGATIVE_EMPTY_REASONS = {
    "biodiversity_level": "the study did not measure or compare any diversity concept",
    "ecosystem_service": "the study did not itself examine or quantify a service",
}


def format_negative_examples(negative_shots: dict[str, list[dict[str, Any]]], text_chars: int = 800) -> str:
    """Renders compact NEGATIVE few-shots (OFAT --negative-few-shots).

    Each entry is `{"field", "text", "title"}` produced by NegativeShotRetriever:
    a Train paper whose gold is EMPTY in that field but whose text is similar to the
    target document. The block is deliberately short (<= 800 text chars per example,
    at most one example per field) so it costs ~400 tokens per call.
    """
    blocks = []
    idx = 0
    for field in ("biodiversity_level", "ecosystem_service"):
        shots = (negative_shots or {}).get(field) or []
        if not shots:
            continue
        shot = shots[0]  # max one example per field
        idx += 1
        excerpt = " ".join(str(shot.get("text") or "").split())[:text_chars]
        reason = NEGATIVE_EMPTY_REASONS.get(field, "the database recorded no value for this field")
        blocks.append(
            f"Training paper {idx}: {json.dumps(shot.get('title') or '', ensure_ascii=False)}\n"
            f"TEXT: {excerpt}\n"
            f"RECORD: {field}: [] (the database left it empty because {reason})."
        )
    if not blocks:
        return ""
    return (
        "## Negative examples (this is the database convention)\n"
        "These training papers are textually similar to the document below, yet the database stored "
        "the field EMPTY. An empty answer is a recorded decision, not a missing annotation.\n\n"
        + "\n\n".join(blocks)
        + "\n\n"
    )


# Habitat keyword sets for the evidence appendix (synonym coverage DE+EN).
HABITAT_KEYWORDS = {
    "Agrar- und Offenland": [r"agrar", r"landwirtschaft", r"acker", r"feld", r"wiese", r"weide",
                             r"grünland", r"offenland", r"farmland", r"agricultur", r"meadow",
                             r"pasture", r"arable", r"heath"],
    "Binnengewässer und Auen": [r"binnengew", r"fluss", r"fließgew", r"\bsee\b", r"\bseen\b",
                                r"bach", r"teich", r"\baue\b", r"floodplain", r"river", r"stream",
                                r"lake", r"pond", r"freshwater"],
    "Boden": [r"\bboden", r"soil", r"humus", r"erdreich", r"sediment", r"bodenprofil"],
    "Küsten und Küstengewässer": [r"küst", r"coast", r"nordsee", r"ostsee", r"watt", r"salzwiese",
                                  r"meer", r"brackwasser", r"estuar", r"tide"],
    "Urbane Räume": [r"urban", r"stadt", r"städt", r"siedlung", r"garten", r"park", r"city",
                     r"cities", r"town"],
    "Wald": [r"wald", r"forst", r"forest", r"woodland", r"gehölz", r"baum", r"tree"],
}


def build_habitat_evidence_appendix(sections: list[dict[str, Any]], max_windows: int = 3,
                                    window: int = 250) -> str:
    """Deterministic habitat evidence appendix: for each of the six habitat values,
    collect up to max_windows excerpts (±window chars) around keyword hits in the FULL
    section texts (not budgeted), so the convention question can be answered with
    evidence that the 16k budget may have cut."""
    full = "\n\n".join(s["text"] for s in sections)
    seen = set()
    blocks = []
    for hab, pats in HABITAT_KEYWORDS.items():
        excerpts = []
        for pat in pats:
            for m in re.finditer(pat, full, re.I):
                start, end = max(0, m.start() - window), min(len(full), m.end() + window)
                key = (start // 400)  # dedupe overlapping windows coarsely
                if key in seen:
                    continue
                seen.add(key)
                excerpt = " ".join(full[start:end].split())
                if excerpt and excerpt not in excerpts:
                    excerpts.append(excerpt)
                if len(excerpts) >= max_windows:
                    break
            if len(excerpts) >= max_windows:
                break
        if excerpts:
            blocks.append(f"- {hab}: " + " || ".join(excerpts))
    if not blocks:
        return ""
    return (
        "## Habitat mentions found in the DOCUMENT (evidence appendix)\n"
        "R17 The database annotates EVERY habitat the document covers. An explicit mention "
        "in the introduction, study area, or methods IS sufficient evidence for a habitat "
        "label - the R3 main-subject restriction does NOT apply to habitat. Below are keyword "
        "excerpts found anywhere in the document; decide from them which habitat values the "
        "document covers.\n" + "\n".join(blocks) + "\n\n"
    )


HABITAT_DEFINITIONS = {
    "Agrar- und Offenland": "farmland, meadows, pastures, fields, heathland, open countryside",
    "Binnengewässer und Auen": "lakes, rivers, streams, ponds, floodplains, inland shore zones",
    "Boden": "soil as a study system: soil profiles, soil organisms, humus layers, pedology",
    "Küsten und Küstengewässer": "sea coasts, North Sea/Baltic Sea, salt marshes, mudflats, coastal waters",
    "Urbane Räume": "cities, settlements, gardens, parks, industrial/urban brownfields",
    "Wald": "forests, woods, coppices, forest edges, forestry",
}


def build_v4_user_prompt(
    rec: dict[str, Any],
    sections: list[dict[str, Any]],
    few_shot_examples: list[dict[str, Any]],
    field_spec: dict[str, Any],
    eco_category_map_str: str,
    max_total_chars: int = 16000,
    full_text: bool = False,
    level_fold: bool = False,
    pair_german: bool = False,
    service_sharpen: bool = False,
    field_shots: dict[str, list[dict[str, Any]]] | None = None,
    doc_type_scale: bool = False,
    habitat_all: bool = False,
    habitat_per_label: bool = False,
    habitat_appendix: bool = False,
    volume_calibration: bool = False,
    taxa_verbatim_first: bool = False,
    negative_shots: dict[str, list[dict[str, Any]]] | None = None,
    index_enums: bool = False,
    taxa_group_rules: bool = False,
    level_systematics: bool = False,
    level_systematics_v2: bool = False,
    eco_type_systematics: bool = False,
    eco_term_candidates: list[tuple[str, str, float]] | None = None,
    level_composition_rule: bool = False,
    floodplain_rule: bool = False,
    level_systematics_v3: bool = False,
    taxa_rank_convention: bool = False,
    shared_taxa_quote: bool = False,
    field_specific_selfcheck: bool = False,
    rules_after_text: bool = False,
    neighbor_stats: bool = False,
) -> str:
    """Builds Minh Anh's cohesive prompt v4 over our AutoParser sections.

    `level_fold` injects a dedicated biodiversity_level decision block (adapted from
    Minh's level_v1 field prompt) into the main prompt instead of using a second call.

    `taxa_verbatim_first` (R19, OFAT) splits the S2 reasoning step into a
    name-inventory step (S2a: every species/genus mentioned, verbatim) followed by a
    selection step (S2b: the studied taxa under rule R7). Dev-100 error analysis shows
    69% of the scientific-name false negatives are abstraction cases: the model
    answers a concrete species list with group labels ('Plantae', 'Aves').

    `negative_shots` (R20, OFAT) injects one compact NEGATIVE few-shot per
    over-emitting field: a textually similar Train paper whose gold is EMPTY in that
    field, shown with a 800-char text excerpt and its empty record. This teaches the
    database convention "empty is a valid answer" without a threshold change.

    `level_systematics_v3` (R13 v3, OFAT) keeps the v2 level systematics but replaces
    the "frequently CO-OCCUR - label BOTH" push with an independent-evidence rule for
    Zusammensetzung der Artengemeinschaft, the single biggest level FP motor on
    Dev-100 (24 FP vs 17 TP).

    `taxa_rank_convention` (R7b, OFAT): gold records taxa AT THE RANK THE DOCUMENT
    USES - species binomials, genera and higher taxa (Copepoda, Aves) are all valid
    scientific_name values. 52 missed Dev names sit inside the prompt text, most of
    them higher taxa of community studies that R7 never declares valid.

    `shared_taxa_quote` (R2b, OFAT): several taxa entries may share ONE quote when it
    is a species list or table row naming them together. R2 asks one 3-60 word quote
    per label, which makes long species lists expensive and is a suspected cause of
    the -38 % name under-emission.

    `field_specific_selfcheck` (S5, OFAT): the self-check drops ungrounded level /
    ecosystem / service labels but RE-SCANS the text for omitted taxa - the default
    "drop failures" wording pushes every field toward fewer labels.

    `rules_after_text`: repeats R1-R4 + R8 as a short checklist after the document
    text, i.e. next to the place where the model writes its answer.

    `neighbor_stats`: one line with the label counts of the retrieved training
    neighbours (dynamic per-paper volume calibration; the static R18 rates were neutral).
    """
    if full_text:
        doc_text = "\n\n".join(f"### SECTION: {s['section_name']}\n{s['text']}" for s in sections)
    else:
        budget_per_sec = max(2500, max_total_chars // max(1, len(sections)))
        doc_text = "\n\n".join(f"### SECTION: {s['section_name']}\n{s['text'][:budget_per_sec]}" for s in sections)

    hab_list = field_spec["habitat"]["values"]
    lvl_list = field_spec["biodiversity_level"]["values"]
    grp_list = field_spec["taxa"]["subfields"]["species_group"]["values"]
    srv_cat_list = field_spec["ecosystem_service"]["subfields"]["category"]["values"]
    srv_term_list = field_spec["ecosystem_service"]["subfields"]["term"]["values"]
    ecat_list = field_spec["ecosystem_type"]["subfields"]["category"]["values"]
    eterm_list = field_spec["ecosystem_type"]["subfields"]["term"]["values"]

    if index_enums:
        hab_vals = _numbered_enum_str(hab_list)
        lvl_vals = _numbered_enum_str(lvl_list)
        grp_vals = _numbered_enum_str(grp_list)
        srv_cats = _numbered_enum_str(srv_cat_list)
        srv_terms = _numbered_enum_str(srv_term_list)
        ecat_idx = {v: i for i, v in enumerate(ecat_list, 1)}
        eterm_idx = {v: i for i, v in enumerate(eterm_list, 1)}
        eco_lines = []
        for raw_line in eco_category_map_str.splitlines():
            if raw_line.startswith("- ") and ": " in raw_line:
                cat_name, terms_json = raw_line[2:].split(": ", 1)
                c_i = ecat_idx.get(cat_name.strip())
                try:
                    t_names = json.loads(terms_json)
                except Exception:
                    t_names = []
                t_str = ", ".join(f"[{eterm_idx[t]}] {t}" for t in t_names if t in eterm_idx)
                eco_lines.append(f"- [{c_i}] {cat_name}: {t_str}")
        eco_block_str = "\n".join(eco_lines) if eco_lines else eco_category_map_str
    else:
        hab_vals = json.dumps(hab_list, ensure_ascii=False)
        lvl_vals = json.dumps(lvl_list, ensure_ascii=False)
        grp_vals = json.dumps(grp_list, ensure_ascii=False)
        srv_cats = json.dumps(srv_cat_list, ensure_ascii=False)
        srv_terms = json.dumps(srv_term_list, ensure_ascii=False)
        eco_block_str = eco_category_map_str
    examples_str = format_v4_examples(few_shot_examples)
    title = str(rec.get("bibtex_title") or "").strip()

    # R7, optionally extended by the DB pairing convention (93% of gold taxa
    # entries carry sci+german; 0 are latin-only): a scientific name always
    # comes with its common German name, translated if the paper is not German.
    r7 = (
        "R7 Taxa names: scientific names WITHOUT author/year ('Fagus sylvatica', not 'Fagus sylvatica L.'); "
        "genus only -> 'Genus spp.'; German names capitalized ('Rot-Buche'); at most 10 taxa entries (if more, give higher group)."
    )
    if pair_german:
        r7 += (
            " Every entry with a scientific_name MUST also carry german_name: give the common German name,"
            " translating it if the document is not German (e.g. 'Gadus morhua' -> 'Atlantischer Kabeljau');"
            " German-only collective entries are also valid (e.g. 'Wildbestäuber')."
        )
    # R7b (OFAT --taxa-rank-convention): the missing Dev names are mostly NOT missing
    # from the text - 52 of them sit inside the prompt - but higher taxa (Copepoda,
    # Cladocera, Annelida) and genera that R7 never declares valid, because R7 frames a
    # scientific name as a binomial or 'Genus spp.'. Gold records taxa at the rank the
    # document uses. R19 (ban group words) was rejected on both providers; R7b is the
    # opposite, evidence-based formulation.
    if taxa_rank_convention:
        r7 += (
            " R7b Taxa rank: the database records each taxon AT THE RANK THE DOCUMENT USES. "
            "Species binomials, genus names ('Quercus spp.' or 'Quercus' as written) and higher "
            "taxa ('Copepoda', 'Angiospermae', 'Aves') are all valid scientific_name values. "
            "Community, plankton, benthos and vegetation studies legitimately list many higher "
            "taxa: list every taxon the study examines at the rank the text names it.\n"
        )
    r7 += "\n\n"

    # Own service-precision rule (our P/R analysis: we emit services on 29/100 papers
    # where gold has 8; precision 0.20/0.11 — background mentions are the main FP source).
    r9 = ""
    if service_sharpen:
        r9 = (
            "R9 Ecosystem_service: label a service ONLY when THIS study itself examines, measures or"
            " quantifies it. Mentions in the background, motivation or outlook are NOT services."
            " Most papers have no service entry at all (about 8% of gold documents).\n\n"
        )

    # Field-focused positive examples for the sparse fields: document-similar
    # few-shots often carry empty labels for exactly these fields.
    field_examples = ""
    if field_shots:
        for field, shots in field_shots.items():
            if shots:
                field_examples += (
                    f"## Field-focused example for {field} (a training paper that HAS this field labelled)\n"
                    + format_v4_examples(shots)
                    + "\n\n"
                )

    # Negative few-shots (OFAT --negative-few-shots): kNN only ever shows positive
    # neighbours, so the model never sees that the database deliberately leaves a
    # field empty on textually similar papers. One compact negative example per
    # over-emitting field (biodiversity_level, ecosystem_service) restores that
    # convention without touching any threshold.
    negative_examples = format_negative_examples(negative_shots) if negative_shots else ""

    # Per-label habitat verdicts: the main prompt asks the model to check each of the
    # six values independently (default NO, verbatim-quote YES) instead of picking
    # salient ones — dedicated attention per label without a second API call.
    hab_line = f"1. habitat (choose 0..n): {hab_vals}\n"
    r10 = ""
    if habitat_per_label:
        if index_enums:
            hab_blocks = "\n".join(
                f"   - [{i}] {v} ({HABITAT_DEFINITIONS.get(v, '')})"
                for i, v in enumerate(hab_list, 1)
            )
        else:
            hab_blocks = "\n".join(
                f"   - {v} ({HABITAT_DEFINITIONS.get(v, '')})" for v in hab_list
            )
        hab_line = (
            "1. habitat: decide EACH of the six values independently, one by one; the "
            "default verdict is NO:\n" + hab_blocks + "\n"
            "   List ONLY the values whose verdict is YES (verbatim evidence below).\n"
        )
        r10 = (
            "R10 Habitat verdicts: the default per value is NO. YES requires a verbatim "
            "quote (3-60 words) showing the habitat as part of what THIS document studied "
            "- not a passing mention, not a citation of other work. Check every value "
            "individually even after a NO; breadth studies legitimately reach 3-6 YES.\n"
        )

    doc_type_note = ""
    if doc_type_scale:
        doc_type_note = (
            "## Document type (answer in the doc_type field)\n"
            "Classify the document: research = primary study or review; report = status/monitoring report\n"
            "by an authority or project; policy = law, regulation, strategy paper; brochure = informational\n"
            "handout; book = monograph. Report/policy/brochure documents very rarely carry ecosystem_service\n"
            "labels in the database.\n\n"
        )

    # R4 variant: the gold pool is 83% single-habitat papers ("usually 1"), but breadth
    # studies legitimately span up to six habitats — the recall-oriented wording lists
    # them all instead of anchoring on one.
    r4 = (
        "R4 Empirical rates: habitat ~94% (usually 1), taxa ~73%, biodiversity_level ~58%, "
        "ecosystem_type ~50% (usually <=1 pair), ecosystem_service ~22%. "
        "Empty is valid except usually habitat.\n"
    )
    if habitat_all:
        r4 = (
            "R4 Empirical rates: taxa ~73%, biodiversity_level ~58%, ecosystem_type ~50% "
            "(usually <=1 pair), ecosystem_service ~22%. Empty is valid except habitat (~94%). "
            "For habitat: list EVERY habitat the study covers - breadth studies legitimately "
            "span 3-6 of the six values; do not stop at the first match. R3 (main subject) "
            "still applies.\n"
        )

    r11 = ""
    # The reasoning placeholder mirrors the actual step list: with R19 the taxa step is
    # split into S2a (verbatim name inventory) + S2b (selection).
    reasoning_tmpl = "S1: ... S2a: ... S2b: ... S3: ... S4: ... S5: ..." if taxa_verbatim_first else "S1: ... S2: ... S3: ... S4: ... S5: ..."
    output_struct = (
        f'{{"reasoning": "{reasoning_tmpl}", "labels": ['
        '{"field": "habitat", "value": "<allowed>", "quote": "<verbatim quote>"}, '
        '{"field": "ecosystem_type", "category": "<allowed>", "term": "<allowed or null>", "quote": "<verbatim quote>"}, '
        '{"field": "biodiversity_level", "value": "<allowed>", "quote": "<verbatim quote>"}, '
        '{"field": "taxa", "species_group": "<allowed>", "scientific_name": "<name or null>", "german_name": "<name or null>", "collective_term": false, "quote": "<verbatim quote>"}, '
        '{"field": "ecosystem_service", "category": "<allowed>", "term": "<allowed or null>", "quote": "<verbatim quote>"}'
        "]}\n\n"
    )
    if index_enums:
        r11 = (
            "R11 Index decoding: Answer enum fields (habitat value, ecosystem_type category/term, "
            "biodiversity_level value, taxa species_group, ecosystem_service category/term) with "
            "integer indices into the numbered lists above (or null for optional term); "
            "scientific/german taxa names remain free text. Copy nothing.\n"
        )
        output_struct = (
            f'{{"reasoning": "{reasoning_tmpl}", "labels": ['
            '{"field": "habitat", "value": 1, "quote": "<verbatim quote>"}, '
            '{"field": "ecosystem_type", "category": 2, "term": 14, "quote": "<verbatim quote>"}, '
            '{"field": "biodiversity_level", "value": 1, "quote": "<verbatim quote>"}, '
            '{"field": "taxa", "species_group": 3, "scientific_name": "<name or null>", "german_name": "<name or null>", "collective_term": false, "quote": "<verbatim quote>"}, '
            '{"field": "ecosystem_service", "category": 1, "term": 5, "quote": "<verbatim quote>"}'
            "]}\n\n"
        )

    r12 = ""
    if taxa_group_rules:
        r12 = (
            'R12 Taxa species_group disambiguation: use "Andere Pflanzen" for non-vascular plants, '
            'mosses/bryophytes, lichens, and algae (NOT "Gefäßpflanzen", which is vascular plants only); '
            'use "Andere" for fungi, bacteria, microbes, plankton, or broad/mixed collective groups '
            '(e.g. macrozoobenthos, soil/macrofauna, general invertebrates — do NOT force broad '
            'collectives or non-animals into "Andere Wirbellose" or "Gefäßpflanzen").\n'
        )

    r13 = ""
    target_meta = f"Title: {title}"
    if level_systematics_v2:
        btype = str(rec.get("bibtex_type") or "unknown").strip()
        target_meta = f"Title: {title} (bibtex_type: {btype})"
        r13 = (
            "R13 Biodiversity_level systematics: label biodiversity_level ONLY when THIS document "
            "examines or analyzes concrete biodiversity patterns or metrics (species richness/lists, "
            "abundance, biomass, diversity indices, community shifts, habitat state, genetic/structural "
            "variation) — leave [] for chronicles, field guides, brochures, species profiles, or general "
            "books/overviews without biodiversity analysis (book/misc/incollection rarely carry levels). "
            "Artenvielfalt (species richness, Artenzahl, diversity indices, species lists/gains/losses) "
            "and Zusammensetzung der Artengemeinschaft (community composition, abundance/biomass comparisons "
            "across sites/treatments/time, dissimilarity) frequently CO-OCCUR — label BOTH whenever both "
            "species richness/counts and community/abundance shifts are examined. Include Habitatdiversität "
            "when the study examines the state, decline, heterogeneity, mosaic, or conservation of "
            "habitats/biotopes (e.g. wetlands, floodplains, field margins, landscapes), even without a "
            "numeric diversity index.\n"
        )
    elif level_systematics:
        btype = str(rec.get("bibtex_type") or "unknown").strip()
        target_meta = f"Title: {title} (bibtex_type: {btype})"
        r13 = (
            "R13 Biodiversity_level systematics: label biodiversity_level ONLY when THIS document "
            "quantitatively measures, compares, or analyzes biodiversity metrics (species count/richness, "
            "abundance, biomass, diversity indices, genetic/habitat metrics) — leave [] for chronicles, "
            "field guides, brochures, species profiles, or general books/overviews (book/misc/incollection "
            "rarely carry levels). Distinguish Artenvielfalt (species richness, Artenzahl, alpha-diversity "
            "indices) from Zusammensetzung der Artengemeinschaft (community composition, abundance/biomass "
            "comparisons, species inventories across sites/time, dissimilarity — do NOT default every "
            "abundance/community study to Artenvielfalt). Include Habitatdiversität when the study examines "
            "the state, decline, heterogeneity, mosaic, or conservation of habitats/biotopes (e.g. wetlands, "
            "floodplains, field margins, landscapes), even without a numeric diversity index.\n"
        )
    elif level_systematics_v3:
        btype = str(rec.get("bibtex_type") or "unknown").strip()
        target_meta = f"Title: {title} (bibtex_type: {btype})"
        # v3 = v2 with ONE sentence replaced: the "frequently CO-OCCUR - label BOTH"
        # push becomes an independent-evidence rule for Zusammensetzung, the single
        # biggest biodiversity_level FP motor on Dev-100 (24 FP vs 17 TP).
        r13 = (
            "R13 Biodiversity_level systematics: label biodiversity_level ONLY when THIS document "
            "examines or analyzes concrete biodiversity patterns or metrics (species richness/lists, "
            "abundance, biomass, diversity indices, community shifts, habitat state, genetic/structural "
            "variation) — leave [] for chronicles, field guides, brochures, species profiles, or general "
            "books/overviews without biodiversity analysis (book/misc/incollection rarely carry levels). "
            "Artenvielfalt = species richness, Artenzahl, diversity indices, species lists/gains/losses. "
            "Zusammensetzung der Artengemeinschaft = ONLY if the study compares abundance, biomass or "
            "community composition across sites, treatments or time. The two are independent: label each "
            "only on its own evidence. Include Habitatdiversität when the study examines the state, "
            "decline, heterogeneity, mosaic, or conservation of habitats/biotopes (e.g. wetlands, "
            "floodplains, field margins, landscapes), even without a numeric diversity index.\n"
        )

    r14 = ""
    if eco_type_systematics:
        btype = str(rec.get("bibtex_type") or "unknown").strip()
        target_meta = f"Title: {title} (bibtex_type: {btype})"
        r14 = (
            "R14 Ecosystem_type systematics: label ecosystem_type ONLY when THIS document examines "
            "a specific, concrete biotope/ecosystem type — leave [] for broad overview reports, reviews, "
            "books, brochures, or pure soil studies without a specific biotope focus (pure soil studies "
            "are ~97% empty; generic grazing/grassland or shelf-sea overview papers without a concrete "
            "biotope study stay empty). When inland waters or floodplains (rivers, streams, Auen, "
            "riparian zones) are studied, check category II (Fließende Gewässer / Stehende Gewässer — "
            "~85% of inland-water studies carry an ecosystem_type).\n"
        )

    eco_menu_block = ""
    if eco_term_candidates:
        cand_lines = "\n".join(
            f"   * {cat} / {term} (prior p={prob:.2f})" for cat, term, prob in eco_term_candidates
        )
        eco_menu_block = (
            "   Top-8 likely ecosystem_type candidates from corpus classifier "
            "(verify strictly against the text; [] or any other allowed term above remains valid):\n"
            f"{cand_lines}\n"
        )

    # R15 (OFAT --level-composition-rule): the Dev-100 failure analysis shows
    # "Zusammensetzung der Artengemeinschaft" is the single biggest FP motor in
    # biodiversity_level (24 FP vs 17 TP, precision 0.41) because the model
    # sprays it onto any paper that mentions biodiversity in general. The rule
    # asks for concrete abundance/assemblage comparison data instead.
    r15 = ""
    if level_composition_rule:
        r15 = (
            "R15 Composition rule: emit \"Zusammensetzung der Artengemeinschaft\" ONLY when the paper "
            "shows abundance- or community-comparison data (community composition, assemblages, "
            "abundance/biomass comparisons across sites, treatments or time, species-by-site tables). "
            "General biodiversity statements, diversity goals, or a list of species without comparison "
            "are NOT enough - in that case use Artenvielfalt only, or no level at all.\n"
        )

    # R16 (OFAT --floodplain-rule): the Train/Dev audit shows floodplain (Auen)
    # studies are systematically annotated as ecosystem_type category II
    # (Fließende Gewässer), never as forest - even when the study site is a
    # floodplain forest (evidence: audit papers 3LGPK6BL, 6BKNRKUA).
    r16 = ""
    if floodplain_rule:
        r16 = (
            "R16 Floodplain rule: studies of floodplains or floodplain forests (Auen, Auenwald, "
            "Flussauen, riparian/floodplain forest, periodic inundation) are annotated in the database "
            "as ecosystem_type category \"II Biotoptypengruppen der Binnengewässer\" with the term "
            "\"Fließende Gewässer\" - NOT as forest/\"Wald\" and NOT under category III. When the "
            "study site is a floodplain, choose II / Fließende Gewässer even if the vegetation is "
            "woody; the habitat label may still be \"Binnengewässer und Auen\".\n"
        )

    # R18: per-field VOLUME calibration derived from the measured error direction
    # (C1 fields over-emit +12-36%, names under-emit -33-38% against gold volumes).
    r18 = ""
    if volume_calibration:
        r18 = (
            "R18 Volume calibration (empirical database rates PER PAPER): biodiversity_level: "
            "usually 0 or 1 value, rarely 2+ - only when several DISTINCT diversity measures are "
            "explicitly quantified. ecosystem_type: usually 0 or 1 pair. taxa: when taxa are "
            "studied, list 2-5 SPECIFIC names - the database records concrete species/genus "
            "names, NOT group abstractions (no 'Plantae'/'Aves' when species are named); "
            "group-level entries only for genuinely collective mentions. habitat: all mentioned "
            "habitats, typically 1.\n"
        )

    # R19 (OFAT --taxa-verbatim-first): two thirds of the scientific-name false
    # negatives on Dev-100 are abstraction cases - the text names concrete species,
    # but the record carries group labels ("Plantae", "Aves", "Insekten"). The rule
    # only restates the database convention that taxa entries are concrete names.
    r19 = ""
    if taxa_verbatim_first:
        r19 = (
            "R19 Concrete names: the database records concrete species/genus names. Never abstract a "
            "species list that the text actually names into a group such as 'Plantae', 'Aves', "
            "'Insekten' or 'Gefäßpflanzen' - those group words only serve the species_group field. "
            "A group-level taxa entry is allowed ONLY when the text itself names no concrete taxon "
            "for that group (a genuine collective mention such as 'macrozoobenthos'), and then set "
            "collective_term to true.\n"
        )

    # R20 (OFAT --negative-few-shots): kNN few-shots are positive-only. The block
    # itself is emitted by format_negative_examples(); this rule just names the
    # convention the examples illustrate.
    r20 = ""
    if negative_shots:
        r20 = (
            "R20 Negative examples: the block 'Negative examples (this is the database convention)' "
            "below shows training papers that are textually similar to this one but were stored with "
            "an EMPTY field. Empty is a valid and frequent database answer for biodiversity_level "
            "(~42% of papers) and ecosystem_service (~78% of papers): if this study does not itself "
            "measure diversity concepts or services, answer [] exactly like those examples.\n"
        )

    # S2 reasoning step (OFAT --taxa-verbatim-first): a name-inventory step before the
    # selection step. The inventory forces the model to read concrete names off the text
    # before it may abstract anything, which is where the sci-name FNs are produced.
    s2_line = "S2 Organisms -> taxa\n"
    if taxa_verbatim_first:
        s2_line = (
            "S2a List EVERY species/genus name mentioned in the text verbatim (names only, no selection).\n"
            "S2b From that list, select the studied taxa for the record (rule R7 applies).\n"
        )

    # S5 self-check (OFAT --field-specific-selfcheck): "drop failures" pushes EVERY
    # field toward fewer labels - right for the over-emitting level/eco/service fields,
    # wrong for the under-emitting taxa names (-38 % volume on Dev-100).
    s5_line = "S5 Self-check: verify allowed list, exact quote, main subject (R3); drop failures."
    if field_specific_selfcheck:
        s5_line = (
            "S5 Self-check, per field: for biodiversity_level, ecosystem_type and ecosystem_service "
            "drop every label without a clear verbatim quote or without main-subject evidence (R3); "
            "for taxa, re-scan the text for named organisms and check that no studied taxon was omitted."
        )

    # R2b (OFAT --shared-taxa-quote): one 3-60 word quote per label makes a 16-species
    # list cost 16 quotes; a shared species-list / table-row quote is still verbatim evidence.
    r2b = ""
    if shared_taxa_quote:
        r2b = (
            "R2b Several taxa entries may share ONE quote when that quote is a species list, "
            "table row or sentence naming them together.\n"
        )

    # Checklist after the text (OFAT --rules-after-text): ~16k characters separate the
    # hard rules from the answer; this repeats them next to the output position. It adds
    # no new instruction, it only restates R1-R4 and R8.
    final_check = ""
    if rules_after_text:
        final_check = (
            "\n\n## Final check before you answer\n"
            "- Copy every value character by character from the allowed lists (R1).\n"
            "- Every label needs a verbatim quote of 3 to 60 words from the text above (R2).\n"
            "- Label only what THIS document is mainly about; ignore background and cited work (R3).\n"
            "- Empty lists are valid (except habitat, which is almost always present) (R4).\n"
            "- Answer with ONE JSON object only (R8)."
        )

    # Dynamic neighbour statistics (OFAT --neighbor-stats): the retrieved training
    # neighbours already sit in the prompt; their label COUNTS are the per-paper volume
    # anchor that the static R18 rates could not provide.
    neighbor_line = ""
    if neighbor_stats and few_shot_examples:
        def _count(ex: dict[str, Any], key: str) -> int:
            return len((ex.get("gold_json") or {}).get(key) or [])

        n_ex = len(few_shot_examples)
        neighbor_line = (
            f"The {n_ex} similar documents have "
            + " / ".join(str(_count(ex, "taxa")) for ex in few_shot_examples) + " taxa entries, "
            + " / ".join(str(_count(ex, "biodiversity_level")) for ex in few_shot_examples) + " biodiversity_level values, "
            + " / ".join(str(_count(ex, "habitat")) for ex in few_shot_examples) + " habitat values and "
            + " / ".join(str(_count(ex, "ecosystem_service")) for ex in few_shot_examples)
            + " ecosystem_service pairs.\n\n"
        )

    hab_appendix = build_habitat_evidence_appendix(sections) if habitat_appendix else ""

    return (
        f"## Task\nRead the text below ({target_meta}) and fill the record described in \"Fields\". "
        "Work through the reasoning steps first, then give the record.\n\n"
        f"## Fields\n"
        f"{hab_line}"
        f"2. ecosystem_type (choose 0..n pairs of category and term; term must belong to its category):\n{eco_block_str}\n{eco_menu_block}"
        f"3. biodiversity_level (choose 0..n): {lvl_vals}\n"
        f"4. taxa (0..n entries): species_group (choose 1): {grp_vals}; plus scientific_name and german_name (rule R7).\n"
        f"5. ecosystem_service (choose 0..n pairs; term is optional):\n"
        f"   category: {srv_cats}\n"
        f"   term: {srv_terms}\n\n"
        f"{hab_appendix}"
        "## Hard rules\n"
        "R1 Allowed values only: copy values character by character.\n"
        "R2 No label without evidence: every label needs a verbatim \"quote\" (3 to 60 words from the text below, no \"...\").\n"
        f"{r2b}"
        "R3 Main subject only: label what THIS document is mainly about (studies, reviews, reports, policy papers, books). Ignore single examples, background, or citations of other work.\n"
        f"{r4}"
        "R5 No world knowledge about locations/methods not in text (except R7 taxa names, and habitat may be derived from described environment).\n"
        "R6 Consistency: ecosystem_type term must match its category.\n"
        f"{r7}"
        f"{r9}"
        f"{r10}"
        f"{r11}"
        f"{r12}"
        f"{r13}"
        f"{r14}"
        f"{r15}"
        f"{r16}"
        f"{r18}"
        f"{r19}"
        f"{r20}"
        "R8 Answer with ONE JSON object only.\n\n"
        "## Reasoning steps (write into \"reasoning\", max 120 words)\n"
        "S1 Study system -> habitat, ecosystem_type\n"
        f"{s2_line}"
        "S3 Measurements -> biodiversity_level\n"
        "S4 Services -> ecosystem_service\n"
        f"{s5_line}\n\n"
        + doc_type_note +
        "## Output structure\n"
        + output_struct +
        "## How the database labelled similar documents (training examples)\n"
        f"{neighbor_line}"
        f"{examples_str}\n\n"
        + (LEVEL_FOLD_BLOCK + "\n\n" if level_fold else "")
        + field_examples
        + negative_examples
        + f"## Text\n<<<\n{doc_text}\n>>>"
        + final_check
    )


# Dedicated biodiversity_level decision rules folded into the main prompt
# (--level-fold). Compact adaptation of Minh's level_v1 field prompt: her enum
# definitions, base rates and main-subject rules, without the confidence field
# (our output schema has none) and without a second LLM call.
LEVEL_FOLD_BLOCK = """## biodiversity_level decision guide (apply to field 3)
Levels are labelled only when THIS document examines biodiversity at that level: it
measures, compares, models or reviews it as a main subject. A level that appears only
as background, as a goal in the introduction, or in citations of other work is NOT labelled.
- Artenvielfalt (~two thirds of labelled documents): species richness, species numbers,
  diversity indices (Shannon, Simpson), species lists/inventories, species gains and losses.
- Zusammensetzung der Artengemeinschaft (~one third): community composition, abundance or
  biomass of several species compared between sites/treatments/years, community shifts,
  microbial communities from sequencing.
- Habitatdiversität (~one in six): several habitat/biotope types compared, habitat
  heterogeneity, state or loss of habitats, habitat mosaics.
- Funktionelle Diversität (~one in six): functional groups, functional traits, multifunctionality,
  effects of diversity on ecosystem functions.
- Genetische Diversität (~one in fifteen): genetic variation, genotypes, molecular markers,
  population genetics.
- Strukturelle Diversität (~one in fifteen): stand or vegetation structure, layers, deadwood,
  mixed vs. pure stands, structural habitat heterogeneity.
- Phylogenetische Diversität (rare): phylogenetic diversity/relatedness, phylogenetic trees.
About four in ten documents get NO level at all (e.g. physiology, growth or behaviour studies
without comparing species; soil/water/climate processes; policy or services without biodiversity
data) - an empty list is a valid answer. Check every level on its own; typical pairs are
Artenvielfalt + Zusammensetzung der Artengemeinschaft, + Habitatdiversität, + Funktionelle Diversität.
Label "possible but doubtful" cases only when a concrete measurement or comparison is described."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Architecture 3: RAG-Anchored Section Routing Pipeline")
    parser.add_argument("--provider", choices=list(PROVIDERS.keys()), default="saia")
    parser.add_argument("--model", default="deepseek-v4.1-flash-1017")
    parser.add_argument("--top-k", type=int, default=2, help="Number of kNN training anchors")
    parser.add_argument("--grobid-url", default=None)
    parser.add_argument("--docling", action="store_true", help="Use IBM Docling Markdown parser")
    parser.add_argument("--minh-json", action="store_true", help="Use Minh's full Docling JSON cache (OCR + page markers)")
    parser.add_argument("--marker", action="store_true", help="Use Marker PDF Markdown cache")
    parser.add_argument("--auto-parser", action="store_true", help="Route between GROBID and Marker using objective TEI/text signals")
    parser.add_argument("--full-text", action="store_true", help="Do not truncate sections; split only if >80k chars")
    parser.add_argument("--focus-prompt", action="store_true", help="Use document-focus wording + train base-rates (v2 insight)")
    parser.add_argument("--detox-rag", action="store_true", help="Char n-gram retrieval + strip taxa from kNN anchors")
    parser.add_argument("--role-budget", action="store_true", help="28k role-weighted section budget (Methods/Results prioritized)")
    parser.add_argument("--budget-chars", type=int, default=16000, help="Total character budget distributed across sections in the prompt (default 16000)")
    parser.add_argument("--evidence-gates", action="store_true", help="Require verbatim quote evidence on sparse fields")
    parser.add_argument("--clean-taxa", action="store_true", help="Do not fabricate '-' or species_group fallbacks in taxa")
    parser.add_argument("--self-check-reasoning", action="store_true", help="Structured S1-S5 self-check reasoning + R7 taxa spelling rules")
    parser.add_argument("--per-label-quotes", action="store_true", help="Flat labels JSON with 3-60 word verbatim quote check on every label")
    parser.add_argument("--eco-category-map", action="store_true", help="Group allowed ecosystem_type terms under each category")
    parser.add_argument("--level-prompt", action="store_true", help="Focused second call (level_v1) for biodiversity_level")
    parser.add_argument("--level-fold", action="store_true", help="Fold biodiversity_level decision rules into the main prompt (no second call)")
    parser.add_argument("--service-gate", action="store_true", help="Drop ecosystem_service labels when none of the retrieved training neighbours has any")
    parser.add_argument("--german-plural-norm", action="store_true", help="Map predicted German taxa names to their unique train-vocabulary variant (e.g. Seehund -> Seehunde)")
    parser.add_argument("--german-pairing-names", action="store_true", help="Prompt rule: every scientific_name entry must also carry its German name (DB pairing convention)")
    parser.add_argument("--eco-type-land-rule", action="store_true", help="Drop eco-type entries with term 'Äcker und Ackerbrachen' or no term when all habitats are land-only (train-derived rule)")
    parser.add_argument("--service-sharpen", action="store_true", help="Prompt rule: label services only when the study itself examines/measures them (own precision rule)")
    parser.add_argument("--part-chars", type=int, default=80000, help="Full-text mode: character budget per part call (lower it for small-context models, e.g. 4000 for EuroLLM)")
    parser.add_argument("--habitat-all", action="store_true", help="R4 wording: list every habitat instead of anchoring on 'usually 1' (habitat recall OFAT)")
    parser.add_argument("--habitat-per-label", action="store_true", help="Main prompt: independent per-habitat verdicts (default-NO, quote-evidenced YES) instead of choose-0..n")
    parser.add_argument("--habitat-appendix", action="store_true", help="Evidence appendix: keyword excerpts for all 6 habitats from the FULL text + R17 database convention rule")
    parser.add_argument("--volume-calibration", action="store_true", help="R18: per-field volume calibration referenced to measured gold label volumes (level/eco sparser, taxa names more specific)")
    parser.add_argument("--taxa-verbatim-first", action="store_true", help="R19: S2a verbatim inventory of every species/genus named, then S2b selects the studied taxa (concrete names, no group abstractions)")
    parser.add_argument("--negative-few-shots", action="store_true", help="R20: inject one negative kNN example per over-emitting field (similar Train paper with EMPTY biodiversity_level / ecosystem_service)")
    parser.add_argument("--level-systematics-v3", action="store_true", help="R13 v3: v2 level systematics with the CO-OCCUR push replaced by an independent-evidence rule for Zusammensetzung (level precision OFAT)")
    parser.add_argument("--taxa-rank-convention", action="store_true", help="R7b: record taxa at the rank the document uses (genera and higher taxa are valid scientific_name values)")
    parser.add_argument("--shared-taxa-quote", action="store_true", help="R2b: several taxa entries may share one species-list / table-row quote")
    parser.add_argument("--field-specific-selfcheck", action="store_true", help="S5 per field: drop ungrounded level/eco/service labels, but re-scan for omitted taxa")
    parser.add_argument("--rules-after-text", action="store_true", help="Repeat R1-R4 + R8 as a short checklist after the document text")
    parser.add_argument("--neighbor-stats", action="store_true", help="One line with the label counts of the retrieved training neighbours (dynamic volume calibration)")
    parser.add_argument("--log-quote-drops", action="store_true", help="Write every label dropped by the verbatim-quote check to <run_id>_quote_drops.jsonl (audit only)")
    parser.add_argument("--german-glossary", action="store_true", help="Fill missing german_name labels from the train-derived Latin->German glossary")
    parser.add_argument("--field-retrieval", action="store_true", help="Add positive field-focused training examples for ecosystem_service and biodiversity_level")
    parser.add_argument("--doc-type-scale", action="store_true", help="Ask for a doc_type and drop ecosystem_service on report/policy/brochure/book documents")
    parser.add_argument("--split", choices=["dev", "train"], default="dev", help="Evaluate the dev-100 split (default) or train papers (router verification; needs --knn-exclude-self)")
    parser.add_argument("--ids-file", default=None, help="Optional file with paper ids to run (one per line); defaults to all ids of the split")
    parser.add_argument("--knn-exclude-self", action="store_true", help="Exclude the paper itself from kNN few-shot retrieval (mandatory for train-split scoring)")
    parser.add_argument("--v4-prompt", action="store_true", help="Use Minh Anh's cohesive prompt v4 + compact k=3 examples + 3-60w quote check")
    parser.add_argument("--bilingual-knn", action="store_true", help="Use bilingual char_wb 3-5 TF-IDF retrieval without stripping taxa")
    parser.add_argument("--knn-real-text", action="store_true", help="Retrieve few-shot neighbours over the cached first-pages text (<id>_p2.txt) instead of Train titles only (retrieval OFAT)")
    parser.add_argument("--knn-exclude-near-dup", type=float, default=0.0,
                        help="Skip few-shot neighbours whose cosine similarity to the query is at least this "
                             "value (near-duplicate guard for train-split scoring; 0 = off, 0.95 recommended)")
    parser.add_argument("--log-label-features", action="store_true",
                        help="Write <run_id>_label_features.jsonl: every raw label with its quote, the quote "
                             "position in the text and whether it also occurs in the prompt window "
                             "(training data for a learned label filter; no effect on the predictions)")
    parser.add_argument("--raw-fulltext", action="store_true", help="Unfiltered full AutoParser text in 1 call + strict exact-enum normalization")
    parser.add_argument("--index-enums", action="store_true", help="Number enum lists in v4 prompt and decode returned integer indices")
    parser.add_argument("--doctype-knn", action="store_true", help="Stratum-aware kNN retrieval (prefer same article/non-article document regime)")
    parser.add_argument("--taxa-group-rules", action="store_true", help="Add R12 species_group disambiguation for Andere and Andere Pflanzen in v4 prompt")
    parser.add_argument("--taxon-group-map", action="store_true", help="Post-process taxa.species_group via 100%%-pure train taxon->group map (>=2 train papers)")
    parser.add_argument("--level-systematics", action="store_true", help="Expose target bibtex_type + R13 train-derived biodiversity_level systematics in v4 prompt")
    parser.add_argument("--level-systematics-v2", action="store_true", help="Calibrated R13b: target bibtex_type + co-occurrence-preserving biodiversity_level systematics")
    parser.add_argument("--eco-type-systematics", action="store_true", help="Expose target bibtex_type + R14 train-derived ecosystem_type systematics in v4 prompt")
    parser.add_argument("--level-composition-rule", action="store_true", help="R15: emit 'Zusammensetzung der Artengemeinschaft' only when abundance/community-comparison data is shown (level precision OFAT)")
    parser.add_argument("--floodplain-rule", action="store_true", help="R16: floodplain/Auen studies -> ecosystem_type II / Fließende Gewässer, never forest (train-gold convention OFAT)")
    parser.add_argument("--eco-term-menu", action="store_true", help="Inject Train-908 TF-IDF Top-8 likely ecosystem_type term candidates into v4 prompt")
    parser.add_argument("--sparse-level-doctype-gate", action="store_true", help="Drop biodiversity_level on Train-908 >=80%%-empty bibtex_types (book/incollection/misc; R2d)")
    parser.add_argument("--habitat-detector-preds", default=None, help="Optional JSONL path of a trained habitat detector (e.g. hab_v3d_ptuned) to union into habitat")
    parser.add_argument("--megabook-hmt-chars", type=int, default=0, help="If >0, documents >= --megabook-min-bytes use Head+Mid+Tail full-text sampling of this total char budget")
    parser.add_argument("--megabook-min-bytes", type=int, default=250000, help="Byte threshold for triggering adaptive Megabook Head+Mid+Tail context (default 250000)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=42,
        help="Decoding seed for providers that expose it (SAIA). The self-consistency "
        "night runner uses 42/43/44 to draw three independent samples; non-default seeds "
        "are appended to the run id so their predictions never overwrite the seed-42 run.",
    )
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional tag appended to the run id / output directory. Used by "
        "scripts/night_selfconsistency.sh so the three seed runs keep separate checkpoints.",
    )
    parser.add_argument("--rpm", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    # Propagate the decoding seed to the shared OpenAI-compatible client (read in
    # OpenAICompatClient.__init__ via the environment). This keeps the client signature
    # untouched and makes the seed visible to every provider call of this process.
    os.environ["LLM_SAMPLING_SEED"] = str(args.sampling_seed)

    t0 = time.time()
    if args.split == "train":
        gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
        if args.ids_file:
            dev_ids = [l.strip() for l in Path(args.ids_file).read_text().splitlines() if l.strip()]
        else:
            dev_ids = sorted(gold.keys())
    else:
        gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
        if args.ids_file:
            dev_ids = [l.strip() for l in Path(args.ids_file).read_text().splitlines() if l.strip()]
        else:
            dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    if args.limit:
        dev_ids = dev_ids[: args.limit]

    pdf_dir = REPO_ROOT / ("data/raw_pdfs/train" if args.split == "train" else "data/raw_pdfs/dev")
    train_text_dir = REPO_ROOT / "data/parsed_text/train"

    print("Building TF-IDF kNN index over 908 training papers...")
    train_records = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    german_vocab = build_german_vocab(train_records)
    german_glossary = build_german_glossary(train_records) if args.german_glossary else None
    taxon_group_maps = build_taxon_group_maps(train_records) if args.taxon_group_map else None
    sparse_level_doctypes = build_sparse_level_doctypes(train_records) if args.sparse_level_doctype_gate else set()
    hab_detector_preds = load_jsonl_by_id(Path(args.habitat_detector_preds)) if args.habitat_detector_preds else None
    eco_term_predictor = EcoTermMenuPredictor(train_records, train_text_dir) if args.eco_term_menu else None
    field_retriever = FieldShotRetriever(train_records, train_text_dir) if args.field_retrieval else None
    negative_retriever = (
        NegativeShotRetriever(train_records, train_text_dir) if args.negative_few_shots else None
    )
    retriever = TrainKNNRetriever(
        train_records,
        train_text_dir,
        detox_rag=args.detox_rag,
        bilingual_knn=args.bilingual_knn,
        doctype_knn=args.doctype_knn,
        real_train_text=args.knn_real_text,
        near_dup_threshold=args.knn_exclude_near_dup,
    )
    # Make the retrieval corpus visible in every log: without --knn-real-text the Train
    # cache naming (<id>_p2.txt) is missed and every neighbour is retrieved by TITLE.
    _n_real = sum(1 for zid in retriever.train_ids if (train_text_dir / f"{zid}.txt").exists())
    _n_p2 = sum(1 for zid in retriever.train_ids if (train_text_dir / f"{zid}_p2.txt").exists())
    print(
        f"kNN corpus: {len(retriever.train_ids)} Train papers | real-text retrieval="
        f"{args.knn_real_text} | <id>.txt={_n_real} | <id>_p2.txt={_n_p2} "
        f"(title-only neighbours when real-text retrieval is off)",
        flush=True,
    )
    majority_learned = fit_majority_model(train_records)

    train_rates_note = ""
    if args.focus_prompt and train_records:
        n_tr = len(train_records)
        rates = {
            f: round(100 * sum(1 for r in train_records.values() if r.get(f)) / n_tr)
            for f in ("habitat", "biodiversity_level", "ecosystem_type", "taxa", "ecosystem_service")
        }
        train_rates_note = (
            f" Empirical database non-empty rates: habitat={rates['habitat']}%, "
            f"biodiversity_level={rates['biodiversity_level']}%, ecosystem_type={rates['ecosystem_type']}%, "
            f"taxa={rates['taxa']}%, ecosystem_service={rates['ecosystem_service']}%."
        )

    # Load official field specifications & build system prompt
    field_spec = load_field_spec()
    system_prompt = V4_SYSTEM_PROMPT if args.v4_prompt else (SYSTEM_PROMPT + "\n\nFIELD SCHEMA & GUIDELINES:\n" + format_field_spec(field_spec))

    eco_category_map_str = ""
    if args.eco_category_map or args.v4_prompt:
        cat_terms: dict[str, set[str]] = {c: set() for c in field_spec["ecosystem_type"]["subfields"]["category"]["values"]}
        for r in train_records.values():
            for et in r.get("ecosystem_type") or []:
                c, t = et.get("category"), et.get("term")
                if c in cat_terms and t:
                    cat_terms[c].add(t)
        eco_category_map_str = "\n".join(f"- {c}: {json.dumps(sorted(ts), ensure_ascii=False)}" for c, ts in cat_terms.items())

    if args.dry_run:
        client: Any = DryRunMockClient(train_records)
        actual_model = "dryrun-mock"
    else:
        actual_model = args.model
        client = RobustOpenAICompatClient(args.provider, actual_model, args.temperature, args.rpm)

    model_slug = actual_model.replace("/", "_").replace(":", "_")
    if args.auto_parser:
        parser_suffix, parser_label = "_autoparser", " + AutoParser"
    elif args.marker:
        parser_suffix, parser_label = "_marker", " + Marker"
    elif args.docling:
        parser_suffix, parser_label = "_docling", " + Docling"
    elif args.minh_json:
        parser_suffix, parser_label = "_minhjson", " + MinhDoclingJSON"
    elif args.grobid_url:
        parser_suffix, parser_label = "_grobid", " + GROBID"
    else:
        parser_suffix, parser_label = "", ""

    opt_suffix = "".join([
        "_full" if args.full_text else "",
        "_focus" if args.focus_prompt else "",
        "_detox" if args.detox_rag else "",
        "_role" if args.role_budget else "",
        "_ev" if args.evidence_gates else "",
        "_ctaxa" if args.clean_taxa else "",
        "_s5" if args.self_check_reasoning else "",
        "_plq" if args.per_label_quotes else "",
        "_ecomap" if args.eco_category_map else "",
        "_lvl" if args.level_prompt else "",
        "_v4" if args.v4_prompt else "",
        "_biknn" if args.bilingual_knn else "",
        "_rawft" if args.raw_fulltext else "",
        "_lvlf" if args.level_fold else "",
        "_svcg" if args.service_gate else "",
        "_gpn" if args.german_plural_norm else "",
        "_pgn" if args.german_pairing_names else "",
        "_ectl" if args.eco_type_land_rule else "",
        "_svs" if args.service_sharpen else "",
        "_ggl" if args.german_glossary else "",
        "_fldr" if args.field_retrieval else "",
        "_dtsc" if args.doc_type_scale else "",
        "_haball" if args.habitat_all else "",
        "_habpl" if args.habitat_per_label else "",
        "_habapp" if args.habitat_appendix else "",
        "_volcal" if args.volume_calibration else "",
        "_taxv" if args.taxa_verbatim_first else "",
        "_negfs" if args.negative_few_shots else "",
        "_lvlsys3" if args.level_systematics_v3 else "",
        "_trc" if args.taxa_rank_convention else "",
        "_stq" if args.shared_taxa_quote else "",
        "_fss" if args.field_specific_selfcheck else "",
        "_rat" if args.rules_after_text else "",
        "_nbst" if args.neighbor_stats else "",
        "_knnrt" if args.knn_real_text else "",
        (f"_nd{int(round(args.knn_exclude_near_dup * 100))}" if args.knn_exclude_near_dup > 0 else ""),
        "_idx" if args.index_enums else "",
        "_dtknn" if args.doctype_knn else "",
        "_tgrp" if args.taxa_group_rules else "",
        "_tgm" if args.taxon_group_map else "",
        "_lvlsys" if args.level_systematics else "",
        "_lvlsys2" if args.level_systematics_v2 else "",
        "_ecosys" if args.eco_type_systematics else "",
        "_lcomp" if args.level_composition_rule else "",
        "_flood" if args.floodplain_rule else "",
        "_ecomenu" if args.eco_term_menu else "",
        "_r2d" if args.sparse_level_doctype_gate else "",
        "_habdet" if args.habitat_detector_preds else "",
        (f"_pc{args.part_chars // 1000}k" if (args.full_text and args.part_chars != 80000) else ""),
        "_tr" if args.split == "train" else "",
        (f"_b{args.budget_chars // 1000}k" if args.budget_chars != 16000 else ""),
        (f"_mbhmt{args.megabook_hmt_chars // 1000}k" if args.megabook_hmt_chars > 0 else ""),
        # Self-consistency reruns get their own run directory: an explicit --run-tag wins,
        # otherwise a non-default decoding seed is appended.
        (f"_{re.sub(r'[^A-Za-z0-9_-]+', '', args.run_tag)}" if args.run_tag
         else (f"_sc{args.sampling_seed}" if args.sampling_seed != 42 else "")),
    ])
    run_model_id = f"{MODEL_BASE_ID}_{args.provider}_{model_slug}{parser_suffix}{opt_suffix}"
    run_title = f"Architecture 3 (RAG-Anchored Sections{parser_label}{opt_suffix}): {actual_model}"

    ckpt_dir = REPO_ROOT / "outputs" / CATEGORY / run_model_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_dir / f"{run_model_id}_checkpoint.jsonl"
    # Sidecar for --log-label-features: one JSON line per paper part, appended as the
    # run goes (resume-safe; the predictions are written separately and never read it).
    feat_file = (ckpt_dir / f"{run_model_id}_label_features.jsonl") if args.log_label_features else None

    predictions: dict[str, dict[str, Any]] = {}
    # Audit sink for --log-quote-drops: paper id -> labels removed by the quote check.
    quote_drops: dict[str, list[dict[str, Any]]] = {}
    if ckpt_file.exists():
        for line in ckpt_file.read_text().splitlines():
            if line.strip():
                try:
                    obj = json.loads(line)
                    predictions[obj["zotitem_ptr_id"]] = obj
                except Exception:
                    pass

    print(f"=== Starting {run_title} | Papers: {len(dev_ids)} (resumed: {len(predictions)}) ===")

    for i, zot_id in enumerate(dev_ids, 1):
        if zot_id in predictions:
            continue

        rec = gold[zot_id]
        if args.raw_fulltext:
            sections = extract_raw_auto_text(
                zot_id, rec, pdf_dir, args.grobid_url or "http://127.0.0.1:8070"
            )
        elif args.auto_parser:
            sections = extract_auto_routed_sections(
                zot_id, rec, pdf_dir, args.grobid_url or "http://127.0.0.1:8070"
            )
        elif args.marker:
            sections = extract_marker_sections(zot_id, rec, pdf_dir)
        elif args.docling:
            sections = extract_docling_sections(zot_id, rec, pdf_dir)
        elif args.minh_json:
            sections = extract_minh_json_sections(zot_id, rec, pdf_dir)
        elif args.grobid_url:
            sections = extract_grobid_chunks(zot_id, rec, pdf_dir, args.grobid_url)
        else:
            sections = extract_semantic_sections(zot_id, rec, pdf_dir)

        effective_budget = args.budget_chars
        if args.megabook_hmt_chars > 0:
            full_candidates = [
                REPO_ROOT / f"data/parsed_text/marker_{args.split}/{zot_id}.md",
                REPO_ROOT / f"data/parsed_text/{args.split}_full/{zot_id}_full.txt",
            ]
            best_full = ""
            for fc in full_candidates:
                if fc.exists():
                    ft = fc.read_text(encoding="utf-8", errors="ignore").strip()
                    if len(ft.encode("utf-8")) >= args.megabook_min_bytes:
                        # Prefer cleaner text (lower single-char OCR ratio)
                        toks = ft[:15000].split()
                        scr = (sum(1 for t in toks if len(t) == 1 and t.isalpha()) / max(len(toks), 1))
                        if not best_full or scr <= 0.12:
                            best_full = ft
                            if scr <= 0.12:
                                break
            if best_full:
                h_n = int(args.megabook_hmt_chars * 0.33)
                m_n = int(args.megabook_hmt_chars * 0.39)
                t_n = int(args.megabook_hmt_chars * 0.28)
                n_all = len(best_full)
                mid_start = max(h_n, int(n_all * 0.45) - m_n // 2)
                mid_end = min(n_all - t_n, mid_start + m_n)
                sections = [
                    {"section_name": "OPENING / SUMMARY / TOC", "text": best_full[:h_n]},
                    {"section_name": "MIDDLE BODY CHAPTERS", "text": best_full[mid_start:mid_end]},
                    {"section_name": "LATE CHAPTERS / CONCLUSION", "text": best_full[-t_n:]},
                ]
                effective_budget = max(args.budget_chars, args.megabook_hmt_chars + 15000)

        combined_clean_text = " ".join(s["text"] for s in sections)
        effective_k = 3 if (args.v4_prompt and args.top_k == 2) else args.top_k
        few_shots = retriever.retrieve_top_k(
            combined_clean_text,
            k=effective_k,
            exclude_id=zot_id if args.knn_exclude_self else None,
            query_bibtex_type=rec.get("bibtex_type"),
        )

        field_shots = None
        if args.field_retrieval:
            field_shots = {}
            for shot_field in ("ecosystem_service", "biodiversity_level"):
                shots = field_retriever.retrieve(combined_clean_text, shot_field, k=1)
                if shots:
                    field_shots[shot_field] = shots
        eco_term_candidates = (
            eco_term_predictor.predict_top_k(combined_clean_text, k=8) if eco_term_predictor is not None else None
        )
        # Negative few-shots (OFAT --negative-few-shots): one empty-gold neighbour per
        # over-emitting field. Retrieved from the same text as the positive anchors, so
        # the prompt always shows "this similar paper was stored empty" next to "this
        # similar paper was labelled".
        negative_shots = None
        if negative_retriever is not None:
            negative_shots = {}
            for shot_field in ("biodiversity_level", "ecosystem_service"):
                shots = negative_retriever.retrieve(combined_clean_text, shot_field, k=1)
                if shots:
                    negative_shots[shot_field] = shots
        if isinstance(client, DryRunMockClient):
            client.mock_context = rec

        # Per-paper sink for the quote-drop audit (--log-quote-drops); stays None otherwise.
        paper_drops: list[dict[str, Any]] = []
        sec_parts = _split_sections_by_chars(sections, max_chars=args.part_chars) if (args.full_text and not args.raw_fulltext) else [sections]
        part_norms: list[dict[str, Any]] = []
        for part_i, part_secs in enumerate(sec_parts, 1):
            part_text = " ".join(s["text"] for s in part_secs)
            if args.v4_prompt:
                user_prompt = build_v4_user_prompt(
                    rec, part_secs, few_shots, field_spec, eco_category_map_str,
                    max_total_chars=effective_budget,
                    full_text=(args.full_text or args.raw_fulltext),
                    level_fold=args.level_fold,
                    pair_german=args.german_pairing_names,
                    service_sharpen=args.service_sharpen,
                    field_shots=field_shots,
                    doc_type_scale=args.doc_type_scale,
                    habitat_all=args.habitat_all,
                    habitat_per_label=args.habitat_per_label,
                    habitat_appendix=args.habitat_appendix,
                    volume_calibration=args.volume_calibration,
                    taxa_verbatim_first=args.taxa_verbatim_first,
                    negative_shots=negative_shots,
                    index_enums=args.index_enums,
                    taxa_group_rules=args.taxa_group_rules,
                    level_systematics=args.level_systematics,
                    level_systematics_v2=args.level_systematics_v2,
                    eco_type_systematics=args.eco_type_systematics,
                    eco_term_candidates=eco_term_candidates,
                    level_composition_rule=args.level_composition_rule,
                    floodplain_rule=args.floodplain_rule,
                    level_systematics_v3=args.level_systematics_v3,
                    taxa_rank_convention=args.taxa_rank_convention,
                    shared_taxa_quote=args.shared_taxa_quote,
                    field_specific_selfcheck=args.field_specific_selfcheck,
                    rules_after_text=args.rules_after_text,
                    neighbor_stats=args.neighbor_stats,
                )
            else:
                user_prompt = build_rag_user_prompt(
                    rec,
                    part_secs,
                    few_shots,
                    field_spec,
                    max_total_chars=effective_budget,
                    role_budget=args.role_budget,
                    evidence_gates=args.evidence_gates,
                    full_text=(args.full_text or args.raw_fulltext),
                    focus_prompt=args.focus_prompt,
                    train_rates_note=train_rates_note,
                    self_check_reasoning=args.self_check_reasoning,
                    per_label_quotes=args.per_label_quotes,
                    eco_category_map_str=eco_category_map_str,
                    level_systematics_v2=args.level_systematics_v2,
                )
            raw_out = client.chat(system_prompt, user_prompt)
            parsed = extract_json_block(raw_out) or {}
            if feat_file is not None:
                # Label-feature audit (--log-label-features): what the model claimed, with
                # quotes and positions, BEFORE any enum decoding or quote filtering. Logging
                # errors are swallowed: the predictions must never depend on this sidecar.
                try:
                    feat = collect_label_features(zot_id, part_i, parsed, part_text, user_prompt, few_shots)
                    with feat_file.open("a", encoding="utf-8") as f_feat:
                        f_feat.write(json.dumps(feat, ensure_ascii=False) + "\n")
                except Exception as exc:  # noqa: BLE001 - logging must never break a run
                    print(f"    label-features log failed for {zot_id}: {exc}", flush=True)
            if args.index_enums:
                parsed = decode_indexed_labels(parsed, field_spec)
            if args.per_label_quotes or args.v4_prompt:
                parsed = parse_and_verify_flat_labels(
                    parsed, part_text, verify_quotes=not isinstance(client, DryRunMockClient),
                    drop_log=paper_drops if args.log_quote_drops else None,
                )
            if args.raw_fulltext:
                part_norm = strict_normalize_prediction(parsed, field_spec)
            else:
                part_norm = normalize_prediction(parsed, field_spec)
                if args.clean_taxa:
                    apply_clean_taxa(parsed, part_norm)
            if args.german_plural_norm:
                apply_german_plural_norm(part_norm, german_vocab)
            if args.evidence_gates and not args.per_label_quotes and not isinstance(client, DryRunMockClient):
                apply_evidence_gates(parsed, part_norm, part_text)
            if args.level_prompt and not isinstance(client, DryRunMockClient):
                lvl_override = run_level_prompt_call(
                    client,
                    rec,
                    part_text,
                    few_shots,
                    field_spec["biodiversity_level"]["values"],
                )
                if lvl_override is not None:
                    part_norm["biodiversity_level"] = lvl_override
            part_norms.append(part_norm)
        norm = _union_merge_predictions(part_norms)
        norm["zotitem_ptr_id"] = zot_id
        if paper_drops:
            quote_drops[zot_id] = paper_drops

        # Dense fallback for habitat if completely empty
        if not norm.get("habitat"):
            norm["habitat"] = [majority_learned["habitat"]["majority_value"]]

        # Neighbour service gate: ecosystem services are rare (~22% of train papers).
        # Drop this paper's service labels when none of the k retrieved training
        # neighbours has any — train-statistics rule, threshold-free (0 of k).
        if args.service_gate and norm.get("ecosystem_service"):
            neighbour_has_service = any(
                (fs.get("gold_json") or {}).get("ecosystem_service") for fs in few_shots
            )
            if not neighbour_has_service:
                print(
                    f"    service-gate: dropped {len(norm['ecosystem_service'])} service "
                    "entries (none of the neighbours has services)",
                    flush=True,
                )
                norm["ecosystem_service"] = []

        # Eco-type land rule (train-derived convention): 'Äcker und Ackerbrachen'
        # and term-less eco-types are dropped on land-only papers.
        if args.eco_type_land_rule and norm.get("ecosystem_type"):
            dropped = apply_eco_type_land_rule(norm)
            if dropped:
                print(f"    eco-type-land-rule: dropped {dropped} entries (land-only habitats)", flush=True)

        # Train-derived glossary: fill missing German names for correctly
        # detected species (93% of gold taxa entries are sci+german pairs).
        if args.german_glossary:
            filled = apply_german_glossary(norm, german_glossary)
            if filled:
                print(f"    german-glossary: filled {filled} German names", flush=True)

        # Train-derived unambiguous taxon -> species_group map (>=2 train papers, 100% pure).
        if args.taxon_group_map and taxon_group_maps is not None:
            fixed_grp = apply_taxon_group_map(norm, taxon_group_maps[0], taxon_group_maps[1])
            if fixed_grp:
                print(f"    taxon-group-map: fixed {fixed_grp} species_group entries", flush=True)

        # Train-908 >=80%-empty bibtex_type gate for biodiversity_level (R2d: book/incollection/misc).
        if args.sparse_level_doctype_gate and norm.get("biodiversity_level"):
            bt = str(rec.get("bibtex_type") or "").strip().lower()
            if bt in sparse_level_doctypes:
                print(f"    sparse-level-doctype-gate: dropped level entries (bibtex_type={bt})", flush=True)
                norm["biodiversity_level"] = []

        # Optional zero-API habitat detector union (runs AFTER eco-type-land-rule).
        if hab_detector_preds is not None:
            det_habs = (hab_detector_preds.get(zot_id) or {}).get("habitat") or []
            added_h = 0
            for h in det_habs:
                if h not in norm["habitat"]:
                    norm["habitat"].append(h)
                    added_h += 1
            if added_h:
                print(f"    habitat-detector-union: added {added_h} habitat labels", flush=True)

        # Document-type scaling: report/policy/brochure/book papers carry
        # ecosystem_service labels extremely rarely in the database.
        if args.doc_type_scale:
            doc_type = str(parsed.get("doc_type") or "").strip().lower()
            if doc_type in {"report", "policy", "brochure", "book"} and norm.get("ecosystem_service"):
                print(
                    f"    doc-type-scale: dropped {len(norm['ecosystem_service'])} service "
                    f"entries (doc_type={doc_type})",
                    flush=True,
                )
                norm["ecosystem_service"] = []

        predictions[zot_id] = norm
        with ckpt_file.open("a", encoding="utf-8") as f_out:
            f_out.write(json.dumps(norm, ensure_ascii=False) + "\n")

        print(
            f"[{i:>3}/{len(dev_ids)}] {zot_id} | Secs: {len(sections)} | "
            f"Hab: {len(norm.get('habitat', []))} Taxa: {len(norm.get('taxa', []))}",
            flush=True,
        )

    metrics = evaluate_predictions(gold, predictions, filter_ids=set(dev_ids))
    print_report(f"{run_title} {'[DRY-RUN]' if args.dry_run else ''}", metrics)

    # Quote-drop audit sidecar (--log-quote-drops): written even with --no-save so a
    # dry audit cannot be confused with a scored run directory.
    if args.log_quote_drops and not args.dry_run:
        drops_file = ckpt_dir / f"{run_model_id}_quote_drops.jsonl"
        with drops_file.open("w", encoding="utf-8") as f_drops:
            for z_done in dev_ids:
                if quote_drops.get(z_done):
                    f_drops.write(
                        json.dumps({"zotitem_ptr_id": z_done, "dropped": quote_drops[z_done]}, ensure_ascii=False)
                        + "\n"
                    )
        n_dropped = sum(len(v) for v in quote_drops.values())
        print(
            f"quote-drop audit: {n_dropped} labels removed by the verbatim-quote check "
            f"on {len(quote_drops)} papers -> {drops_file.name}",
            flush=True,
        )

    if not args.no_save and not args.dry_run:
        save_reproducible_run(
            model_id=run_model_id,
            model_title=run_title,
            category=CATEGORY,
            predictions=predictions,
            metrics=metrics,
            runtime_seconds=time.time() - t0,
            seed=args.sampling_seed,
            config={
                "provider": args.provider,
                "model": actual_model,
                "top_k": args.top_k,
                "temperature": args.temperature,
                "sampling_seed": args.sampling_seed,
                "split": args.split,
                "knn_exclude_self": args.knn_exclude_self,
                "knn_exclude_near_dup": args.knn_exclude_near_dup,
                "german_plural_norm": args.german_plural_norm,
                "german_pairing_names": args.german_pairing_names,
                "eco_type_land_rule": args.eco_type_land_rule,
                "service_sharpen": args.service_sharpen,
                "german_glossary": args.german_glossary,
                "field_retrieval": args.field_retrieval,
                "doc_type_scale": args.doc_type_scale,
                "index_enums": args.index_enums,
                "doctype_knn": args.doctype_knn,
                "taxa_group_rules": args.taxa_group_rules,
                "taxon_group_map": args.taxon_group_map,
                "level_systematics": args.level_systematics,
                "level_systematics_v2": args.level_systematics_v2,
                "eco_type_systematics": args.eco_type_systematics,
                "level_composition_rule": args.level_composition_rule,
                "floodplain_rule": args.floodplain_rule,
                "eco_term_menu": args.eco_term_menu,
                "sparse_level_doctype_gate": args.sparse_level_doctype_gate,
                "habitat_detector_preds": args.habitat_detector_preds,
                "habitat_all": args.habitat_all,
                "habitat_per_label": args.habitat_per_label,
                "habitat_appendix": args.habitat_appendix,
                "volume_calibration": args.volume_calibration,
                "taxa_verbatim_first": args.taxa_verbatim_first,
                "negative_few_shots": args.negative_few_shots,
                "level_systematics_v3": args.level_systematics_v3,
                "taxa_rank_convention": args.taxa_rank_convention,
                "shared_taxa_quote": args.shared_taxa_quote,
                "field_specific_selfcheck": args.field_specific_selfcheck,
                "rules_after_text": args.rules_after_text,
                "neighbor_stats": args.neighbor_stats,
                "knn_real_text": args.knn_real_text,
                "log_quote_drops": args.log_quote_drops,
                "log_label_features": args.log_label_features,
            },
        )


if __name__ == "__main__":
    main()
