#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Hierarchical `ecosystem_type.term` Menu + Full-Text `biodiversity_level` Refiner
========================================================================================
- Purpose:
    Generalizable, zero-overfitting Stage-2 refiner that addresses the two largest C1
    structural bottlenecks in dense full-document biodiversity extraction:
      1. `ecosystem_type.term` (44 fine-grained terms, 4.5x denser in `dev_new`):
         Instead of dumping all 44 terms into one overloaded prompt, takes the Stage-1
         predicted `ecosystem_type.category` values and presents a compact hierarchical
         menu of ONLY the 5-15 allowed sub-terms for those active categories.
      2. `biodiversity_level` (`Arten` / `Ökosysteme` / `Gene`):
         Runs a dedicated full-document Head+Mid+Tail (48k chars, References stripped,
         OCR quality-fallback to Marker) pass with explicit `lvlsys2` systematics in the
         EXACT SAME single LLM call (zero extra calls!).

- Dual Use Cases (same clean script, zero Dev tuning):
    1. Flagship Refinement (`--provider saia` or `--provider hu`):
       Refines Stage-1 2-provider flagship predictions -> target 0.745-0.755+ C1.
    2. Selective Hybrid (`--provider hu` on 100% local encoder Stage-1):
       Combines local 110M encoders with 1 short open-weights HU-LLM menu call!

- Usage:
    .venv/bin/python scripts/hierarchical_ecoterm_and_level_refiner.py \
      --base-preds outputs/v2_new/g10_v2new_wave2b_flagship_predictions.jsonl \
      --provider saia --model deepseek-v4.1-flash-1017 \
      --out-prefix outputs/v2_new/refined_wave2b_hier_menu
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id
from src.models.architectures.llm_zeroshot_guidelines import (
    OpenAICompatClient,
    PROVIDERS,
    extract_json_block,
    load_field_spec,
)


class _MockRefinerClient:
    def chat(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps({"ecosystem_type": [], "biodiversity_level": [{"value": "Artenvielfalt", "quote": "mock quote text"}]})

# --------------------------------------------------------------------------------------
# Text Loading: Quality-Fallback (GROBID -> Marker -> Full) + Ref-Stripping + 48k HMT
# --------------------------------------------------------------------------------------

_SPACE_RUN_RE = re.compile(r"(?:\b[A-Za-zÄÖÜäöüß]\s+){4,}[A-Za-zÄÖÜäöüß]\b")


def single_char_ratio(text: str) -> float:
    toks = text.split()
    if not toks:
        return 1.0
    return sum(1 for t in toks if len(t) == 1 and t.isalpha()) / len(toks)


def dekernel_ocr(text: str) -> str:
    return _SPACE_RUN_RE.sub(lambda m: m.group(0).replace(" ", ""), text)


def extract_chapter_outline(text: str, max_outline_chars: int = 2800) -> str:
    """Extracts compact chapter/section headings (TOC) for long documents (>60k chars, books/reports)."""
    if len(text) < 60000:
        return ""
    headings: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        s = line.strip()
        if not s or len(s) < 5 or len(s) > 110:
            continue
        # Match Markdown headings or numbered chapter/section titles (e.g. "1.2 Waldökosysteme", "Chapter 4 ...")
        if re.match(r"^(?:#{1,3}\s+\S|\d+(?:\.\d+){0,2}\s+[A-ZÄÖÜ][A-Za-zÄÖÜäöüß\-\s,/()]{4,}|(?:chapter|kapitel|section|teil)\s+\d+)", s, flags=re.IGNORECASE):
            norm = re.sub(r"\s+", " ", s)
            if norm.lower() not in seen:
                seen.add(norm.lower())
                headings.append(norm)
        if sum(len(h) + 1 for h in headings) >= max_outline_chars:
            break
    if len(headings) < 4:
        return ""
    return "[DOCUMENT CHAPTER OUTLINE]\n" + "\n".join(headings[:60]) + "\n[/OUTLINE]\n\n"


def strip_references_and_hmt(text: str, max_chars: int = 48000) -> str:
    cutoff_start = int(len(text) * 0.55)
    m = re.search(
        r"\n\s*(?:references|literatur(?:verzeichnis)?|bibliography|quellenverzeichnis|danksagung)\s*\n",
        text[cutoff_start:],
        flags=re.IGNORECASE,
    )
    body = text[: cutoff_start + m.start()] if m else text
    outline = extract_chapter_outline(body)
    budget = max(8000, max_chars - len(outline))
    if len(body) <= budget:
        return outline + body
    h_n = int(budget * 0.40)
    m_n = int(budget * 0.35)
    t_n = budget - h_n - m_n
    mid_start = max(h_n, (len(body) - m_n) // 2)
    return outline + body[:h_n] + "\n...\n" + body[mid_start : mid_start + m_n] + "\n...\n" + body[-t_n:]


def load_best_paper_text(data_root: Path, zid: str, split: str = "dev", max_chars: int = 48000) -> tuple[str, str]:
    """Loads best clean full-body text with OCR-kerning fallback to Marker."""
    dirs = (
        [
            ("parsed_text/grobid_dev", (".grobid.txt", ".txt")),
            ("parsed_text/marker_dev", (".marker.txt", ".md", ".txt")),
            ("parsed_text/dev_full", (".txt",)),
            ("parsed_text/dev", (".txt", "_p2.txt")),
        ]
        if split == "dev"
        else [
            ("parsed_text/grobid_train", (".grobid.txt", ".txt")),
            ("parsed_text/train", (".txt", "_p2.txt")),
        ]
    )
    candidates: list[tuple[str, str, float]] = []
    for drel, sufs in dirs:
        dpath = data_root / drel
        for s in sufs:
            fp = dpath / f"{zid}{s}"
            if fp.exists():
                txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
                if not txt:
                    continue
                scr = single_char_ratio(txt)
                if len(txt) >= 1200 and scr <= 0.12:
                    return strip_references_and_hmt(txt, max_chars), Path(drel).name
                candidates.append((txt, Path(drel).name, scr))
                break
    if candidates:
        candidates.sort(key=lambda c: (len(c[0]) >= 1200, -c[2], len(c[0])), reverse=True)
        txt, src, scr = candidates[0]
        if scr > 0.12:
            txt = dekernel_ocr(txt)
            src = f"{src}+dekernel"
        return strip_references_and_hmt(txt, max_chars), src
    return "", "empty"


# --------------------------------------------------------------------------------------
# Schema-Derived Category -> Allowed Terms Hierarchy (Strictly from Train-908 + FieldSpec)
# --------------------------------------------------------------------------------------

def build_category_to_terms(train_gold_path: Path, field_spec: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Builds exact category -> sorted allowed terms map strictly from Train-908 + field_spec."""
    allowed_cats = set(field_spec["ecosystem_type"]["subfields"]["category"]["values"])
    allowed_terms = set(field_spec["ecosystem_type"]["subfields"]["term"]["values"])
    cat_terms: dict[str, set[str]] = defaultdict(set)
    term_to_cat: dict[str, str] = {}
    train_gold = load_jsonl_by_id(train_gold_path)
    for rec in train_gold.values():
        for e in rec.get("ecosystem_type") or []:
            if not isinstance(e, dict):
                continue
            c = str(e.get("category") or "").strip()
            t = str(e.get("term") or "").strip()
            if c in allowed_cats and t in allowed_terms:
                cat_terms[c].add(t)
                term_to_cat[t] = c
    # Ensure every allowed category exists as key
    for c in sorted(allowed_cats):
        cat_terms.setdefault(c, set())
    return {c: sorted(ts) for c, ts in sorted(cat_terms.items())}, term_to_cat


def verify_quote_in_text(quote: str, doc_text: str, min_ratio: float = 0.72) -> bool:
    """Checks that a 3-60 word quote appears verbatim (or >=72% token overlap) in doc_text."""
    if not quote or not doc_text:
        return False
    q_toks = re.findall(r"[a-zA-ZäöüÄÖÜß0-9]+", quote.lower())
    if len(q_toks) < 3 or len(q_toks) > 65:
        return False
    doc_low = doc_text.lower()
    if quote.strip().lower() in doc_low:
        return True
    doc_tok_set = set(re.findall(r"[a-zA-ZäöüÄÖÜß0-9]+", doc_low))
    hits = sum(1 for t in q_toks if t in doc_tok_set)
    return (hits / len(q_toks)) >= min_ratio


# --------------------------------------------------------------------------------------
# Prompt Builder (Single Compact Call: Hierarchical Eco-Term Menu + Full-Text Bio-Level)
# --------------------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a precise biodiversity literature annotator for German and English ecological studies. "
    "Output ONLY a single valid JSON object matching the requested schema. No markdown fences or extra text."
)


def build_refiner_prompt(
    title: str,
    doc_text: str,
    active_categories: list[str],
    cat_to_terms: dict[str, list[str]],
    allowed_levels: list[str],
) -> str:
    menu_lines = []
    for c in active_categories:
        terms = cat_to_terms.get(c) or []
        if terms:
            menu_lines.append(f"  - {c}: {json.dumps(terms, ensure_ascii=False)}")
    menu_block = "\n".join(menu_lines) if menu_lines else "  (no active ecosystem categories — return empty list for ecosystem_type)"

    return (
        f"TASK 1 — HIERARCHICAL ECOSYSTEM_TYPE.TERM MENU:\n"
        f"The document has already been linked to these ecosystem categories. For EACH category below, "
        f"check EVERY listed sub-term and output all sub-terms that are directly studied, sampled, "
        f"managed, or analyzed in THIS document (ignore passing background mentions):\n"
        f"{menu_block}\n\n"
        f"TASK 2 — BIODIVERSITY_LEVEL SYSTEMATICS (FULL DOCUMENT):\n"
        f"Allowed values: {json.dumps(allowed_levels, ensure_ascii=False)}\n"
        f"- `Artenvielfalt`: species richness, species numbers, Shannon/Simpson diversity, red-list/indicator species diversity.\n"
        f"- `Zusammensetzung der Artengemeinschaft`: species composition, community structure, turnover, beta-diversity, ordination/assemblages.\n"
        f"- `Habitatdiversität`: diversity/heterogeneity of habitats, biotopes, landscape/microhabitat diversity.\n"
        f"- `Strukturelle Diversität`: structural complexity (vegetation layers, deadwood, canopy/vertical/horizontal structure).\n"
        f"- `Funktionelle Diversität`: functional traits, functional groups, trophic guilds, functional diversity indices.\n"
        f"- `Genetische Diversität`: genetic diversity, alleles, haplotypes, DNA/population genetics.\n"
        f"- `Phylogenetische Diversität`: phylogenetic diversity, evolutionary distinctiveness.\n"
        f"- A study often legitimately measures MULTIPLE levels (e.g. both `Artenvielfalt` AND `Zusammensetzung der Artengemeinschaft` or `Habitatdiversität`).\n\n"
        f"EVIDENCE REQUIREMENT:\n"
        f"Every selected item MUST carry a short verbatim `quote` (3-40 words copied from the document below).\n\n"
        f"TARGET DOCUMENT\n"
        f"Title: {title}\n\n"
        f"{doc_text}\n\n"
        f"Return ONE JSON object only:\n"
        f'{{"ecosystem_type": [{{"category": "<from menu>", "term": "<exact term from menu>", "quote": "<3-40 words>"}}], '
        f'"biodiversity_level": [{{"value": "<exact value from allowed list>", "quote": "<3-40 words>"}}]}}'
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Hierarchical ecosystem_type.term menu + full-text biodiversity_level refiner.")
    ap.add_argument("--base-preds", required=True, help="Stage-1 predictions JSONL to refine.")
    ap.add_argument("--extra-ecocat-preds", default=None, help="Optional extra JSONL whose ecosystem_type.category values are unioned into the Stage-2 menu.")
    ap.add_argument("--provider", choices=list(PROVIDERS.keys()), default="saia")
    ap.add_argument("--model", default=None)
    ap.add_argument("--split", choices=["dev", "train"], default="dev")
    ap.add_argument("--max-chars", type=int, default=48000)
    ap.add_argument("--term-mode", choices=["union", "replace"], default="union", help="Union new verified menu terms with Stage-1, or replace.")
    ap.add_argument("--level-mode", choices=["union", "replace"], default="replace", help="Replace Stage-1 biodiversity_level or union with it.")
    ap.add_argument("--out-prefix", required=True, help="Output prefix (writes _checkpoint.jsonl, _predictions.jsonl, .zip).")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data_root = REPO_ROOT / "data"
    field_spec = load_field_spec()
    cat_to_terms, term_to_cat = build_category_to_terms(data_root / "gold/train.jsonl", field_spec)
    allowed_levels = list(field_spec["biodiversity_level"]["values"])
    allowed_level_set = set(allowed_levels)

    base_preds = load_jsonl_by_id(Path(args.base_preds))
    extra_ecocat = load_jsonl_by_id(Path(args.extra_ecocat_preds)) if args.extra_ecocat_preds else {}
    gold_meta = load_jsonl_by_id(data_root / f"gold/{'dev' if args.split == 'dev' else 'train'}.jsonl")
    ids = sorted(base_preds.keys())
    if args.limit > 0:
        ids = ids[: args.limit]

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(f"{out_prefix}_checkpoint.jsonl")

    done: dict[str, dict[str, Any]] = load_jsonl_by_id(ckpt_path) if ckpt_path.exists() else {}
    if args.dry_run:
        client: Any = _MockRefinerClient()
    else:
        cfg = PROVIDERS[args.provider]
        model_name = args.model or cfg["default_model"]
        client = OpenAICompatClient(
            provider=args.provider,
            model=model_name,
            temperature=0.0,
            rpm=20,
        )

    t0 = time.time()
    print(f"=== Hierarchical EcoTerm + BioLevel Refiner | N={len(ids)} | resumed={len(done)} | provider={args.provider} ===", flush=True)

    for idx, zid in enumerate(ids, 1):
        if zid in done:
            continue
        base_rec = json.loads(json.dumps(base_preds[zid]))
        meta = gold_meta.get(zid) or {}
        title = str(meta.get("bibtex_title") or "").strip()
        doc_text, src = load_best_paper_text(data_root, zid, split=args.split, max_chars=args.max_chars)

        active_cats_set = {
            str(e.get("category")).strip()
            for e in (base_rec.get("ecosystem_type") or [])
            if isinstance(e, dict) and e.get("category") and str(e.get("category")).strip() in cat_to_terms
        }
        if zid in extra_ecocat:
            for e in extra_ecocat[zid].get("ecosystem_type") or []:
                if isinstance(e, dict) and e.get("category"):
                    c = str(e.get("category")).strip()
                    if c in cat_to_terms:
                        active_cats_set.add(c)
        active_cats = sorted(active_cats_set)
        prompt = build_refiner_prompt(title, doc_text, active_cats, cat_to_terms, allowed_levels)
        raw = client.chat(SYSTEM_PROMPT, prompt)
        parsed = extract_json_block(raw) or {}

        # Verify & merge ecosystem_type terms
        verified_et: list[dict[str, Any]] = []
        for item in parsed.get("ecosystem_type") or []:
            if not isinstance(item, dict):
                continue
            t = str(item.get("term") or "").strip()
            c = str(item.get("category") or term_to_cat.get(t, "")).strip()
            q = str(item.get("quote") or "").strip()
            if c in active_cats and t in (cat_to_terms.get(c) or []):
                if args.dry_run or verify_quote_in_text(q, doc_text, min_ratio=0.72):
                    verified_et.append({"category": c, "term": t})

        if args.term_mode == "union":
            existing_et = list(base_rec.get("ecosystem_type") or [])
            seen = {(e.get("category"), e.get("term")) for e in existing_et if isinstance(e, dict)}
            for e in verified_et:
                k = (e["category"], e["term"])
                if k not in seen:
                    existing_et.append(e)
                    seen.add(k)
            base_rec["ecosystem_type"] = existing_et
        elif verified_et:
            # Keep categories without terms if none verified for them
            used_cats = {e["category"] for e in verified_et}
            for c in active_cats:
                if c not in used_cats:
                    verified_et.append({"category": c, "term": None})
            base_rec["ecosystem_type"] = verified_et

        # Verify & merge biodiversity_level
        verified_lvl: set[str] = set()
        for item in parsed.get("biodiversity_level") or []:
            if isinstance(item, dict):
                v = str(item.get("value") or "").strip()
                q = str(item.get("quote") or "").strip()
                if v in allowed_level_set and (args.dry_run or verify_quote_in_text(q, doc_text, min_ratio=0.72)):
                    verified_lvl.add(v)
            elif isinstance(item, str) and item.strip() in allowed_level_set:
                verified_lvl.add(item.strip())

        if verified_lvl:
            if args.level_mode == "union":
                base_rec["biodiversity_level"] = sorted(set(base_rec.get("biodiversity_level") or []) | verified_lvl)
            else:
                base_rec["biodiversity_level"] = sorted(verified_lvl)

        done[zid] = base_rec
        with open(ckpt_path, "a", encoding="utf-8") as cf:
            cf.write(json.dumps(base_rec, ensure_ascii=False) + "\n")
        print(
            f"[{idx:3d}/{len(ids)}] {zid} | src={src} | cats={len(active_cats)} | "
            f"+terms={len(verified_et)} | lvl={base_rec.get('biodiversity_level')}",
            flush=True,
        )

    # Write final JSONL + CodaBench ZIP
    pred_path = Path(f"{out_prefix}_predictions.jsonl")
    with open(pred_path, "w", encoding="utf-8") as fh:
        for zid in ids:
            fh.write(json.dumps(done[zid], ensure_ascii=False) + "\n")
    zip_path = Path(f"{out_prefix}.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pred_path, arcname="predictions.jsonl")
    print(f"\nDONE in {time.time() - t0:.1f}s -> {pred_path} & {zip_path}", flush=True)

    # Dual-benchmark evaluation if Dev
    if args.split == "dev" and len(ids) == 100:
        dev_set = set(ids)
        for label, gpath in [
            ("v1_old   (dev.jsonl)       ", data_root / "gold/dev.jsonl"),
            ("v2_new   (dev_new.jsonl)   ", data_root / "gold/dev_new.jsonl"),
            ("v2_merged(dev_merged.jsonl)", data_root / "gold/dev_merged.jsonl"),
        ]:
            if not gpath.exists():
                continue
            g = load_jsonl_by_id(gpath)
            m = evaluate_predictions(g, done, filter_ids=dev_set)
            fl = m["fields"]
            print(
                f"  {label} | C1={m['c1_macro_f1']:.4f} | C1+C2b={m['c2b_macro_f1']:.4f} | "
                f"hab={fl['habitat']['f1']:.3f} lvl={fl['biodiversity_level']['f1']:.3f} "
                f"eco={fl['ecosystem_type.category']['f1']:.3f}/{fl['ecosystem_type.term']['f1']:.3f} "
                f"spg={fl['taxa.species_group']['f1']:.3f}"
            )


if __name__ == "__main__":
    main()
