#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Modular Multi-Call Per-Variable Specialists for Weak LLMs
========================================================================================
- Concept & Goal:
    Monolithic 9-field prompting overloads small LLMs (Llama-3.1-8B drops to 0.3671 C1
    and 0.2803 when adding rules), while binary YES/NO verification induces severe
    over-rejection (0.5746 C1). Because 8B/27B models are 10-50x cheaper per token
    than frontier models, we decompose the task into SHORT, SINGLE-VARIABLE micro-calls
    paired with our fine-tuned 278M/118M small encoders:
      1. `habitat` & `ecosystem_type.category`: 0 LLM calls (already solved by `e5-base`
         at 0.786 and 0.752 F1!).
      2. `taxa` (1 short call + Train-908 Full-Text Lexicon + Glossary + A2b):
         Shows Title/Abstract/Methods + deterministic candidate taxa found in the PDF
         so the weak LLM selects true study organisms/groups instead of hallucinating.
      3. `level` (2-step Variable -> Level chain):
         Call 1 extracts empirically measured biodiversity variables from Methods/Results;
         Call 2 maps `(bibtex_type, measured_variables, Abstract)` to the 7 German
         `biodiversity_level` classes using 3 level-only kNN examples.
      4. `eco_term` (~0.5 calls/paper, Hierarchical Drill-Down):
         Gated by `e5-base` predicted category; 0 calls when empty, else 1 tiny call
         choosing ONLY among the 6-12 terms inside the predicted category (+ ectl).
      5. `service` (~0.25 calls/paper, S1-Gated Specialist):
         Runs ONLY on papers where S1 TF-IDF or kNN neighbors suggest a service;
         applies `service-sharpen` + official CICES category/term shortlist.

- Strict OFAT Evaluation & Combos:
    Evaluates each specialist independently against the Zero-LLM `e5-base` Suite
    (C1 0.6204), plus the combined multi-call weak-LLM + small-encoder stack.
    Checkpoint-resumable per field & paper.

- Usage (on lenlenovo):
    .venv/bin/python -u scripts/weak_llm_multicall_specialists.py \
        --provider saia --model meta-llama-3.1-8b-instruct --rpm 25 \
        --fields taxa,level,eco_term,service
========================================================================================
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id, save_reproducible_run
from src.models.architectures.llm_rag_sections import (
    apply_eco_type_land_rule,
    extract_auto_routed_sections,
)
from src.models.architectures.llm_sections_pipeline import RobustOpenAICompatClient
from src.models.architectures.llm_zeroshot_guidelines import extract_json_block, load_field_spec
from scripts.offline_error_fixes_experiment import (
    apply_taxon_group_map,
    build_unambiguous_taxon_group_maps,
)

SEED = 42
ZERO_LLM_BASE_PRED = (
    REPO_ROOT
    / "outputs/architectures/c1_zero_llm_e5_base_suite_ectl_r2d"
    / "c1_zero_llm_e5_base_suite_ectl_r2d_predictions.jsonl"
)
LEXICON_CANDS_PATH = REPO_ROOT / "outputs/specialists/taxa_lexicon_candidates_dev100.json"
S1_SERVICE_PRED = REPO_ROOT / "outputs/service_detectors/best_predictions.jsonl"


def _load_texts_and_knn(
    train_gold: dict[str, dict[str, Any]],
    dev_gold: dict[str, dict[str, Any]],
    dev_ids: list[str],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Loads cached AutoParser sections for Dev-100 and computes top-3 TF-IDF Train-908 neighbors."""
    train_ids = sorted(train_gold.keys())
    grobid_tr = REPO_ROOT / "data/parsed_text/grobid_train"
    tr_docs: list[str] = []
    for z in train_ids:
        title = str(train_gold[z].get("bibtex_title") or "").strip()
        snippet = ""
        for cand in (grobid_tr / f"{z}.txt", grobid_tr / f"{z}.tei.xml"):
            if cand.exists():
                raw = cand.read_text(encoding="utf-8", errors="ignore")
                if cand.suffix == ".xml":
                    raw = re.sub(r"<[^>]+>", " ", raw)
                snippet = re.sub(r"\s+", " ", raw).strip()[:2000]
                break
        tr_docs.append(f"{title} {snippet}".strip() or z)

    pdf_dir = REPO_ROOT / "data/raw_pdfs/dev"
    de_texts: dict[str, str] = {}
    de_docs: list[str] = []
    for z in dev_ids:
        rec = dev_gold[z]
        title = str(rec.get("bibtex_title") or "").strip()
        try:
            sections = extract_auto_routed_sections(z, rec, pdf_dir, "http://127.0.0.1:8070")
            budget_per_sec = max(1800, 9000 // max(1, len(sections)))
            sec = "\n\n".join(f"### {s['section_name']}\n{s['text'][:budget_per_sec]}" for s in sections)
        except Exception:
            sec = ""
        de_texts[z] = f"Title: {title}\n\n{sec[:7000]}".strip() if sec else f"Title: {title}"
        de_docs.append(f"{title} {sec[:2000]}".strip() or z)

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=40000, sublinear_tf=True)
    X_tr = vec.fit_transform(tr_docs)
    X_de = vec.transform(de_docs)
    sim = cosine_similarity(X_de, X_tr)
    knn_map: dict[str, list[str]] = {}
    for i, z in enumerate(dev_ids):
        top3 = np.argsort(sim[i])[-3:][::-1]
        knn_map[z] = [train_ids[j] for j in top3]
    return de_texts, knn_map


def _build_train_glossaries(train_gold: dict[str, dict[str, Any]]) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    """Builds Train-908 sci->ger glossary, eco term->cat map, and cat->terms list."""
    sci_ger: dict[str, Counter[str]] = defaultdict(Counter)
    cat_terms: dict[str, set[str]] = defaultdict(set)
    term_to_cat: dict[str, str] = {}
    for rec in train_gold.values():
        for t in rec.get("taxa") or []:
            s = str(t.get("scientific_name") or "").strip()
            g = str(t.get("german_name") or "").strip()
            if s and s != "-" and g:
                sci_ger[s.lower()][g] += 1
        for e in rec.get("ecosystem_type") or []:
            c = str(e.get("category") or "").strip()
            tm = str(e.get("term") or "").strip()
            if c and tm:
                cat_terms[c].add(tm)
                term_to_cat[tm] = c
    sci_to_ger = {k: c.most_common(1)[0][0] for k, c in sci_ger.items()}
    return sci_to_ger, term_to_cat, {c: sorted(v) for c, v in cat_terms.items()}


def _call_json(client: RobustOpenAICompatClient, system: str, user: str, max_tokens: int = 700) -> dict[str, Any] | None:
    try:
        raw = client.chat(system, user)
        parsed = extract_json_block(raw or "")
        return parsed if isinstance(parsed, dict) else None
    except Exception as exc:
        print(f"    [WARN] LLM call failed: {exc}", flush=True)
        return None


def run_taxa_specialist(
    client: RobustOpenAICompatClient,
    dev_ids: list[str],
    dev_gold: dict[str, dict[str, Any]],
    de_texts: dict[str, str],
    lex_cands: dict[str, list[dict[str, Any]]],
    sci_to_ger: dict[str, str],
    sci_map: dict[str, str],
    ger_map: dict[str, str],
    valid_groups: list[str],
    ckpt_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """1-call Lexicon-Grounded Taxa Specialist + deterministic Glossary & A2b completion."""
    done: dict[str, list[dict[str, Any]]] = {}
    if ckpt_path.exists():
        done = json.loads(ckpt_path.read_text(encoding="utf-8"))

    valid_grp_set = set(valid_groups)
    sys_prompt = (
        "You are a German biodiversity database curator extracting ONLY the `taxa` field.\n"
        "Rules:\n"
        "1. Extract ONLY organisms/groups that are the MAIN STUDY SUBJECTS of this paper "
        "(ignore passing background mentions, food items, or citations).\n"
        "2. If the paper studies a whole taxonomic group or many species together (>5 species), "
        "use scientific_name=\"-\", the plural German group name (e.g. \"Vögel\", \"Laufkäfer\", \"Gefäßpflanzen\"), "
        "and the matching official species_group.\n"
        "3. If the paper studies 1-5 specific species, give each species' scientific_name, German name, and official species_group.\n"
        "4. If the paper is a pure policy/method/abiotic study with no studied organisms, return {\"taxa\": []}.\n"
        "5. Return ONE valid JSON object: {\"taxa\": [{\"scientific_name\": ..., \"german_name\": ..., \"species_group\": ...}]}."
    )

    calls = 0
    for idx, z in enumerate(dev_ids, 1):
        if z in done:
            continue
        cands = lex_cands.get(z, [])[:15]
        cand_lines = []
        for c in cands:
            cand_lines.append(
                f"- {c['matched']} (head_hits={c['count_head']}, total_hits={c['count_total']}, "
                f"sci={c.get('scientific_name')}, ger={c.get('german_name')}, group={c.get('species_group')})"
            )
        cand_block = "\n".join(cand_lines) if cand_lines else "(no lexicon hits found)"

        user_prompt = (
            f"Allowed `species_group` values (use ONLY these exact German strings):\n"
            f"{json.dumps(valid_groups, ensure_ascii=False)}\n\n"
            f"Candidate organisms detected in the full PDF (use as high-precision hints, verify against text):\n"
            f"{cand_block}\n\n"
            f"Document excerpt (bibtex_type={dev_gold[z].get('bibtex_type')}):\n"
            f"{de_texts[z][:5200]}\n\n"
            f"Return JSON `{{\"taxa\": [...]}}` now."
        )
        parsed = _call_json(client, sys_prompt, user_prompt, max_tokens=700)
        calls += 1

        clean_taxa: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()
        raw_taxa = (parsed or {}).get("taxa") or []
        if isinstance(raw_taxa, list):
            for item in raw_taxa:
                if not isinstance(item, dict):
                    continue
                sci = str(item.get("scientific_name") or "").strip() or None
                ger = str(item.get("german_name") or "").strip() or None
                grp = str(item.get("species_group") or "").strip()
                if sci and sci != "-" and not ger:
                    ger = sci_to_ger.get(sci.lower())
                # Apply A2b unambiguous Train-908 taxon -> species_group map
                if sci and sci.lower() in sci_map:
                    grp = sci_map[sci.lower()]
                elif ger and ger.lower() in ger_map:
                    grp = ger_map[ger.lower()]
                if grp not in valid_grp_set:
                    # Try case-insensitive match
                    matched_g = next((g for g in valid_groups if g.lower() == grp.lower()), "")
                    grp = matched_g
                if not grp:
                    continue
                key = (sci or "", ger or "", grp)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                clean_taxa.append(
                    {
                        "scientific_name": sci,
                        "german_name": ger,
                        "species_group": grp,
                        "collective_term": sci == "-",
                    }
                )
        done[z] = clean_taxa
        if idx % 10 == 0 or idx == len(dev_ids):
            ckpt_path.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [taxa] {idx}/{len(dev_ids)} (calls={calls})", flush=True)
    return done, calls


def run_level_specialist(
    client: RobustOpenAICompatClient,
    dev_ids: list[str],
    dev_gold: dict[str, dict[str, Any]],
    train_gold: dict[str, dict[str, Any]],
    de_texts: dict[str, str],
    knn_map: dict[str, list[str]],
    valid_levels: list[str],
    ckpt_path: Path,
) -> tuple[dict[str, list[str]], int]:
    """2-Step Chain: Call 1 extracts measured variables; Call 2 maps to biodiversity_level with level-only kNN."""
    done: dict[str, list[str]] = {}
    if ckpt_path.exists():
        done = json.loads(ckpt_path.read_text(encoding="utf-8"))

    valid_set = set(valid_levels)
    sys_step1 = (
        "Extract ONLY the biodiversity variables/metrics empirically measured or quantitatively analyzed in this study "
        "(e.g., Artenzahl/species richness, Abundanz/density, Biomasse, Artenzusammensetzung/ordination, "
        "genetische Diversität/DNA, funktionelle Merkmale, Habitatstruktur/Biotopzustand). "
        "If the document is a policy/brochure/review with no empirical biodiversity measurements, return empty list. "
        "Return JSON: {\"measured_variables\": [\"...\"], \"is_empirical_study\": true/false}."
    )
    sys_step2 = (
        "You are a German biodiversity database curator classifying ONLY `biodiversity_level`.\n"
        "Guidelines:\n"
        "- Artenzahl / species richness / Shannon -> \"Artenvielfalt\".\n"
        "- Abundanz / Biomasse / community structure / ordination -> \"Zusammensetzung der Artengemeinschaft\" "
        "(can co-occur with Artenvielfalt if richness is also measured).\n"
        "- Biotop-/Habitatstruktur, Zustand/Rückgang über mehrere Lebensräume -> \"Habitatdiversität\".\n"
        "- DNA / Allele / Genfluss -> \"Genetische Vielfalt\".\n"
        "- Policy/review/book/single-species physiology with NO biodiversity measurement -> empty list [].\n"
        "Return JSON: {\"biodiversity_level\": [...]} using ONLY exact allowed German strings."
    )

    calls = 0
    for idx, z in enumerate(dev_ids, 1):
        if z in done:
            continue
        bt = str(dev_gold[z].get("bibtex_type") or "unknown")
        # Step 1: Variable extraction
        u1 = f"Document (bibtex_type={bt}):\n{de_texts[z][:4800]}\n\nReturn JSON now."
        p1 = _call_json(client, sys_step1, u1, max_tokens=250)
        calls += 1
        meas = (p1 or {}).get("measured_variables") or []
        is_emp = (p1 or {}).get("is_empirical_study", True)

        # Build 3 compact level-only kNN examples
        ex_lines = []
        for nz in knn_map[z][:3]:
            nr = train_gold[nz]
            n_bt = nr.get("bibtex_type") or "unknown"
            n_vars = nr.get("biodiversity_variable") or []
            n_lvls = nr.get("biodiversity_level") or []
            ex_lines.append(
                f"- Neighbor (bibtex_type={n_bt}): title=\"{str(nr.get('bibtex_title') or '')[:90]}\" | "
                f"variables={n_vars[:5]} -> biodiversity_level={json.dumps(n_lvls, ensure_ascii=False)}"
            )

        # Step 2: 7-class level classification
        u2 = (
            f"Allowed `biodiversity_level` values:\n{json.dumps(valid_levels, ensure_ascii=False)}\n\n"
            f"3 similar training papers (study their convention, especially when empty []):\n"
            + "\n".join(ex_lines)
            + f"\n\nTarget paper (bibtex_type={bt}, is_empirical_study={is_emp}):\n"
            f"Extracted measured variables: {json.dumps(meas, ensure_ascii=False)}\n"
            f"Title & Abstract:\n{de_texts[z][:2000]}\n\n"
            f"Return JSON `{{\"biodiversity_level\": [...]}}` now."
        )
        p2 = _call_json(client, sys_step2, u2, max_tokens=200)
        calls += 1
        lvls = [str(v).strip() for v in ((p2 or {}).get("biodiversity_level") or []) if str(v).strip() in valid_set]
        done[z] = sorted(set(lvls))
        if idx % 10 == 0 or idx == len(dev_ids):
            ckpt_path.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [level] {idx}/{len(dev_ids)} (calls={calls})", flush=True)
    return done, calls


def run_eco_term_specialist(
    client: RobustOpenAICompatClient,
    dev_ids: list[str],
    base_suite: dict[str, dict[str, Any]],
    de_texts: dict[str, str],
    cat_to_terms: dict[str, list[str]],
    term_to_cat: dict[str, str],
    ckpt_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Hierarchical Drill-Down: gated by e5-base category; chooses ONLY from terms in that category."""
    done: dict[str, list[dict[str, Any]]] = {}
    if ckpt_path.exists():
        done = json.loads(ckpt_path.read_text(encoding="utf-8"))

    sys_prompt = (
        "You are a German ecosystem-type curator. The coarse ecosystem category is ALREADY decided.\n"
        "Select the exact German `term`(s) from the SHORT allowed list below that describe the concrete "
        "study biotope(s) examined in this paper. Ignore broad background mentions. "
        "If no concrete term matches, return empty list [].\n"
        "Return JSON: {\"terms\": [\"...\"]}."
    )

    calls = 0
    for idx, z in enumerate(dev_ids, 1):
        if z in done:
            continue
        base_eco = base_suite[z].get("ecosystem_type") or []
        pred_cats = sorted({e["category"] for e in base_eco if e.get("category")})
        if not pred_cats:
            done[z] = []
            continue

        allowed_terms = sorted({t for c in pred_cats for t in cat_to_terms.get(c, [])})
        if not allowed_terms:
            done[z] = base_eco
            continue

        e5_hint_terms = [e["term"] for e in base_eco if e.get("term")]
        user_prompt = (
            f"Predicted ecosystem category(ies): {json.dumps(pred_cats, ensure_ascii=False)}\n"
            f"Allowed `term` values ONLY for these category(ies) ({len(allowed_terms)} options):\n"
            f"{json.dumps(allowed_terms, ensure_ascii=False)}\n"
            f"Classifier initial term hint: {json.dumps(e5_hint_terms, ensure_ascii=False)}\n\n"
            f"Document excerpt:\n{de_texts[z][:4200]}\n\n"
            f"Return JSON `{{\"terms\": [...]}}` now."
        )
        parsed = _call_json(client, sys_prompt, user_prompt, max_tokens=200)
        calls += 1

        allowed_set = set(allowed_terms)
        chosen = [str(t).strip() for t in ((parsed or {}).get("terms") or []) if str(t).strip() in allowed_set]
        entries: list[dict[str, Any]] = []
        used_cats: set[str] = set()
        for t in sorted(set(chosen)):
            c = term_to_cat.get(t)
            if c in pred_cats:
                entries.append({"category": c, "term": t})
                used_cats.add(c)
        for c in pred_cats:
            if c not in used_cats:
                entries.append({"category": c, "term": None})

        # Apply ectl consistency rule (mutates dict in-place)
        tmp = {"habitat": base_suite[z].get("habitat") or [], "ecosystem_type": entries}
        apply_eco_type_land_rule(tmp)
        done[z] = tmp["ecosystem_type"]

        if idx % 10 == 0 or idx == len(dev_ids):
            ckpt_path.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [eco_term] {idx}/{len(dev_ids)} (calls={calls})", flush=True)
    ckpt_path.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
    return done, calls


def run_service_specialist(
    client: RobustOpenAICompatClient,
    dev_ids: list[str],
    train_gold: dict[str, dict[str, Any]],
    de_texts: dict[str, str],
    knn_map: dict[str, list[str]],
    valid_scats: list[str],
    valid_sterms: list[str],
    ckpt_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """S1 + kNN gated Ecosystem Service specialist (0 calls on ~70% clear-negative papers)."""
    done: dict[str, list[dict[str, Any]]] = {}
    if ckpt_path.exists():
        done = json.loads(ckpt_path.read_text(encoding="utf-8"))

    s1_preds = load_jsonl_by_id(S1_SERVICE_PRED) if S1_SERVICE_PRED.exists() else {}
    scat_set, sterm_set = set(valid_scats), set(valid_sterms)

    # Map frequent Train-908 service terms per category
    cat_terms: dict[str, Counter[str]] = defaultdict(Counter)
    for r in train_gold.values():
        for s in r.get("ecosystem_service") or []:
            if s.get("category") and s.get("term"):
                cat_terms[s["category"]][s["term"]] += 1

    sys_prompt = (
        "You are a strict German ecosystem-service curator (CICES classification).\n"
        "CRITICAL RULE: ~80% of biodiversity papers have NO ecosystem service! Label a service ONLY if the "
        "study ITSELF explicitly measures, quantifies, or evaluates a direct benefit to humans "
        "(e.g. pollination of crops, timber yield, flood regulation, recreation, carbon sequestration). "
        "Ignore brief mentions in the introduction/motivation.\n"
        "Return JSON: {\"ecosystem_service\": [{\"category\": \"...\", \"term\": \"...\"}]} or {\"ecosystem_service\": []}."
    )

    calls = 0
    for idx, z in enumerate(dev_ids, 1):
        if z in done:
            continue
        s1_srv = (s1_preds.get(z) or {}).get("ecosystem_service") or []
        knn_srv_cnt = sum(1 for nz in knn_map[z][:3] if (train_gold[nz].get("ecosystem_service") or []))
        if not s1_srv and knn_srv_cnt == 0:
            done[z] = []
            continue

        # Build compact shortlist of top terms
        top_terms = sorted({t for c in valid_scats for t, _ in cat_terms[c].most_common(8)})
        user_prompt = (
            f"Allowed `category` values:\n{json.dumps(valid_scats, ensure_ascii=False)}\n\n"
            f"Candidate `term` values:\n{json.dumps(top_terms, ensure_ascii=False)}\n\n"
            f"S1 detector hint: {json.dumps(s1_srv, ensure_ascii=False)} | kNN neighbors with services: {knn_srv_cnt}/3\n\n"
            f"Document excerpt:\n{de_texts[z][:4200]}\n\n"
            f"Return JSON `{{\"ecosystem_service\": [...]}}` now."
        )
        parsed = _call_json(client, sys_prompt, user_prompt, max_tokens=300)
        calls += 1

        clean: list[dict[str, Any]] = []
        for s in (parsed or {}).get("ecosystem_service") or []:
            if not isinstance(s, dict):
                continue
            c = str(s.get("category") or "").strip()
            t = str(s.get("term") or "").strip() or None
            if c in scat_set:
                if t and t not in sterm_set:
                    t = None
                clean.append({"category": c, "term": t})
        # Apply kNN service-gate if 0/3 neighbors have services
        if knn_srv_cnt == 0:
            clean = []
        done[z] = clean
        if idx % 10 == 0 or idx == len(dev_ids):
            ckpt_path.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [service] {idx}/{len(dev_ids)} (calls={calls})", flush=True)
    ckpt_path.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
    return done, calls


def main() -> None:
    parser = argparse.ArgumentParser(description="Modular Multi-Call Per-Variable Specialists for Weak LLMs.")
    parser.add_argument("--provider", default="saia", choices=["saia", "hu"])
    parser.add_argument("--model", default="meta-llama-3.1-8b-instruct")
    parser.add_argument("--rpm", type=int, default=25)
    parser.add_argument("--fields", default="taxa,level,eco_term,service")
    parser.add_argument("--base-suite", default=str(ZERO_LLM_BASE_PRED))
    parser.add_argument("--tag-suffix", default="", help="Optional suffix for checkpoint directory (e.g. _oof12)")
    parser.add_argument("--save-winner", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    fields_to_run = [x.strip() for x in args.fields.split(",") if x.strip()]
    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_set = set(dev_ids)

    base_suite = load_jsonl_by_id(Path(args.base_suite))
    lex_cands = json.loads(LEXICON_CANDS_PATH.read_text(encoding="utf-8")) if LEXICON_CANDS_PATH.exists() else {}
    field_spec = load_field_spec()
    sci_map, ger_map = build_unambiguous_taxon_group_maps(train_gold, min_papers=2)
    sci_to_ger, term_to_cat, cat_to_terms = _build_train_glossaries(train_gold)

    de_texts, knn_map = _load_texts_and_knn(train_gold, dev_gold, dev_ids)
    client = RobustOpenAICompatClient(args.provider, args.model, 0.0, args.rpm)

    tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{args.provider}_{args.model}{args.tag_suffix}")
    ckpt_dir = REPO_ROOT / "outputs/specialists" / f"multicall_{tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results_by_field: dict[str, dict[str, Any]] = {}
    total_calls = 0

    if "taxa" in fields_to_run:
        print(f"\n>>> Running TAXA specialist ({args.provider}/{args.model})...", flush=True)
        res, c = run_taxa_specialist(
            client, dev_ids, dev_gold, de_texts, lex_cands, sci_to_ger, sci_map, ger_map,
            field_spec["taxa"]["subfields"]["species_group"]["values"], ckpt_dir / "taxa_ckpt.json",
        )
        results_by_field["taxa"] = res
        total_calls += c

    if "level" in fields_to_run:
        print(f"\n>>> Running LEVEL 2-step specialist ({args.provider}/{args.model})...", flush=True)
        res, c = run_level_specialist(
            client, dev_ids, dev_gold, train_gold, de_texts, knn_map,
            field_spec["biodiversity_level"]["values"], ckpt_dir / "level_ckpt.json",
        )
        results_by_field["level"] = res
        total_calls += c

    if "eco_term" in fields_to_run:
        print(f"\n>>> Running ECO_TERM hierarchical specialist ({args.provider}/{args.model})...", flush=True)
        res, c = run_eco_term_specialist(
            client, dev_ids, base_suite, de_texts, cat_to_terms, term_to_cat, ckpt_dir / "eco_term_ckpt.json",
        )
        results_by_field["eco_term"] = res
        total_calls += c

    if "service" in fields_to_run:
        print(f"\n>>> Running SERVICE gated specialist ({args.provider}/{args.model})...", flush=True)
        res, c = run_service_specialist(
            client, dev_ids, train_gold, de_texts, knn_map,
            field_spec["ecosystem_service"]["subfields"]["category"]["values"],
            field_spec["ecosystem_service"]["subfields"]["term"]["values"],
            ckpt_dir / "service_ckpt.json",
        )
        results_by_field["service"] = res
        total_calls += c

    # OFAT evaluation of EVERY specialist vs Zero-LLM base suite
    m_base = evaluate_predictions(dev_gold, base_suite, filter_ids=dev_set)
    fb = m_base["fields"]
    print(f"\n=== MULTI-CALL SPECIALIST OFAT EVALUATION ({args.provider}/{args.model}, calls={total_calls}) ===", flush=True)
    print(
        f"  {'Zero-LLM e5-base Suite (BASE)':38s} | C1={m_base['c1_macro_f1']:.4f} | C1+C2b={m_base['c2b_macro_f1']:.4f} | "
        f"Mic={m_base['micro_f1']:.4f} | hab={fb['habitat']['f1']:.3f} lvl={fb['biodiversity_level']['f1']:.3f} "
        f"eco={fb['ecosystem_type.category']['f1']:.3f}/{fb['ecosystem_type.term']['f1']:.3f} "
        f"spg={fb['taxa.species_group']['f1']:.3f} sci={fb['taxa.scientific_name']['f1']:.3f} ger={fb['taxa.german_name']['f1']:.3f} "
        f"srv={fb['ecosystem_service.category']['f1']:.3f}/{fb['ecosystem_service.term']['f1']:.3f}",
        flush=True,
    )

    def _swap(base: dict[str, dict[str, Any]], active_fields: list[str]) -> dict[str, dict[str, Any]]:
        out = copy.deepcopy(base)
        for z in dev_ids:
            if "taxa" in active_fields and "taxa" in results_by_field:
                out[z]["taxa"] = results_by_field["taxa"][z]
            if "level" in active_fields and "level" in results_by_field:
                out[z]["biodiversity_level"] = results_by_field["level"][z]
            if "eco_term" in active_fields and "eco_term" in results_by_field:
                out[z]["ecosystem_type"] = results_by_field["eco_term"][z]
            if "service" in active_fields and "service" in results_by_field:
                out[z]["ecosystem_service"] = results_by_field["service"][z]
        return out

    winning_fields: list[str] = []
    for f in fields_to_run:
        swapped = _swap(base_suite, [f])
        m = evaluate_predictions(dev_gold, swapped, filter_ids=dev_set)
        fl = m["fields"]
        dc1 = m["c1_macro_f1"] - m_base["c1_macro_f1"]
        dc2 = m["c2b_macro_f1"] - m_base["c2b_macro_f1"]
        print(
            f"  {f'+ {f} specialist ONLY':38s} | C1={m['c1_macro_f1']:.4f} ({dc1:+.4f}) | C1+C2b={m['c2b_macro_f1']:.4f} ({dc2:+.4f}) | "
            f"Mic={m['micro_f1']:.4f} | hab={fl['habitat']['f1']:.3f} lvl={fl['biodiversity_level']['f1']:.3f} "
            f"eco={fl['ecosystem_type.category']['f1']:.3f}/{fl['ecosystem_type.term']['f1']:.3f} "
            f"spg={fl['taxa.species_group']['f1']:.3f} sci={fl['taxa.scientific_name']['f1']:.3f} ger={fl['taxa.german_name']['f1']:.3f} "
            f"srv={fl['ecosystem_service.category']['f1']:.3f}/{fl['ecosystem_service.term']['f1']:.3f}",
            flush=True,
        )
        if dc1 > 0 or (f == "service" and dc2 > 0):
            winning_fields.append(f)

    # Full combo & winning-only combo
    for label, flist in [("ALL specialists combined", fields_to_run), (f"WINNING specialists ({','.join(winning_fields)})", winning_fields)]:
        if not flist:
            continue
        comb = _swap(base_suite, flist)
        m = evaluate_predictions(dev_gold, comb, filter_ids=dev_set)
        fl = m["fields"]
        print(
            f"  {label:38s} | C1={m['c1_macro_f1']:.4f} | C1+C2b={m['c2b_macro_f1']:.4f} | "
            f"Mic={m['micro_f1']:.4f} | hab={fl['habitat']['f1']:.3f} lvl={fl['biodiversity_level']['f1']:.3f} "
            f"eco={fl['ecosystem_type.category']['f1']:.3f}/{fl['ecosystem_type.term']['f1']:.3f} "
            f"spg={fl['taxa.species_group']['f1']:.3f} sci={fl['taxa.scientific_name']['f1']:.3f} ger={fl['taxa.german_name']['f1']:.3f} "
            f"srv={fl['ecosystem_service.category']['f1']:.3f}/{fl['ecosystem_service.term']['f1']:.3f}",
            flush=True,
        )
        if args.save_winner and label.startswith("WINNING"):
            mid = f"multicall_specialists_{tag}"
            out_dir = save_reproducible_run(
                model_id=mid,
                model_title=f"Multi-Call Per-Variable Specialists ({args.provider}/{args.model})",
                category="architectures",
                predictions=comb,
                metrics=m,
                runtime_seconds=round(time.time() - t0, 1),
                seed=SEED,
                config={
                    "provider": args.provider,
                    "model": args.model,
                    "winning_fields": winning_fields,
                    "total_calls": total_calls,
                },
            )
            print(f"Saved winning multi-call combo -> {out_dir}", flush=True)

    print(f"\nDone in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
