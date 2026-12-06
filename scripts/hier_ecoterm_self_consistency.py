#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: 3x Self-Consistency Voting for Hierarchical `eco_term` Drill-Down
========================================================================================
- Concept:
    Our 51-call Hierarchical `eco_term` Drill-Down is our single biggest lever
    (`0.610 -> 0.727` on Qwen-27B, `0.655` on DS-4.1; verified out-of-sample on
    Holdout-50: `+4.1` pts DS, `+3.5` pts Qwen). Single-run LLM decoding carries
    variance, so we run 3 independent passes at `temperature=0.3` (~153 tiny calls
    total) and evaluate:
      - Pass 1 / 2 / 3 individual F1 (measures run variance!)
      - 2-of-3 Majority Vote (stabilizes precision & F1!)
      - 3-of-3 Strict Consensus & 1-of-3 Union

- Usage (on lenlenovo):
    .venv/bin/python -u scripts/hier_ecoterm_self_consistency.py \
        --provider hu --model hu-reasoning --rpm 15 --passes 3 --temperature 0.3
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id
from src.models.architectures.llm_rag_sections import apply_eco_type_land_rule, extract_auto_routed_sections
from src.models.architectures.llm_sections_pipeline import RobustOpenAICompatClient
from src.models.architectures.llm_zeroshot_guidelines import extract_json_block

ZERO_LLM_BASE_PRED = (
    REPO_ROOT
    / "outputs/architectures/c1_zero_llm_e5_base_suite_ectl_r2d"
    / "c1_zero_llm_e5_base_suite_ectl_r2d_predictions.jsonl"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="3x Self-Consistency voting on Hierarchical eco_term drill-down.")
    parser.add_argument("--provider", choices=["saia", "hu"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rpm", type=int, default=20)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.3)
    args = parser.parse_args()

    t0 = time.time()
    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_set = set(dev_ids)
    base_suite = load_jsonl_by_id(ZERO_LLM_BASE_PRED)

    cat_terms: dict[str, set[str]] = defaultdict(set)
    term_to_cat: dict[str, str] = {}
    for rec in train_gold.values():
        for e in rec.get("ecosystem_type") or []:
            c, tm = str(e.get("category") or "").strip(), str(e.get("term") or "").strip()
            if c and tm:
                cat_terms[c].add(tm)
                term_to_cat[tm] = c
    cat_to_terms = {c: sorted(v) for c, v in cat_terms.items()}

    pdf_dir = REPO_ROOT / "data/raw_pdfs/dev"
    de_texts: dict[str, str] = {}
    for z in dev_ids:
        rec = dev_gold[z]
        title = str(rec.get("bibtex_title") or "").strip()
        try:
            sections = extract_auto_routed_sections(z, rec, pdf_dir, "http://127.0.0.1:8070")
            budget_per_sec = max(1800, 9000 // max(1, len(sections)))
            sec = "\n\n".join(f"### {s['section_name']}\n{s['text'][:budget_per_sec]}" for s in sections)
        except Exception:
            sec = ""
        de_texts[z] = f"Title: {title}\n\n{sec[:5000]}".strip() if sec else f"Title: {title}"

    tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{args.provider}_{args.model}")
    out_dir = REPO_ROOT / "outputs/specialists" / f"sc_ecoterm_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "passes_ckpt.json"
    all_passes: dict[str, dict[str, list[str]]] = (
        json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    )

    sys_prompt = (
        "You are a German ecosystem-type curator. The coarse ecosystem category is ALREADY decided.\n"
        "Select the exact German `term`(s) from the SHORT allowed list below that describe the concrete "
        "study biotope(s) examined in this paper. Ignore broad background mentions. "
        "If no concrete term matches, return empty list [].\n"
        "Return JSON: {\"terms\": [\"...\"]}."
    )

    client = RobustOpenAICompatClient(args.provider, args.model, args.temperature, args.rpm)
    total_calls = 0

    for p_idx in range(1, args.passes + 1):
        pkey = f"pass_{p_idx}"
        done = all_passes.setdefault(pkey, {})
        print(f"\n>>> [{tag}] Self-Consistency {pkey}/{args.passes} (temp={args.temperature})...", flush=True)
        for idx, z in enumerate(dev_ids, 1):
            if z in done:
                continue
            base_eco = base_suite[z].get("ecosystem_type") or []
            pred_cats = sorted({e["category"] for e in base_eco if e.get("category")})
            if not pred_cats:
                done[z] = []
                continue
            allowed_terms = sorted({t for c in pred_cats for t in cat_to_terms.get(c, [])})
            hint_terms = [e["term"] for e in base_eco if e.get("term")]
            user_prompt = (
                f"Predicted ecosystem category(ies): {json.dumps(pred_cats, ensure_ascii=False)}\n"
                f"Allowed `term` values ONLY for these category(ies) ({len(allowed_terms)} options):\n"
                f"{json.dumps(allowed_terms, ensure_ascii=False)}\n"
                f"Classifier initial term hint: {json.dumps(hint_terms, ensure_ascii=False)}\n\n"
                f"Document excerpt:\n{de_texts[z][:4200]}\n\n"
                f"Return JSON `{{\"terms\": [...]}}` now."
            )
            try:
                raw = client.chat(sys_prompt, user_prompt)
                parsed = extract_json_block(raw or "")
            except Exception as exc:
                print(f"    [WARN] {pkey} {z}: {exc}", flush=True)
                parsed = None
            total_calls += 1
            allowed_set = set(allowed_terms)
            chosen = sorted({str(t).strip() for t in ((parsed or {}).get("terms") or []) if str(t).strip() in allowed_set})
            done[z] = chosen
            if idx % 20 == 0 or idx == len(dev_ids):
                ckpt_path.write_text(json.dumps(all_passes, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  [{pkey}] {idx}/{len(dev_ids)} (calls={total_calls})", flush=True)
        ckpt_path.write_text(json.dumps(all_passes, ensure_ascii=False, indent=2), encoding="utf-8")

    def _build_eco_from_terms(z: str, chosen_terms: list[str]) -> list[dict[str, Any]]:
        pred_cats = sorted({e["category"] for e in (base_suite[z].get("ecosystem_type") or []) if e.get("category")})
        entries: list[dict[str, Any]] = []
        used_cats: set[str] = set()
        for t in sorted(set(chosen_terms)):
            c = term_to_cat.get(t)
            if c in pred_cats:
                entries.append({"category": c, "term": t})
                used_cats.add(c)
        for c in pred_cats:
            if c not in used_cats:
                entries.append({"category": c, "term": None})
        tmp = {"habitat": base_suite[z].get("habitat") or [], "ecosystem_type": entries}
        apply_eco_type_land_rule(tmp)
        return tmp["ecosystem_type"]

    print(f"\n=== SELF-CONSISTENCY RESULTS ({args.provider}/{args.model}, calls={total_calls}) ===", flush=True)
    for p_idx in range(1, args.passes + 1):
        pkey = f"pass_{p_idx}"
        preds = copy.deepcopy(base_suite)
        for z in dev_ids:
            preds[z]["ecosystem_type"] = _build_eco_from_terms(z, all_passes[pkey].get(z, []))
        m = evaluate_predictions(dev_gold, preds, filter_ids=dev_set)
        f = m["fields"]
        print(f"  {pkey:18s}: C1={m['c1_macro_f1']:.4f} | eco_cat={f['ecosystem_type.category']['f1']:.4f} eco_term={f['ecosystem_type.term']['f1']:.4f}")

    # Evaluate k-of-3 votes (k=1 union, k=2 majority, k=3 strict)
    for k, kname in [(1, "1-of-3 Union"), (2, "2-of-3 Majority"), (3, "3-of-3 Strict")]:
        preds = copy.deepcopy(base_suite)
        out_map: dict[str, list[dict[str, Any]]] = {}
        for z in dev_ids:
            vc = Counter()
            for p_idx in range(1, args.passes + 1):
                for t in all_passes[f"pass_{p_idx}"].get(z, []):
                    vc[t] += 1
            chosen = [t for t, c in vc.items() if c >= k]
            eco = _build_eco_from_terms(z, chosen)
            preds[z]["ecosystem_type"] = eco
            out_map[z] = eco
        m = evaluate_predictions(dev_gold, preds, filter_ids=dev_set)
        f = m["fields"]
        print(f"  {kname:18s}: C1={m['c1_macro_f1']:.4f} | eco_cat={f['ecosystem_type.category']['f1']:.4f} eco_term={f['ecosystem_type.term']['f1']:.4f}")
        if k == 2:
            (out_dir / "eco_term_majority_2of3.json").write_text(json.dumps(out_map, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
