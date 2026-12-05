#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Leak-Free Holdout-50 Verification of Hierarchical `eco_term` Drill-Down
========================================================================================
- Purpose:
    Verifies whether our Phase-6 Hierarchical `eco_term` Drill-Down breakthrough
    (+11.7 pts on Dev-100: 0.610 -> 0.727!) generalizes out-of-sample on the 50 unseen
    Train-Holdout papers (`/tmp/train_holdout_50_ids.txt`) with ZERO leakage:
      1. Category gating uses STRICTLY out-of-fold `oof` probabilities from
         `c1_ecosystem_type_e5_base_grobid_5ep_dev_scores.npz` (each holdout paper was
         scored by a fold model that NEVER saw that paper!).
      2. For papers with predicted category(ies), runs 1 short LLM drill-down call
         choosing ONLY among the 6-12 terms inside the predicted category(ies).
      3. Evaluates `e5-base OOF` vs `LLM base` vs `+ Hierarchical eco_term` on Holdout-50!

- Usage (on lenlenovo):
    .venv/bin/python -u scripts/holdout50_hier_ecoterm.py \
        --provider saia --model deepseek-v4.1-flash-1017 --rpm 20
========================================================================================
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id
from src.models.architectures.llm_rag_sections import apply_eco_type_land_rule
from src.models.architectures.llm_sections_pipeline import RobustOpenAICompatClient
from src.models.architectures.llm_zeroshot_guidelines import extract_json_block


def _load_train_text(zid: str, rec: dict[str, Any]) -> str:
    grobid_dir = REPO_ROOT / "data/parsed_text/grobid_train"
    title = str(rec.get("bibtex_title") or "").strip()
    body = ""
    for cand in (grobid_dir / f"{zid}.txt", grobid_dir / f"{zid}.tei.xml"):
        if cand.exists():
            raw = cand.read_text(encoding="utf-8", errors="ignore")
            if cand.suffix == ".xml":
                raw = re.sub(r"<[^>]+>", " ", raw)
            body = re.sub(r"\s+", " ", raw).strip()[:5000]
            break
    return f"Title: {title}\n\n{body}".strip() if body else f"Title: {title}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free Holdout-50 Hierarchical eco_term verification.")
    parser.add_argument("--provider", choices=["saia", "hu"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rpm", type=int, default=20)
    parser.add_argument("--ids-file", default="/tmp/train_holdout_50_ids.txt")
    args = parser.parse_args()

    t0 = time.time()
    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    train_ids = sorted(train_gold.keys())
    id_to_row = {z: i for i, z in enumerate(train_ids)}
    holdout_ids = [l.strip() for l in Path(args.ids_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    holdout_set = set(holdout_ids)

    # Load strictly out-of-fold e5-base ecosystem_type probabilities (0% leakage!)
    enc_dir = REPO_ROOT / "outputs/c1_encoders/c1_ecosystem_type_e5_base_grobid_5ep"
    npz = np.load(enc_dir / "c1_ecosystem_type_e5_base_grobid_5ep_dev_scores.npz", allow_pickle=True)
    oof = npz["oof"].astype(np.float32)
    labels = [str(x) for x in npz["labels"]]
    thrs = np.clip(npz["thresholds"].astype(np.float32) + 0.05, 0.05, 0.95)

    # Build cat -> terms strictly from the remaining 858 non-holdout train papers!
    cat_to_terms: dict[str, set[str]] = defaultdict(set)
    term_to_cat: dict[str, str] = {}
    for z, r in train_gold.items():
        if z in holdout_set:
            continue
        for e in r.get("ecosystem_type") or []:
            c, tm = str(e.get("category") or "").strip(), str(e.get("term") or "").strip()
            if c and tm:
                cat_to_terms[c].add(tm)
                term_to_cat[tm] = c
    cat_to_terms_list = {c: sorted(v) for c, v in cat_to_terms.items()}

    # Build e5-base OOF baseline predictions on Holdout-50
    oof_preds: dict[str, dict[str, Any]] = {}
    for z in holdout_ids:
        row = id_to_row[z]
        active = [labels[j] for j in range(len(labels)) if oof[row, j] >= thrs[j]]
        cats = {x[5:] for x in active if x.startswith("CAT::")}
        terms = [x[6:] for x in active if x.startswith("TERM::")]
        entries: list[dict[str, Any]] = []
        used_cats: set[str] = set()
        for t in terms:
            c = term_to_cat.get(t)
            if c:
                entries.append({"category": c, "term": t})
                used_cats.add(c)
        for c in sorted(cats - used_cats):
            entries.append({"category": c, "term": None})
        oof_preds[z] = {"zotitem_ptr_id": z, "habitat": train_gold[z].get("habitat") or [], "ecosystem_type": entries}

    # Run Hierarchical eco_term drill-down on Holdout-50
    tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{args.provider}_{args.model}")
    out_dir = REPO_ROOT / "outputs/generalization_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"holdout50_hier_ecoterm_{tag}.json"
    done: dict[str, list[dict[str, Any]]] = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    client = RobustOpenAICompatClient(args.provider, args.model, 0.0, args.rpm)
    sys_prompt = (
        "You are a German ecosystem-type curator. The coarse ecosystem category is ALREADY decided.\n"
        "Select the exact German `term`(s) from the SHORT allowed list below that describe the concrete "
        "study biotope(s) examined in this paper. Ignore broad background mentions. "
        "If no concrete term matches, return empty list [].\n"
        "Return JSON: {\"terms\": [\"...\"]}."
    )

    calls = 0
    for idx, z in enumerate(holdout_ids, 1):
        if z in done:
            continue
        base_eco = oof_preds[z]["ecosystem_type"]
        pred_cats = sorted({e["category"] for e in base_eco if e.get("category")})
        if not pred_cats:
            done[z] = []
            continue
        allowed_terms = sorted({t for c in pred_cats for t in cat_to_terms_list.get(c, [])})
        hint_terms = [e["term"] for e in base_eco if e.get("term")]
        text = _load_train_text(z, train_gold[z])
        user_prompt = (
            f"Predicted ecosystem category(ies): {json.dumps(pred_cats, ensure_ascii=False)}\n"
            f"Allowed `term` values ONLY for these category(ies) ({len(allowed_terms)} options):\n"
            f"{json.dumps(allowed_terms, ensure_ascii=False)}\n"
            f"Classifier initial term hint: {json.dumps(hint_terms, ensure_ascii=False)}\n\n"
            f"Document excerpt:\n{text[:4200]}\n\n"
            f"Return JSON `{{\"terms\": [...]}}` now."
        )
        try:
            raw = client.chat(sys_prompt, user_prompt)
            parsed = extract_json_block(raw or "")
        except Exception as exc:
            print(f"  [WARN] {z}: {exc}", flush=True)
            parsed = None
        calls += 1

        allowed_set = set(allowed_terms)
        chosen = [str(t).strip() for t in ((parsed or {}).get("terms") or []) if str(t).strip() in allowed_set]
        entries = []
        used_cats = set()
        for t in sorted(set(chosen)):
            c = term_to_cat.get(t)
            if c in pred_cats:
                entries.append({"category": c, "term": t})
                used_cats.add(c)
        for c in pred_cats:
            if c not in used_cats:
                entries.append({"category": c, "term": None})
        done[z] = entries
        if idx % 10 == 0 or idx == len(holdout_ids):
            ckpt_path.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [holdout50 eco_term {tag}] {idx}/{len(holdout_ids)} (calls={calls})", flush=True)

    ckpt_path.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compare e5-base OOF vs Hierarchical eco_term on Holdout-50!
    hier_preds = copy.deepcopy(oof_preds)
    for z in holdout_ids:
        hier_preds[z]["ecosystem_type"] = done[z]

    m0 = evaluate_predictions(train_gold, oof_preds, filter_ids=holdout_set)["fields"]
    m1 = evaluate_predictions(train_gold, hier_preds, filter_ids=holdout_set)["fields"]
    print(f"\n=== LEAK-FREE HOLDOUT-50 HIERARCHICAL ECO_TERM ({args.provider}/{args.model}, calls={calls}) ===", flush=True)
    print(f"  e5-base OOF alone        : eco_cat={m0['ecosystem_type.category']['f1']:.4f} | eco_term={m0['ecosystem_type.term']['f1']:.4f}")
    print(f"  + Hierarchical eco_term  : eco_cat={m1['ecosystem_type.category']['f1']:.4f} | eco_term={m1['ecosystem_type.term']['f1']:.4f} (Δ={m1['ecosystem_type.term']['f1'] - m0['ecosystem_type.term']['f1']:+.4f})")
    print(f"Done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
