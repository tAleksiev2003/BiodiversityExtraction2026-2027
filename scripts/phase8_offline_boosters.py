#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Phase-8 Zero-API Boosters (Calibrated Level Combiner & Taxa Glossary)
========================================================================================
- Idea 2 (Calibrated `biodiversity_level` Combiner — 0 API calls):
    Tests combining our 12-Encoder 0-Call OOF Meta-Stacker (`level 0.443`, with saved
    calibrated probabilities in `meta_probs_dev100.json`) and our LLM `lvlsys2` runs
    (`DS_lvlsys2 0.453`, `Qwen_lvlsys2 0.450`):
      - High-confidence encoder union (`p >= thr + margin`, margin in {0.10, 0.15, 0.20})
      - Intersection (high precision)
      - 2-of-3 quorum across (DS_lvlsys2, Qwen_lvlsys2, 12-Enc OOF-Meta)

- Idea 4 (Train-908 Latin->German Glossary + German Plural Norm — 0 API calls):
    Applies our strictly Train-908-derived `sci -> ger` glossary (for unambiguous pairs
    seen >= 2x in Train-908) + unique train-vocab singular/plural normalization on top of
    our top `DS_lvlsys2` and `Qwen_lvlsys2` pipelines to lift `taxa.german_name` & C1+C2b.

- Usage (on lenlenovo):
    .venv/bin/python -u scripts/phase8_offline_boosters.py
========================================================================================
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id
from scripts.offline_error_fixes_experiment import paired_bootstrap_c1_delta


def build_train_taxa_glossary(train_gold: dict[str, dict[str, Any]], min_papers: int = 2) -> tuple[dict[str, str], dict[str, str]]:
    """Builds strictly Train-908 unambiguous sci->ger map & unique German plural-norm map."""
    sci_ger: dict[str, Counter[str]] = defaultdict(Counter)
    ger_vocab: Counter[str] = Counter()
    for rec in train_gold.values():
        seen_pairs: set[tuple[str, str]] = set()
        for t in rec.get("taxa") or []:
            s = str(t.get("scientific_name") or "").strip()
            g = str(t.get("german_name") or "").strip()
            if g:
                ger_vocab[g] += 1
            if s and s != "-" and g:
                seen_pairs.add((s.lower(), g))
        for sl, g in seen_pairs:
            sci_ger[sl][g] += 1

    # Unambiguous sci -> ger (100% pure or >=80% dominant with >= min_papers)
    sci_to_ger: dict[str, str] = {}
    for sl, cnt in sci_ger.items():
        top_g, top_c = cnt.most_common(1)[0]
        tot = sum(cnt.values())
        if top_c >= min_papers and (top_c / tot) >= 0.80:
            sci_to_ger[sl] = top_g

    # Unique singular -> plural map strictly from train German vocabulary
    vocab_lower = {g.lower(): g for g in ger_vocab}
    plural_map: dict[str, str] = {}
    for g in list(ger_vocab.keys()):
        gl = g.lower()
        for suf in ("e", "n", "en", "s"):
            if gl.endswith(suf) and len(gl) > len(suf) + 3:
                stem = gl[: -len(suf)]
                if stem not in vocab_lower:
                    plural_map[stem] = g
    return sci_to_ger, plural_map


def apply_glossary_and_plural_norm(
    preds: dict[str, dict[str, Any]],
    sci_to_ger: dict[str, str],
    plural_map: dict[str, str],
) -> tuple[dict[str, dict[str, Any]], int, int]:
    """Fills missing german_name from Train-908 glossary and normalizes non-vocab singulars."""
    out = copy.deepcopy(preds)
    filled, normed = 0, 0
    for rec in out.values():
        for t in rec.get("taxa") or []:
            s = str(t.get("scientific_name") or "").strip()
            g = str(t.get("german_name") or "").strip()
            if s and s != "-" and not g and s.lower() in sci_to_ger:
                t["german_name"] = sci_to_ger[s.lower()]
                filled += 1
            elif g and g.lower() in plural_map:
                t["german_name"] = plural_map[g.lower()]
                normed += 1
    return out, filled, normed


def main() -> None:
    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_set = set(dev_ids)

    ds_base = load_jsonl_by_id(
        REPO_ROOT / "outputs/architectures/ds41_1call_lvlsys2_post_oof12_habeco/ds41_1call_lvlsys2_post_oof12_habeco_predictions.jsonl"
    )
    qwen_base = load_jsonl_by_id(
        REPO_ROOT / "outputs/architectures/qwen27b_lvlsys2_post_oofmeta_hab_hier_ecoterm/qwen27b_lvlsys2_post_oofmeta_hab_hier_ecoterm_predictions.jsonl"
    )
    oof12_dir = REPO_ROOT / "outputs/architectures/c1_zero_llm_multismall_oof_stacker"
    oof12 = load_jsonl_by_id(oof12_dir / "c1_zero_llm_multismall_oof_stacker_predictions.jsonl")
    meta_probs = json.loads((oof12_dir / "meta_probs_dev100.json").read_text(encoding="utf-8"))
    lvl_scores = np.array(meta_probs["biodiversity_level"]["dev_scores"], dtype=np.float32)
    lvl_labels = list(meta_probs["biodiversity_level"]["labels"])
    lvl_thrs = np.array(meta_probs["biodiversity_level"]["thresholds"], dtype=np.float32)

    print("=== IDEA 2: CALIBRATED `biodiversity_level` COMBINERS (0 API CALLS) ===", flush=True)
    for bname, base in [("DS-4.1 1-Call (0.6718)", ds_base), ("Qwen-27B #1 (0.6738)", qwen_base)]:
        m0 = evaluate_predictions(dev_gold, base, filter_ids=dev_set)
        print(f"\n[{bname}] BASE: C1={m0['c1_macro_f1']:.4f} | lvl={m0['fields']['biodiversity_level']['f1']:.4f} (P={m0['fields']['biodiversity_level']['precision']:.3f}/R={m0['fields']['biodiversity_level']['recall']:.3f})")

        # A. High-confidence encoder union at margin in {0.0, 0.10, 0.15, 0.20}
        for margin in (0.0, 0.10, 0.15, 0.20):
            cand = copy.deepcopy(base)
            for i, z in enumerate(dev_ids):
                cur = set(cand[z].get("biodiversity_level") or [])
                for j, l in enumerate(lvl_labels):
                    if lvl_scores[i, j] >= min(0.95, float(lvl_thrs[j]) + margin):
                        cur.add(l)
                cand[z]["biodiversity_level"] = sorted(cur)
            m = evaluate_predictions(dev_gold, cand, filter_ids=dev_set)
            fl = m["fields"]["biodiversity_level"]
            _, _, win = paired_bootstrap_c1_delta(dev_gold, base, cand, dev_ids, n_boot=500)
            print(f"  + OOF-12 Union (margin=+{margin:.2f}): C1={m['c1_macro_f1']:.4f} ({m['c1_macro_f1']-m0['c1_macro_f1']:+.4f}, win={win*100:4.1f}%) | lvl={fl['f1']:.4f} (P={fl['precision']:.3f}/R={fl['recall']:.3f})")

        # B. 2-of-3 Quorum (DS_lvlsys2 + Qwen_lvlsys2 + OOF-12)
        cand_q = copy.deepcopy(base)
        for z in dev_ids:
            votes = Counter()
            for src in (ds_base, qwen_base, oof12):
                for l in src[z].get("biodiversity_level") or []:
                    votes[l] += 1
            cand_q[z]["biodiversity_level"] = sorted(l for l, c in votes.items() if c >= 2)
        mq = evaluate_predictions(dev_gold, cand_q, filter_ids=dev_set)
        flq = mq["fields"]["biodiversity_level"]
        _, _, winq = paired_bootstrap_c1_delta(dev_gold, base, cand_q, dev_ids, n_boot=500)
        print(f"  + 2-of-3 Quorum (DS+Qwen+OOF12): C1={mq['c1_macro_f1']:.4f} ({mq['c1_macro_f1']-m0['c1_macro_f1']:+.4f}, win={winq*100:4.1f}%) | lvl={flq['f1']:.4f} (P={flq['precision']:.3f}/R={flq['recall']:.3f})")

    print("\n=== IDEA 4: TRAIN-908 LATIN->GERMAN GLOSSARY + PLURAL NORM (0 API CALLS) ===", flush=True)
    sci_to_ger, plural_map = build_train_taxa_glossary(train_gold, min_papers=2)
    print(f"Glossary size: sci->ger={len(sci_to_ger)}, unique plural_map={len(plural_map)}")
    for bname, base in [("DS-4.1 1-Call (0.6718)", ds_base), ("Qwen-27B #1 (0.6738)", qwen_base)]:
        m0 = evaluate_predictions(dev_gold, base, filter_ids=dev_set)
        boosted, filled, normed = apply_glossary_and_plural_norm(base, sci_to_ger, plural_map)
        m1 = evaluate_predictions(dev_gold, boosted, filter_ids=dev_set)
        print(
            f"  {bname:25s}: filled={filled:2d} normed={normed:2d} | "
            f"ger {m0['fields']['taxa.german_name']['f1']:.4f} -> {m1['fields']['taxa.german_name']['f1']:.4f} ({m1['fields']['taxa.german_name']['f1']-m0['fields']['taxa.german_name']['f1']:+.4f}) | "
            f"C1+C2b {m0['c2b_macro_f1']:.4f} -> {m1['c2b_macro_f1']:.4f} ({m1['c2b_macro_f1']-m0['c2b_macro_f1']:+.4f}) | "
            f"Mic {m0['micro_f1']:.4f} -> {m1['micro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
