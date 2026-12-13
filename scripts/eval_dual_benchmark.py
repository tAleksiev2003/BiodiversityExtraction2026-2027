#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Dual-Benchmark Evaluator (v1_old vs. v2_new / dev_merged)
========================================================================================
- Purpose:
    Evaluates any predictions JSONL file side-by-side on:
      1. `v1_old`    : original `data/gold/dev.jsonl` (Dev-100)
      2. `v2_new`    : re-annotated denser C1 `data/gold/dev_new.jsonl` (Dev-100)
      3. `v2_merged` : re-annotated C1 + original C2b `data/gold/dev_merged.jsonl` (Dev-100)
    Guarantees strict separation between old and new labeling regimes.

- Usage:
    .venv/bin/python scripts/eval_dual_benchmark.py path/to/predictions.jsonl [path2.jsonl ...]
========================================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: eval_dual_benchmark.py <predictions.jsonl> [more.jsonl ...]")
        sys.exit(1)

    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_set = set(dev_ids)

    g_old = {k: v for k, v in load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl").items() if k in dev_set}
    g_new_p = REPO_ROOT / "data/gold/dev_new.jsonl"
    g_mrg_p = REPO_ROOT / "data/gold/dev_merged.jsonl"
    g_new = load_jsonl_by_id(g_new_p) if g_new_p.exists() else {}
    g_mrg = load_jsonl_by_id(g_mrg_p) if g_mrg_p.exists() else {}

    for arg in sys.argv[1:]:
        p = Path(arg)
        preds = {k: v for k, v in load_jsonl_by_id(p).items() if k in dev_set}
        print(f"\n=== {p.name} (N={len(preds)}) ===")
        for label, g in [("v1_old   (dev.jsonl)       ", g_old), ("v2_new   (dev_new.jsonl)   ", g_new), ("v2_merged(dev_merged.jsonl)", g_mrg)]:
            if not g:
                continue
            fids = set(g.keys()) & dev_set
            m = evaluate_predictions(g, preds, filter_ids=fids)
            fl = m["fields"]
            print(
                f"  {label} | C1={m['c1_macro_f1']:.4f} | C1+C2b={m['c2b_macro_f1']:.4f} | Mic={m['micro_f1']:.4f} | "
                f"hab={fl['habitat']['f1']:.3f} lvl={fl['biodiversity_level']['f1']:.3f} "
                f"eco={fl['ecosystem_type.category']['f1']:.3f}/{fl['ecosystem_type.term']['f1']:.3f} "
                f"spg={fl['taxa.species_group']['f1']:.3f} "
                f"svc={fl['ecosystem_service.category']['f1']:.3f}/{fl['ecosystem_service.term']['f1']:.3f}"
            )


if __name__ == "__main__":
    main()
