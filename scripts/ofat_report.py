#!/usr/bin/env python3
"""Per-field OFAT report: every run against its baseline, with a paired bootstrap.

A corpus C1 delta on Dev-100 is inside seed noise when it is smaller than about
2-3 points. That is too coarse to judge a change that moves one field only. This
script prints, for each run directory:

  * C1 / C1+C2b / Micro and their deltas, with a paired bootstrap over the Dev
    papers (paper-level resampling) for the C1 delta: mean, 95 % interval and the
    share of draws with delta > 0,
  * every scored field with F1, precision, recall, FP and FN of the run AND their
    changes against the baseline, so a gain can be read as "fewer false labels"
    or "more true labels" and checked for damage in the other fields.

Usage (from the repo root):
    .venv/bin/python scripts/ofat_report.py \
        --baseline outputs/architectures/<baseline_run_id> \
        --runs outputs/architectures/<run_a> outputs/architectures/<run_b> \
        [--out outputs/catchup_queue/summary.md] [--bootstrap 2000]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import ALL_EVAL_FIELDS, C1_FIELDS, evaluate_predictions, extract_field_set  # noqa: E402

C1_IDX = [ALL_EVAL_FIELDS.index(f) for f in C1_FIELDS]


def load_run(run_dir: Path) -> tuple[str, dict[str, dict]]:
    """Reads <run_id>_predictions.jsonl of a run directory into an id -> record map."""
    hits = glob.glob(str(run_dir / "*_predictions.jsonl"))
    if not hits:
        raise SystemExit(f"no *_predictions.jsonl in {run_dir}")
    out: dict[str, dict] = {}
    for line in Path(hits[0]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return run_dir.name, out


def load_gold(gold_path: Path | None = None, ids_path: Path | None = None) -> tuple[dict[str, dict], list[str]]:
    """Reads the gold records and the paper list (defaults: the Dev-100 split)."""
    gold_path = gold_path or (REPO_ROOT / "data/gold/dev.jsonl")
    ids_path = ids_path or (REPO_ROOT / "data/gold/dev_100_ids.txt")
    gold: dict[str, dict] = {}
    for line in gold_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            gold[rec["zotitem_ptr_id"]] = rec
    ids = [l.strip() for l in ids_path.read_text().splitlines() if l.strip()]
    return gold, ids


def per_paper_counts(gold: dict, pred: dict, ids: list[str]) -> np.ndarray:
    """(papers x fields x [tp, fp, fn])."""
    arr = np.zeros((len(ids), len(ALL_EVAL_FIELDS), 3), dtype=np.float64)
    for i, z in enumerate(ids):
        for j, f in enumerate(ALL_EVAL_FIELDS):
            g = extract_field_set(gold[z], f)
            p = extract_field_set(pred.get(z, {}), f)
            arr[i, j] = (len(g & p), len(p - g), len(g - p))
    return arr


def macro(arr: np.ndarray, field_idx: list[int]) -> float:
    """Macro-F1 over the given fields from summed TP/FP/FN (official corpus arithmetic)."""
    s = arr.sum(axis=0)
    tp, fp, fn = s[:, 0], s[:, 1], s[:, 2]
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-9), 0.0)
    return float(f1[field_idx].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True, help="Run directory of the no-flag baseline")
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories to compare against the baseline")
    parser.add_argument("--gold", default=None, help="Gold JSONL (default: data/gold/dev.jsonl)")
    parser.add_argument("--ids-file", default=None,
                        help="Paper list (default: data/gold/dev_100_ids.txt; for Train-300 arms: "
                             "outputs/trainval_300/trainval_ids.txt with --gold data/gold/train.jsonl)")
    parser.add_argument("--out", default=None, help="Optional markdown output file")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    gold, ids = load_gold(Path(args.gold) if args.gold else None, Path(args.ids_file) if args.ids_file else None)
    id_set = set(ids)
    base_name, base = load_run(Path(args.baseline))
    base_m = evaluate_predictions(gold, base, filter_ids=id_set)
    base_c = per_paper_counts(gold, base, ids)
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(ids), size=(args.bootstrap, len(ids)))
    all_idx = list(range(len(ALL_EVAL_FIELDS)))
    boot_base = {name: np.array([macro(base_c[d], idx) for d in draws])
                 for name, idx in (("c1", C1_IDX), ("all", all_idx))}

    lines = [f"# OFAT report - baseline `{base_name}`\n",
             f"Baseline: C1 {base_m['c1_macro_f1']:.4f} / C1+C2b {base_m['c2b_macro_f1']:.4f} / "
             f"Micro {base_m['micro_f1']:.4f} on {len(ids)} evaluation papers. Paired bootstrap: {args.bootstrap} draws.\n",
             "| run | C1 | dC1 [95% CI] | P(dC1>0) | C1+C2b (d) | Micro (d) |",
             "|---|---:|---|---:|---:|---:|"]
    detail: list[str] = []
    for run in args.runs:
        name, pred = load_run(Path(run))
        if not id_set <= set(pred):
            lines.append(f"| `{name}` | incomplete ({len(id_set & set(pred))}/{len(ids)} papers) | | | | |")
            continue
        m = evaluate_predictions(gold, pred, filter_ids=id_set)
        c = per_paper_counts(gold, pred, ids)
        d_c1 = np.array([macro(c[d], C1_IDX) for d in draws]) - boot_base["c1"]
        d_all = np.array([macro(c[d], all_idx) for d in draws]) - boot_base["all"]
        lo, hi = np.percentile(d_c1, [2.5, 97.5])
        lines.append(
            f"| `{name}` | {m['c1_macro_f1']:.4f} | {d_c1.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | "
            f"{(d_c1 > 0).mean():.2f} | {m['c2b_macro_f1']:.4f} ({m['c2b_macro_f1'] - base_m['c2b_macro_f1']:+.4f}; "
            f"boot {d_all.mean():+.4f}) | {m['micro_f1']:.4f} ({m['micro_f1'] - base_m['micro_f1']:+.4f}) |"
        )
        detail.append(f"\n## `{name}`\n")
        detail.append("| field | F1 | dF1 | P (d) | R (d) | FP (d) | FN (d) |")
        detail.append("|---|---:|---:|---|---|---|---|")
        for f in ALL_EVAL_FIELDS:
            b, r = base_m["fields"][f], m["fields"][f]
            detail.append(
                f"| {f} | {r['f1']:.3f} | {r['f1'] - b['f1']:+.3f} | {r['precision']:.2f} ({r['precision'] - b['precision']:+.2f}) | "
                f"{r['recall']:.2f} ({r['recall'] - b['recall']:+.2f}) | {r['fp']} ({r['fp'] - b['fp']:+d}) | {r['fn']} ({r['fn'] - b['fn']:+d}) |"
            )
    lines.append("")
    lines += detail
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
