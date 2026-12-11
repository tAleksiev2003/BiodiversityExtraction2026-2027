#!/usr/bin/env python3
"""Representative stratified random sample of Train papers for the leak-free Train-300 run.

The Train-300 run exists to DECIDE per-field rules away from Dev-100 (which stays the
final check). A decision set must look like the population it stands for, so this
script draws a stratified random sample:

  * strata = `bibtex_type` (article, techreport, book, ...), proportional allocation
    with largest-remainder rounding, so every document type keeps its Train share;
  * inside a stratum papers are drawn uniformly at random with a fixed seed - hard and
    easy papers are picked with their natural frequency, nothing is hand-picked;
  * the 50 papers of the earlier Train holdout are excluded, so that set stays an
    untouched second check.

Usage (from the repo root):
    .venv/bin/python scripts/make_train_sample.py --n 300 --seed 42 \
        --exclude-ids /path/to/holdout_ids.txt \
        --out outputs/trainval_300/trainval_ids.txt
The strata table and a population-vs-sample check of label statistics are printed and
written next to the ids file (trainval_sample_info.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import extract_field_set  # noqa: E402


def load_gold(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return out


def proportional_allocation(counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder rounding of the stratum shares to exactly n seats."""
    total = sum(counts.values())
    raw = {k: n * c / total for k, c in counts.items()}
    seats = {k: int(v) for k, v in raw.items()}
    left = n - sum(seats.values())
    for k, _ in sorted(raw.items(), key=lambda kv: -(kv[1] - int(kv[1])))[:left]:
        seats[k] += 1
    # never sample more papers than a stratum holds
    for k in seats:
        seats[k] = min(seats[k], counts[k])
    return seats


def label_stats(records: list[dict]) -> dict[str, float]:
    """A few label statistics that show whether the sample mirrors the population."""
    n = len(records)
    return {
        "share with any level": sum(1 for r in records if r.get("biodiversity_level")) / n,
        "share with >=2 levels": sum(1 for r in records if len(r.get("biodiversity_level") or []) >= 2) / n,
        "share with any taxa": sum(1 for r in records if r.get("taxa")) / n,
        "share with >=3 habitats/levels": sum(
            1 for r in records if len(r.get("habitat") or []) >= 3 or len(r.get("biodiversity_level") or []) >= 3) / n,
        "share with any ecosystem_type": sum(1 for r in records if r.get("ecosystem_type")) / n,
        "share with any service": sum(1 for r in records if r.get("ecosystem_service")) / n,
        "mean level labels": sum(len(r.get("biodiversity_level") or []) for r in records) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-ids", action="append", default=[], help="File(s) with paper ids to leave out")
    parser.add_argument("--out", default="outputs/trainval_300/trainval_ids.txt")
    args = parser.parse_args()

    import random

    gold = load_gold(REPO_ROOT / "data/gold/train.jsonl")
    excluded: set[str] = set()
    for path in args.exclude_ids:
        excluded |= {l.strip() for l in Path(path).read_text().splitlines() if l.strip()}
    pool = {z: r for z, r in gold.items() if z not in excluded}

    by_type: dict[str, list[str]] = defaultdict(list)
    for z, r in pool.items():
        by_type[str(r.get("bibtex_type") or "unknown").strip().lower()].append(z)
    seats = proportional_allocation({k: len(v) for k, v in by_type.items()}, args.n)
    rng = random.Random(args.seed)
    sample: list[str] = []
    for btype in sorted(by_type):
        ids = sorted(by_type[btype])
        sample += rng.sample(ids, seats[btype])
    sample = sorted(sample)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sample) + "\n", encoding="utf-8")

    pop = list(pool.values())
    picked = [gold[z] for z in sample]
    lines = [f"# Train sample (n={len(sample)}, seed={args.seed})\n",
             f"Population: {len(pool)} Train papers ({len(excluded)} excluded: earlier holdout).\n",
             "| bibtex_type | population | share | sample | share |", "|---|---:|---:|---:|---:|"]
    for btype in sorted(by_type):
        lines.append(f"| {btype} | {len(by_type[btype])} | {len(by_type[btype]) / len(pool):.3f} | "
                     f"{seats[btype]} | {seats[btype] / len(sample):.3f} |")
    lines += ["", "| label statistic | population | sample |", "|---|---:|---:|"]
    p_stats, s_stats = label_stats(pop), label_stats(picked)
    for k in p_stats:
        lines.append(f"| {k} | {p_stats[k]:.3f} | {s_stats[k]:.3f} |")
    info = out.parent / "trainval_sample_info.md"
    info.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out} and {info}")


if __name__ == "__main__":
    main()
