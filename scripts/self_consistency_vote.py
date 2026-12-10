#!/usr/bin/env python3
"""
EXECUTIVE SUMMARY: Self-consistency majority vote (3 LLM samples -> one label set)
==================================================================================
Concept & Goal:
    The Phase-9 flagship is a fusion of a 1-call DeepSeek-4.1 prediction (the LLM
    component) with 16 offline encoders and a meta-stacker. This script implements the
    inference-time self-consistency step of the night experiment: the SAME LLM pipeline
    is run three times with different decoding seeds (42/43/44) and a positive
    temperature, and every label that appears in at least `--min-votes` of the three
    samples is kept (majority vote >= 2/3). The voted label sets then replace the
    corresponding fields of a base prediction set (flagship or g10_7 fusion) and are
    scored on Dev-100 with the official evaluator.

How It Works:
    1. Reads N prediction JSONL files (one per seed run; the seed is taken from the run
       directory name when it matches `*_sc<seed>`); all must cover the same paper ids.
    2. For every paper and every voted field (default: habitat, biodiversity_level - the
       two label-set C1 fields, and optionally taxa.species_group) it counts how often
       each value occurs across samples and keeps values with count >= min_votes.
    3. Agreement diagnostics: mean pairwise Jaccard per field and the share of labels
       that are unanimous (3/3) vs majority (2/3) vs singleton (1/3, dropped).
    4. Variants scored on Dev-100: the base predictions, base with voted fields, and the
       pure voted prediction set (reference). The `taxa.scientific_name = "-"` collective
       convention is applied to the flagship variant before scoring (built-in import).
    5. Artifacts (outputs/selfconsistency/ by default): metrics JSON, ASCII report,
       voted predictions JSONL (+ CodaBench zip), per-paper correctness JSONL.

Results: written by the run into self_consistency_report.txt -- this docstring therefore
does not duplicate numbers.

Usage (normally invoked by scripts/night_selfconsistency.sh):
    .venv/bin/python scripts/self_consistency_vote.py \
        --runs outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_sc42 \
               outputs/architectures/..._sc43 outputs/architectures/..._sc44 \
        --base-predictions outputs/architectures/ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm/..._predictions.jsonl \
        --base-predictions-label flagship \
        --base-predictions outputs/codabench_submissions/g10_7_fusion_dash.jsonl \
        --base-predictions-label fusion
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import (  # noqa: E402
    C1_FIELDS,
    C2B_EXTRA_FIELDS,
    evaluate_predictions,
    extract_field_set,
    load_jsonl_by_id,
    save_submission_zip,
)
from scripts.postprocess_dash_convention import (  # noqa: E402
    apply_dash_convention_to_predictions,
)

VOTE_FIELDS_DEFAULT = "habitat,biodiversity_level"
SEED_RE = re.compile(r"_sc(\d+)$")


def load_run(run_path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    """Loads one seed run: accepts a run directory or a *_predictions.jsonl / zip path.

    Returns (predictions keyed by paper id, human-readable run label with seed).
    """
    if run_path.is_dir():
        preds = sorted(run_path.glob("*_predictions.jsonl"))
        ckpt = sorted(run_path.glob("*_checkpoint.jsonl"))
        path = preds[0] if preds else (ckpt[0] if ckpt else None)
    else:
        path = run_path
    if path is None or not path.exists():
        raise SystemExit(f"No predictions found under {run_path}")
    seed = SEED_RE.search(path.parent.name) or SEED_RE.search(path.name)
    label = f"{path.parent.name}/{'seed=' + seed.group(1) if seed else 'unknown-seed'}"
    return load_jsonl_by_id(path), label


def majority_vote(values_per_run: list[list[str]], min_votes: int) -> tuple[list[str], Counter[str]]:
    """Keeps labels occurring in >= min_votes samples; returns (labels, vote_counts)."""
    counts: Counter[str] = Counter()
    for values in values_per_run:
        counts.update(set(values))
    return sorted(v for v, c in counts.items() if c >= min_votes), counts


def jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def vote_predictions(
    runs: list[dict[str, dict[str, Any]]], fields: list[str], min_votes: int
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Builds the voted prediction set and agreement diagnostics.

    Only the voted fields are filled with the vote result; every other field is taken
    from the first run (all runs share the same pipeline, so they are near-identical
    outside the sampled fields).
    """
    paper_ids = sorted(set(runs[0]))
    for i, run in enumerate(runs[1:], 1):
        if set(run) != set(runs[0]):
            raise SystemExit(f"Run {i} covers different paper ids than run 0")

    voted: dict[str, dict[str, Any]] = {z: json.loads(json.dumps(runs[0][z])) for z in paper_ids}
    diagnostics: dict[str, Any] = {
        "n_runs": len(runs),
        "fields": fields,
        "min_votes": min_votes,
        "per_field": {},
        "per_paper": {},
    }
    for field in fields:
        unanimous = majority = singleton = 0
        jac: list[float] = []
        for z in paper_ids:
            sets = [set(run[z].get(field) or []) for run in runs]
            labels, counts = majority_vote(sets, min_votes)
            voted[z][field] = labels
            for c in counts.values():
                if c == len(runs):
                    unanimous += 1
                elif c >= min_votes:
                    majority += 1
                else:
                    singleton += 1
            for a, b in combinations(sets, 2):
                jac.append(jaccard(a, b))
        diagnostics["per_field"][field] = {
            "labels_unanimous": unanimous,
            "labels_majority": majority,
            "labels_singleton_dropped": singleton,
            "mean_pairwise_jaccard": round(sum(jac) / len(jac), 4) if jac else None,
        }
    return voted, diagnostics


def summarize(preds: dict[str, dict[str, Any]], gold: dict[str, dict[str, Any]], dev_ids: set[str]) -> dict[str, Any]:
    """Condenses the official evaluator output to headline + per-field metrics."""
    full = evaluate_predictions(gold, preds, filter_ids=dev_ids)
    fields = full["fields"]
    return {
        "c1_macro_f1": full["c1_macro_f1"],
        "c2b_macro_f1": full["c2b_macro_f1"],
        "micro_f1": full["micro_f1"],
        "fields": {f: fields[f] for f in C1_FIELDS + C2B_EXTRA_FIELDS},
    }


def per_paper_record(preds: dict[str, dict[str, Any]], gold: dict[str, dict[str, Any]], dev_ids: list[str],
                     label: str) -> list[dict[str, Any]]:
    """Per-paper per-field exact-match correctness (AGENTS.md section 3.5)."""
    free_text = {"taxa.scientific_name", "taxa.german_name"}
    rows = []
    for zid in dev_ids:
        row: dict[str, Any] = {"zotitem_ptr_id": zid, "pipeline_phase": f"selfconsistency_vote+{label}"}
        for f in C1_FIELDS + C2B_EXTRA_FIELDS:
            g = extract_field_set(gold.get(zid, {}), f)
            p = extract_field_set(preds.get(zid, {}), f)
            row[f] = {"correct": g == p, "free_text": f in free_text,
                      "gold_n": len(g), "pred_n": len(p), "tp": len(g & p), "fp": len(p - g), "fn": len(g - p)}
        rows.append(row)
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Majority-vote self-consistency over N LLM runs.")
    parser.add_argument("--runs", nargs="+", required=True, help="Seed run directories or JSONL files.")
    parser.add_argument("--fields", default=VOTE_FIELDS_DEFAULT, help="Comma-separated label-set fields to vote.")
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--base-predictions", action="append", default=[],
                        help="Base prediction JSONL to substitute the voted fields into (repeatable).")
    parser.add_argument("--base-predictions-label", action="append", default=[],
                        help="Label per --base-predictions entry (same order).")
    parser.add_argument("--apply-dash-convention", action="store_true",
                        help="Apply the gold '-' collective placeholder to the substituted sets.")
    parser.add_argument("--output-dir", default="outputs/selfconsistency")
    parser.add_argument("--save-zip", action="store_true", help="Also write a CodaBench zip for the best variant.")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [f.strip() for f in args.fields.split(",") if f.strip()]

    dev = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    dev_set = set(dev_ids)

    print(f"[1/4] Loading {len(args.runs)} seed runs ...", flush=True)
    runs, labels = [], []
    for path in args.runs:
        preds, label = load_run(REPO_ROOT / path if not Path(path).is_absolute() else Path(path))
        runs.append(preds)
        labels.append(label)
        print(f"    {label}: {len(preds)} papers")

    print("[2/4] Majority vote ...", flush=True)
    voted, diagnostics = vote_predictions(runs, fields, args.min_votes)
    for f, d in diagnostics["per_field"].items():
        print(f"    {f}: unanimous={d['labels_unanimous']} majority={d['labels_majority']} "
              f"dropped={d['labels_singleton_dropped']} jaccard={d['mean_pairwise_jaccard']}")

    print("[3/4] Evaluating base vs voted ...", flush=True)
    variants: dict[str, dict[str, Any]] = {"voted-only": summarize(voted, dev, dev_set)}
    substituted: dict[str, dict[str, dict[str, Any]]] = {}
    base_labels = args.base_predictions_label or [f"base{i}" for i in range(len(args.base_predictions))]
    for path, label in zip(args.base_predictions, base_labels):
        base_path = REPO_ROOT / path if not Path(path).is_absolute() else Path(path)
        if not base_path.exists():
            print(f"    [skip] base not found: {base_path}")
            continue
        base = load_jsonl_by_id(base_path)
        variants[f"{label} (base)"] = summarize(base, dev, dev_set)
        merged = {z: json.loads(json.dumps(base.get(z, {}))) for z in dev_ids}
        for z in dev_ids:
            for f in fields:
                merged[z][f] = list(voted[z].get(f) or [])
        if args.apply_dash_convention:
            merged, _counts = apply_dash_convention_to_predictions(merged)
        variants[f"{label} + voted"] = summarize(merged, dev, dev_set)
        substituted[label] = merged

    print("[4/4] Writing artifacts ...", flush=True)
    write_jsonl(list(voted.values()), out_dir / "selfconsistency_voted_predictions.jsonl")
    for label, preds in substituted.items():
        write_jsonl(list(preds.values()), out_dir / f"selfconsistency_{label}_voted_predictions.jsonl")
        write_jsonl(per_paper_record(preds, dev, dev_ids, label), out_dir / f"selfconsistency_{label}_per_paper.jsonl")
        if args.save_zip:
            save_submission_zip(preds, out_dir / f"selfconsistency_{label}_submission.zip")
            break  # one zip (the first base) is enough for upload

    metrics = {
        "experiment": "self_consistency_vote",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runs": labels,
        "n_runs": len(runs),
        "fields": fields,
        "min_votes": args.min_votes,
        "agreement": diagnostics,
        "variants": variants,
    }
    (out_dir / "self_consistency_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), "utf-8")

    lines = [
        "=" * 104,
        " SELF-CONSISTENCY MAJORITY VOTE — Dev-100",
        "=" * 104,
        f" runs      : {len(runs)} (" + ", ".join(labels) + ")",
        f" vote      : fields={fields} min_votes={args.min_votes}/{len(runs)}",
    ]
    for f, d in diagnostics["per_field"].items():
        lines.append(f"   {f:<20} unanimous={d['labels_unanimous']:>4} majority={d['labels_majority']:>4} "
                     f"dropped={d['labels_singleton_dropped']:>4} meanJaccard={d['mean_pairwise_jaccard']}")
    lines += ["", f" {'variant':<30} | {'C1':>6} | {'C1+C2b':>7} | {'Micro':>5} | {'habF1':>6} | {'lvlF1':>6}",
              "-" * 104]
    for name, m in variants.items():
        lines.append(f" {name:<30} | {m['c1_macro_f1']:.4f} | {m['c2b_macro_f1']:.4f} | {m['micro_f1']:.4f} | "
                     f"{m['fields']['habitat']['f1']:.4f} | {m['fields']['biodiversity_level']['f1']:.4f}")
    (out_dir / "self_consistency_report.txt").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))
    print(f"\nArtifacts -> {out_dir}")


if __name__ == "__main__":
    main()
