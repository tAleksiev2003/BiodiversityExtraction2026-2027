
#!/usr/bin/env python3
"""Compare five prediction ZIPs and a baseline using the project evaluator."""

import argparse
import io
import json
import statistics
import zipfile
from pathlib import Path
from typing import Any


# Exact field definitions from the supplied evaluator
C1_FIELDS = [
    "habitat",
    "biodiversity_level",
    "ecosystem_type.category",
    "ecosystem_type.term",
    "taxa.species_group",
]

C2B_EXTRA_FIELDS = [
    "taxa.scientific_name",
    "taxa.german_name",
    "ecosystem_service.category",
    "ecosystem_service.term",
]

ALL_EVAL_FIELDS = C1_FIELDS + C2B_EXTRA_FIELDS


def extract_field_set(record: dict[str, Any], field_path: str) -> set[str]:
    """Extract unique non-empty values, including nested list-of-dict fields."""

    if "." not in field_path:
        value = record.get(field_path)

        if not value:
            return set()

        if isinstance(value, list):
            return {
                str(v).strip()
                for v in value
                if v is not None and str(v).strip()
            }

        return {str(value).strip()} if str(value).strip() else set()

    parent, child = field_path.split(".", 1)
    items = record.get(parent)

    if not isinstance(items, list):
        return set()

    return {
        str(item[child]).strip()
        for item in items
        if isinstance(item, dict)
        and item.get(child) is not None
        and str(item[child]).strip()
    }


def load_jsonl(stream) -> dict[str, dict[str, Any]]:
    """Load JSONL records indexed by zotitem_ptr_id."""

    records = {}

    for line_number, line in enumerate(stream, start=1):
        if not line.strip():
            continue

        record = json.loads(line)

        if "zotitem_ptr_id" not in record:
            raise ValueError(
                f"Record on line {line_number} has no zotitem_ptr_id."
            )

        records[str(record["zotitem_ptr_id"])] = record

    return records


def load_jsonl_file(path: Path):
    with path.open("r", encoding="utf-8-sig") as f:
        return load_jsonl(f)


def load_prediction_zip(path: Path):
    """Read predictions.jsonl from a ZIP, including nested directories."""

    with zipfile.ZipFile(path, "r") as archive:
        candidates = [
            name for name in archive.namelist()
            if Path(name).name.lower() == "predictions.jsonl"
        ]

        if not candidates:
            raise ValueError(
                f"No predictions.jsonl found inside {path}"
            )

        if len(candidates) > 1:
            raise ValueError(
                f"Multiple predictions.jsonl files found in {path}: "
                f"{candidates}"
            )

        with archive.open(candidates[0]) as raw:
            text_stream = io.TextIOWrapper(raw, encoding="utf-8-sig")
            return load_jsonl(text_stream)


def load_predictions(path: Path):
    """Accept either a JSONL prediction file or a ZIP archive."""

    if path.suffix.lower() == ".zip":
        return load_prediction_zip(path)

    return load_jsonl_file(path)


def evaluate_predictions(
    gold_records: dict[str, dict[str, Any]],
    pred_records: dict[str, dict[str, Any]],
    filter_ids: set[str] | None = None,
):
    """Same corpus-level set-based evaluation as the supplied evaluator."""

    eval_ids = sorted(
        filter_ids if filter_ids is not None else gold_records.keys()
    )

    counts = {
        field: {"tp": 0, "fp": 0, "fn": 0}
        for field in ALL_EVAL_FIELDS
    }

    for paper_id in eval_ids:
        gold = gold_records.get(paper_id, {})
        pred = pred_records.get(paper_id, {})

        for field in ALL_EVAL_FIELDS:
            gold_set = extract_field_set(gold, field)
            pred_set = extract_field_set(pred, field)

            counts[field]["tp"] += len(gold_set & pred_set)
            counts[field]["fp"] += len(pred_set - gold_set)
            counts[field]["fn"] += len(gold_set - pred_set)

    field_metrics = {}

    for field, c in counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        field_metrics[field] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    c1_macro = sum(
        field_metrics[f]["f1"] for f in C1_FIELDS
    ) / len(C1_FIELDS)

    c2b_macro = sum(
        field_metrics[f]["f1"] for f in ALL_EVAL_FIELDS
    ) / len(ALL_EVAL_FIELDS)

    total_tp = sum(counts[f]["tp"] for f in ALL_EVAL_FIELDS)
    total_fp = sum(counts[f]["fp"] for f in ALL_EVAL_FIELDS)
    total_fn = sum(counts[f]["fn"] for f in ALL_EVAL_FIELDS)

    micro_p = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0
    micro_r = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0

    micro_f1 = (
        2 * micro_p * micro_r / (micro_p + micro_r)
        if micro_p + micro_r else 0
    )

    return {
        "num_papers": len(eval_ids),
        "c1_macro_f1": round(c1_macro, 4),
        "c2b_macro_f1": round(c2b_macro, 4),
        "micro_f1": round(micro_f1, 4),
        "fields": field_metrics,
    }


def mean_metric(results, key):
    values = [r[key] for r in results]
    return {
        "mean": round(statistics.mean(values), 4),
        "std": round(statistics.pstdev(values), 4),
        "values": values,
    }


def aggregate_runs(results):
    """Calculate mean and population standard deviation across runs."""

    aggregated = {
        "num_runs": len(results),
        "c1_macro_f1": mean_metric(results, "c1_macro_f1"),
        "c2b_macro_f1": mean_metric(results, "c2b_macro_f1"),
        "micro_f1": mean_metric(results, "micro_f1"),
        "fields": {},
    }

    for field in ALL_EVAL_FIELDS:
        aggregated["fields"][field] = {}

        for metric in ("precision", "recall", "f1"):
            values = [r["fields"][field][metric] for r in results]
            aggregated["fields"][field][metric] = {
                "mean": round(statistics.mean(values), 4),
                "std": round(statistics.pstdev(values), 4),
            }

    return aggregated


def print_result(name, result):
    print(f"\n{'=' * 76}")
    print(name)
    print(f"{'=' * 76}")
    print(f"Evaluated papers:       {result['num_papers']}")
    print(f"C1 Macro-F1:            {result['c1_macro_f1']:.4f}")
    print(f"C1+C2b Macro-F1:        {result['c2b_macro_f1']:.4f}")
    print(f"C1+C2b Micro-F1:        {result['micro_f1']:.4f}")
    print("-" * 76)
    print(
        f"{'Field':<30} {'Precision':>10} "
        f"{'Recall':>10} {'F1':>10}"
    )
    print("-" * 76)

    for field in ALL_EVAL_FIELDS:
        m = result["fields"][field]
        print(
            f"{field:<30} "
            f"{m['precision']:>10.4f} "
            f"{m['recall']:>10.4f} "
            f"{m['f1']:>10.4f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Compare prediction ZIPs using the official-style evaluator."
    )

    parser.add_argument(
        "--references", "--gold",
        dest="references",
        required=True,
        help="Gold-standard JSONL file.",
    )

    parser.add_argument(
        "--zip",
        nargs=5,
        required=True,
        help="Exactly five prediction ZIP files.",
    )

    parser.add_argument(
        "--baseline",
        required=True,
        help="Baseline predictions JSONL or ZIP file.",
    )

    parser.add_argument(
        "--ids-file",
        default="data/gold/dev_100_ids.txt",
        help="Optional file containing the valid evaluation paper IDs.",
    )

    parser.add_argument(
        "--task",
        choices=["all", "c1", "c2b"],
        default="all",
        help="Task used to select the best and worst run.",
    )

    parser.add_argument(
        "--output",
        default="outputs/fulltext_score_analysis.json",
        help="Output JSON report.",
    )

    args = parser.parse_args()

    gold_path = Path(args.references)
    gold = load_jsonl_file(gold_path)

    # Use the official Dev ID filter when the file exists.
    ids_path = Path(args.ids_file)

    if ids_path.exists():
        filter_ids = {
            line.strip()
            for line in ids_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        }
        print(f"Using {len(filter_ids)} IDs from {ids_path}")
    else:
        filter_ids = set(gold.keys())
        print(
            f"WARNING: ID file not found: {ids_path}. "
            f"Using all {len(filter_ids)} gold records."
        )

    if not filter_ids.issubset(gold.keys()):
        missing = filter_ids - gold.keys()
        raise ValueError(
            f"{len(missing)} IDs in the ID file are missing from the gold data."
        )

    # Evaluate the five prediction archives.
    run_results = []

    for zip_name in args.zip:
        path = Path(zip_name)

        if not path.exists():
            raise FileNotFoundError(f"Prediction ZIP not found: {path}")

        predictions = load_prediction_zip(path)

        result = evaluate_predictions(
            gold, predictions, filter_ids
        )

        run_results.append({
            "name": path.name,
            "path": str(path),
            "metrics": result,
        })

        print_result(path.name, result)

    # Calculate mean and standard deviation across the five runs.
    raw_results = [r["metrics"] for r in run_results]
    average_results = aggregate_runs(raw_results)

    print(f"\n{'=' * 76}")
    print("AVERAGE RESULTS ACROSS FIVE RUNS")
    print(f"{'=' * 76}")

    for key in ("c1_macro_f1", "c2b_macro_f1", "micro_f1"):
        m = average_results[key]
        print(f"{key}: {m['mean']:.4f} ± {m['std']:.4f}")

    # Evaluate the baseline, accepting either JSONL or ZIP.
    baseline_path = Path(args.baseline)

    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Baseline file not found: {baseline_path}"
        )

    baseline_predictions = load_predictions(baseline_path)

    baseline_result = evaluate_predictions(
        gold, baseline_predictions, filter_ids
    )

    print_result("BASELINE: " + baseline_path.name, baseline_result)

    # Select the ranking metric.
    ranking_key = {
        "all": "c1_macro_f1",
        "c1": "c1_macro_f1",
        "c2b": "c2b_macro_f1",
    }[args.task]

    best = max(
        run_results,
        key=lambda r: r["metrics"][ranking_key],
    )

    worst = min(
        run_results,
        key=lambda r: r["metrics"][ranking_key],
    )

    output = {
        "evaluator": "ANLP Task C official-style set-based evaluator",
        "references": str(gold_path),
        "ids_file": str(ids_path) if ids_path.exists() else None,
        "num_evaluated_papers": len(filter_ids),
        "task": args.task,
        "ranking_metric": ranking_key,
        "individual_runs": run_results,
        "average_across_runs": average_results,
        "best_run": {
            "name": best["name"],
            "score": best["metrics"][ranking_key],
        },
        "worst_run": {
            "name": worst["name"],
            "score": worst["metrics"][ranking_key],
        },
        "baseline": {
            "name": baseline_path.name,
            "path": str(baseline_path),
            "metrics": baseline_result,
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"\nBest run:  {best['name']} ({best['metrics'][ranking_key]:.4f})")
    print(f"Worst run: {worst['name']} ({worst['metrics'][ranking_key]:.4f})")
    print(f"Baseline:  {baseline_result[ranking_key]:.4f}")
    print(f"\nFull results saved to: {output_path}")


if __name__ == "__main__":
    main()
