#!/usr/bin/env python3
"""
EXECUTIVE SUMMARY
=================
Concept & Goal:
    The Dev/Gold annotations use a collective placeholder: a `taxa` entry that
    has no scientific name (only a German name, a species group, or a
    collective marker) is annotated with `scientific_name = "-"`. Our LLM
    predictions leave that field null, so every such gold "-" counts as a
    false negative in `taxa.scientific_name` (16 gold entries on Dev-100,
    see outputs/failure_analysis_best_pipeline.md). This script implements the
    convention deterministically and offline (0 LLM calls): it sets
    `scientific_name = "-"` on exactly those prediction entries that have a
    German name / species group / collective term but no scientific name.

How It Works:
    1. `apply_dash_convention(record, mode=...)` — reusable, in-place-safe
       function: deep-copies the record, then walks its `taxa` entries.
       Two strictness modes:
         - "collective" (default): only entries flagged `collective_term: true`
           receive "-". This is exactly what the gold annotations do — all 16
           gold "-" entries on Dev-100 are collective entries with a
           `species_group` and a German name, none of them carry a Latin name.
         - "identity": every entry that has at least one identifying field
           (german_name / species_group / collective_term) and no scientific
           name receives "-". Broader, matches the original experiment spec.
       Completely empty entries are never touched in either mode.
    2. CLI reads a predictions file (a plain `*_predictions.jsonl` or a
       CodaBench submission ZIP containing `predictions.jsonl`), applies the
       convention, writes the corrected JSONL and a CodaBench-ready ZIP
       (with real newline-separated JSONL at the archive root), and
       rescores every variant with the official evaluator on the fixed
       Dev-100 split (C1 Macro-F1, C1+C2b Macro-F1, Micro-F1, sci P/R/F1).

Results on Dev Set (measured by this script, 2026-12-10):
    Phase-9 flagship (ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm):
      without dash   C2b 0.5518 / micro 0.5533 / sci 0.3688
      identity mode  C2b 0.5539 / micro 0.5551 / sci 0.3882  (+0.0194 sci)
      collective     C2b 0.5533 / micro 0.5544 / sci 0.3821  (+0.0133 sci)
    Entry-level fusion (g10_2 = flagship + N5-ger names + Qwen services):
      without dash   C2b 0.5788 / micro 0.5529 / sci 0.3817
      identity mode  C2b 0.5792 / micro 0.5505 / sci 0.3852
      collective     C2b 0.5801 / micro 0.5538 / sci 0.3928  (adopted for g10_7)
    Why the fusion prefers the tighter rule: the fusion already adds many
    minimal name-only entries (no species_group, no collective flag); the
    broad rule stamps "-" on all of them and buys 26 extra FP, while the
    collective rule only stamps entries that gold treats as collectives.
    Verdict: adopt. Deterministic, 0 LLM calls, no C1 change (habitat and the
    other C1 fields are untouched by construction).

Usage:
    # Rebuild the fusion submission with the dash convention + measure it
    python scripts/postprocess_dash_convention.py \
        --input-zip outputs/codabench_submissions/g10_2_flagship_names_services_fusion.zip \
        --output-dir outputs/codabench_submissions \
        --zip-name g10_7_fusion_dash \
        --measure --label fusion
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions  # noqa: E402

DEFAULT_GOLD = REPO_ROOT / "data/gold/dev.jsonl"
DEFAULT_DEV_IDS = REPO_ROOT / "data/gold/dev_100_ids.txt"
DASH = "-"
# Strictness modes for the placeholder rule (see the module docstring).
DASH_MODE_COLLECTIVE = "collective"
DASH_MODE_IDENTITY = "identity"
DASH_MODES = (DASH_MODE_COLLECTIVE, DASH_MODE_IDENTITY)

# Fields whose presence marks a taxa entry as a *named* entry (not a blank stub).
_NAME_BEARING_FIELDS = ("german_name", "species_group", "collective_term")


def _is_empty(value: Any) -> bool:
    """True for None, empty/whitespace strings, and False-like collective flags."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return False


def _qualifies(taxon: dict[str, Any], mode: str) -> bool:
    """Decides whether a nameless taxa entry should receive the "-" placeholder."""
    if mode == DASH_MODE_COLLECTIVE:
        # Gold-faithful rule: only explicit collective entries become "-".
        return bool(taxon.get("collective_term"))
    if mode == DASH_MODE_IDENTITY:
        # Broader rule: any entry that identifies *something* becomes "-".
        return any(not _is_empty(taxon.get(f)) for f in _NAME_BEARING_FIELDS)
    raise ValueError(f"unknown dash mode: {mode!r} (expected one of {DASH_MODES})")


def apply_dash_convention(
    record: dict[str, Any], mode: str = DASH_MODE_COLLECTIVE
) -> tuple[dict[str, Any], int]:
    """Returns (record_with_dash_convention, number_of_entries_annotated).

    The input record is never mutated: a deep copy is returned so the function
    is safe to reuse in any pipeline stage. Entries that already carry a
    scientific name are always left untouched. In "collective" mode only
    entries flagged `collective_term: true` are annotated (matching what the
    gold annotations do); in "identity" mode any entry with a German name,
    species group, or collective flag qualifies. Blank stubs never qualify, so
    we never invent a placeholder out of nothing.
    """
    new_record = copy.deepcopy(record)
    taxa = new_record.get("taxa")
    if not taxa or not isinstance(taxa, list):
        return new_record, 0

    annotated = 0
    for taxon in taxa:
        if not isinstance(taxon, dict):
            continue
        if not _is_empty(taxon.get("scientific_name")):
            continue  # already has a name: never touch it
        if not _qualifies(taxon, mode):
            continue
        taxon["scientific_name"] = DASH
        annotated += 1
    return new_record, annotated


def apply_dash_convention_to_predictions(
    predictions: dict[str, dict[str, Any]], mode: str = DASH_MODE_COLLECTIVE
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Applies the convention to every paper; returns (predictions, annotated counts)."""
    out: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {}
    for zid, record in predictions.items():
        fixed, n = apply_dash_convention(record, mode=mode)
        out[zid] = fixed
        counts[zid] = n
    return out, counts


# ---------------------------------------------------------------------------
# I/O helpers (JSONL and CodaBench ZIP, including the historical literal-\n bug)
# ---------------------------------------------------------------------------
def read_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """Loads predictions from a `*_predictions.jsonl` file or a submission ZIP.

    Some older group-10 ZIPs were written with a literal two-character "\\n"
    separator instead of a real newline. We accept both encodings so the
    script can consume those archives unchanged.
    """
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            text = zf.read("predictions.jsonl").decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")

    records: dict[str, dict[str, Any]] = {}
    for raw_line in re.split(r"(?:\\n|\r?\n)", text):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        records[obj["zotitem_ptr_id"]] = obj
    return records


def write_predictions_jsonl(predictions: dict[str, dict[str, Any]], path: Path) -> None:
    """Writes one JSON object per line (real newlines), sorted by paper id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for zid in sorted(predictions):
            fh.write(json.dumps(predictions[zid], ensure_ascii=False) + "\n")


def write_submission_zip(predictions: dict[str, dict[str, Any]], zip_path: Path) -> None:
    """Builds the CodaBench archive with `predictions.jsonl` at the archive root."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = zip_path.with_suffix(".jsonl.tmp")
    write_predictions_jsonl(predictions, tmp_jsonl)
    try:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(tmp_jsonl, arcname="predictions.jsonl")
    finally:
        tmp_jsonl.unlink(missing_ok=True)


def load_gold_records(gold_path: Path, dev_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Loads only the gold records of the fixed Dev-100 evaluation split."""
    gold: dict[str, dict[str, Any]] = {}
    with open(gold_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj["zotitem_ptr_id"] in dev_ids:
                gold[obj["zotitem_ptr_id"]] = obj
    return gold


def _summarize(
    predictions: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, Any]],
    dev_ids: set[str],
) -> dict[str, Any]:
    """Condenses the official evaluator output to the headline metrics."""
    full = evaluate_predictions(gold, predictions, filter_ids=dev_ids)
    sci = full["fields"]["taxa.scientific_name"]
    ger = full["fields"]["taxa.german_name"]
    return {
        "c1_macro_f1": full["c1_macro_f1"],
        "c2b_macro_f1": full["c2b_macro_f1"],
        "micro_f1": full["micro_f1"],
        "sci_f1": sci["f1"],
        "sci_precision": sci["precision"],
        "sci_recall": sci["recall"],
        "sci_tp": sci["tp"],
        "sci_fp": sci["fp"],
        "sci_fn": sci["fn"],
        "ger_f1": ger["f1"],
        "num_evaluated_papers": full["num_papers"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the gold '-' collective placeholder convention to taxa entries."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-jsonl", type=Path, help="Predictions JSONL to fix.")
    source.add_argument("--input-zip", type=Path, help="Submission ZIP to fix.")
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Where to write the corrected JSONL (default: <zip-name>.jsonl in --output-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs/codabench_submissions",
        help="Directory for the corrected JSONL/ZIP and the measurement artifacts.",
    )
    parser.add_argument(
        "--zip-name",
        default=None,
        help="Base name of the new submission ZIP (default: '<input stem>_dash').",
    )
    parser.add_argument(
        "--measure",
        action="store_true",
        help="Rescore with/without the convention on Dev-100 (official evaluator).",
    )
    parser.add_argument(
        "--mode",
        choices=DASH_MODES,
        default=DASH_MODE_COLLECTIVE,
        help="Placeholder rule: 'collective' (gold-faithful, default) or 'identity' (broader).",
    )
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS)
    parser.add_argument("--label", default=None, help="Label used in the report header.")
    args = parser.parse_args()

    input_path = args.input_zip or args.input_jsonl
    base_name = args.zip_name or f"{input_path.stem}_dash"
    label = args.label or base_name

    predictions = read_predictions(input_path)
    fixed, counts = apply_dash_convention_to_predictions(predictions, mode=args.mode)
    n_entries = sum(counts.values())
    n_papers = sum(1 for v in counts.values() if v)

    output_jsonl = args.output_jsonl or (args.output_dir / f"{base_name}.jsonl")
    write_predictions_jsonl(fixed, output_jsonl)
    zip_path = args.output_dir / f"{base_name}.zip"
    write_submission_zip(fixed, zip_path)

    lines = [
        "=" * 92,
        f" DASH CONVENTION (sci='-') — {label}",
        "=" * 92,
        f" input     : {input_path}",
        f" mode      : {args.mode}",
        f" papers    : {len(predictions)}",
        f" annotated : {n_entries} taxa entries across {n_papers} papers",
        f" jsonl out : {output_jsonl}",
        f" zip out   : {zip_path}",
    ]

    results: dict[str, Any] = {
        "experiment": "postprocess_dash_convention",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "mode": args.mode,
        "input": str(input_path),
        "output_jsonl": str(output_jsonl),
        "output_zip": str(zip_path),
        "num_papers": len(predictions),
        "annotated_entries": n_entries,
        "annotated_papers": n_papers,
        "per_paper_annotated": {k: v for k, v in sorted(counts.items()) if v},
    }

    if args.measure:
        dev_ids = {l.strip() for l in args.dev_ids.read_text(encoding="utf-8").splitlines() if l.strip()}
        gold = load_gold_records(args.gold, dev_ids)
        # Baseline plus every rule variant, so the mode decision is auditable.
        variants: dict[str, tuple[dict[str, dict[str, Any]], dict[str, Any]]] = {
            "without dash": (predictions, _summarize(predictions, gold, dev_ids)),
        }
        for mode in DASH_MODES:
            mode_preds, _ = apply_dash_convention_to_predictions(predictions, mode=mode)
            variants[f"dash ({mode})"] = (mode_preds, _summarize(mode_preds, gold, dev_ids))

        base = variants["without dash"][1]
        lines += [
            "",
            f" {'variant':<20} | {'C1':>7} | {'C1+C2b':>7} | {'Micro':>7} | {'sci F1':>7} | "
            f"{'sci P':>7} | {'sci R':>7} | {'sci tp/fp/fn':>13}",
            "-" * 100,
        ]
        for name, (_, m) in variants.items():
            lines.append(
                f" {name:<20} | {m['c1_macro_f1']:>7.4f} | {m['c2b_macro_f1']:>7.4f} | "
                f"{m['micro_f1']:>7.4f} | {m['sci_f1']:>7.4f} | {m['sci_precision']:>7.4f} | "
                f"{m['sci_recall']:>7.4f} | {m['sci_tp']:>4d}/{m['sci_fp']:<4d}/{m['sci_fn']:<4d}"
            )
        adopted = variants[f"dash ({args.mode})"][1]
        lines += [
            "-" * 100,
            f" adopted = dash ({args.mode}): C1+C2b {adopted['c2b_macro_f1'] - base['c2b_macro_f1']:+.4f}, "
            f"Micro {adopted['micro_f1'] - base['micro_f1']:+.4f}, "
            f"sci {adopted['sci_f1'] - base['sci_f1']:+.4f} vs the same predictions without the convention",
        ]
        results["metrics"] = {name: m for name, (_, m) in variants.items()}

    report = "\n".join(lines) + "\n"
    print(report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / f"{base_name}_results.json"
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output_dir / f"{base_name}_report.txt").write_text(report, encoding="utf-8")
    print(f"[dash] wrote {zip_path.name} and {results_path.name}")


if __name__ == "__main__":
    main()
