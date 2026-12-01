#!/usr/bin/env python3
"""
EXECUTIVE SUMMARY
=================
Concept & Goal:
    Post-hoc name normalizer experiment for Subtask C2b taxa fields
    (`taxa.scientific_name`, `taxa.german_name`). Our LLM pipelines lose F1
    through FORMAT SCATTER rather than wrong names: trailing author suffixes
    ("Bupleurum rotundifolium L." vs. "Bupleurum rotundifolium"), German
    plural/form variants ("Seehund" vs. "Seehunde", "Rädertiere" vs.
    "Rädertierchen"), and hyphenation variants of compounds ("Wald-Kiefer" vs.
    "Waldkiefer", "Stiel-Eiche" vs. "Stieleiche"). This script tests whether a
    pure post-processing pass over EXISTING predictions recovers those points.
    Zero API calls, fully offline, runs in seconds on CPU.

How It Works:
    1. Build a canonical glossary from `data/gold/train.jsonl`: all
       (scientific_name, german_name) pairs plus the individual field value
       sets (948 sci / 995 german surface forms). Comparison is normalized
       (lowercase, whitespace-collapsed).
    2. Load an existing predictions JSONL and apply four normalization rules,
       each measured INDIVIDUALLY against the untouched baseline:
         - N1 (sci): truncate a trailing author suffix ("L.", "Lam.", "Borkh.",
           "(L.)") from a scientific name. Accepted only if the truncated form
           exists in the train glossary.
         - N2 (ger): fuzzy-map German name variants onto their glossary form
           (difflib SequenceMatcher ratio >= 0.85). Skipped if the value is
           already a glossary entry; skipped if the best match is ambiguous
           (two distinct glossary forms tie at the top ratio).
         - N3 (sci+ger): hyphen/compound variants ("Rot-Buche" <-> "Rotbuche")
           via hyphen-and-space-collapsed comparison against the glossary.
           Only fires when exactly one unique glossary surface form matches.
         - N4: combined N1 + N2 + N3.
       HARD SAFETY GATE: a value is only replaced if the replacement exists in
       the train glossary (we never invent a name). Otherwise the value is
       kept unchanged. Every applied change is logged with its per-paper
       outcome (FP->TP won / TP->FP lost / TP->TP neutral / FP->FP neutral).
    3. Score each stage with the official evaluator
       (`src/evaluation/evaluator.py`, `evaluate_predictions`, filtered to the
       100 valid Dev papers) and report sci/ger F1 for baseline vs. every
       stage, plus the change-effectiveness ledger.

Results on Dev Set:
    Baselines (sci / ger F1): DeepSeek-biknn 0.3553 / 0.3350; Qwen-Stack1
    0.2606 / 0.2904 (both reproduced exactly by the official evaluator).
    - N1 (author truncation): 0 applications on BOTH stacks -- predictions
      never carry author suffixes. The scatter runs the OPPOSITE way: Dev gold
      carries " L." / " Dandy" author forms that do NOT exist in the train
      glossary, so the never-invent gate forbids appending them.
    - N2 (fuzzy German, difflib >= 0.85): 9 changes on DS (2 FP->TP wins,
      7 FP->FP neutral, 0 losses), ger 0.3350 -> 0.3450 (+0.0100); 6 changes
      on Stack1 (0 wins, 0 losses), ger unchanged at 0.2904.
    - N3 (hyphen/compound): 1 change on DS, 2 on Stack1, all neutral.
    - N4 (combined, best stage): DS sci 0.3553 (+0.0000) / ger 0.3450
      (+0.0100); Stack1 sci 0.2606 (+0.0000) / ger 0.2904 (+0.0000).
    VERDICT: safe (zero TP->FP losses on both stacks) but the best gain
    (+0.0100 ger) is BELOW the +0.02 adoption bar -- not adopted as a
    standalone stage. The only genuine wins are German plural forms
    ("Seehund"->"Seehunde", "Rädertiere"->"Rädertierchen"). The remaining
    scatter needs token-subset matching ("Sprotte" vs. "Europäische Sprotte",
    ratio 0.54 < 0.85) and a glossary extension for author-suffixed names.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Make the official evaluator importable when run from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions  # noqa: E402

# ---------------------------------------------------------------------------
# Default artifact paths (canonical DeepSeek-biknn and Qwen-Stack1 runs).
# ---------------------------------------------------------------------------
DEFAULT_DS_PREDICTIONS = (
    REPO_ROOT
    / "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn"
    / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_predictions.jsonl"
)
DEFAULT_STACK1_PREDICTIONS = (
    REPO_ROOT
    / "outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs"
    / "llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_predictions.jsonl"
)
DEFAULT_GOLD = REPO_ROOT / "data/gold/dev.jsonl"
DEFAULT_DEV_IDS = REPO_ROOT / "data/gold/dev_100_ids.txt"
DEFAULT_TRAIN = REPO_ROOT / "data/gold/train.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs/name_normalizer"

# Fuzzy threshold for N2 German variant mapping (fixed by the experiment spec).
FUZZY_THRESHOLD = 0.85
# Values shorter than this (e.g. "-" placeholders) are never normalized.
MIN_VALUE_LENGTH = 2

# N1: trailing author-suffix pattern after the scientific epitheton.
# Matches " L.", " Lam.", " Borkh.", "(L.)", " (Huds.)" etc. at the end of the
# string: 1-4 letter capitalized token, optional closing dot, optional parens.
AUTHOR_SUFFIX_RE = re.compile(r"\s+\(?([A-Z][A-Za-z]{0,3})\.?\)?$")

# The two taxa name fields this experiment targets (evaluator field paths).
TARGET_FIELD_PATHS = ("taxa.scientific_name", "taxa.german_name")


# ---------------------------------------------------------------------------
# Glossary built from the train split
# ---------------------------------------------------------------------------
class TrainGlossary:
    """Canonical name forms extracted from `data/gold/train.jsonl`.

    Provides three lookup layers per field:
      - surface forms: the exact strings as they occur in train,
      - normalized index: lowercase/whitespace-collapsed key -> surface forms,
      - collapsed index: hyphen+space-stripped key -> surface forms (for N3).
    """

    def __init__(self, train_path: Path):
        sci_surfaces: set[str] = set()
        ger_surfaces: set[str] = set()
        self.pairs: set[tuple[str, str]] = set()
        with open(train_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                for taxon in record.get("taxa") or []:
                    if not isinstance(taxon, dict):
                        continue
                    sci = taxon.get("scientific_name")
                    ger = taxon.get("german_name")
                    sci_s = str(sci).strip() if sci and str(sci).strip() else None
                    ger_s = str(ger).strip() if ger and str(ger).strip() else None
                    if sci_s:
                        sci_surfaces.add(sci_s)
                    if ger_s:
                        ger_surfaces.add(ger_s)
                    if sci_s and ger_s:
                        self.pairs.add((sci_s, ger_s))

        # Per-field indexes: normalized key -> set of surface forms.
        self.norm_index = {
            "scientific_name": _build_norm_index(sci_surfaces),
            "german_name": _build_norm_index(ger_surfaces),
        }
        # Collapsed (hyphen/space-stripped) key -> surface forms.
        self.collapsed_index = {
            "scientific_name": _build_collapsed_index(sci_surfaces),
            "german_name": _build_collapsed_index(ger_surfaces),
        }
        # Sorted normalized key lists (deterministic difflib iteration order).
        self.norm_keys = {
            field: sorted(idx.keys()) for field, idx in self.norm_index.items()
        }
        self.stats = {"sci_forms": len(sci_surfaces), "ger_forms": len(ger_surfaces)}

    def surface(self, field: str, norm_key: str) -> list[str]:
        """Canonical surface forms for a normalized glossary key."""
        return sorted(self.norm_index[field].get(norm_key, set()))


def normalize(value: str) -> str:
    """Lowercase and collapse all whitespace (trim included)."""
    return " ".join(value.lower().split())


def collapse(value: str) -> str:
    """Lowercase and strip ALL hyphens and whitespace (compound comparison)."""
    return re.sub(r"[-\s]+", "", value.lower())


def _build_norm_index(surfaces: set[str]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for surface in surfaces:
        index.setdefault(normalize(surface), set()).add(surface)
    return index


def _build_collapsed_index(surfaces: set[str]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for surface in surfaces:
        index.setdefault(collapse(surface), set()).add(surface)
    return index


# ---------------------------------------------------------------------------
# Normalization rules (each returns the replacement string or None)
# ---------------------------------------------------------------------------
def n1_truncate_author(value: str, glossary: TrainGlossary) -> tuple[str | None, str]:
    """N1: strip a trailing author suffix if the truncated sci name is in the glossary."""
    if len(value) < MIN_VALUE_LENGTH:
        return None, "value_too_short"
    match = AUTHOR_SUFFIX_RE.search(value)
    if not match:
        return None, "no_author_suffix"
    candidate = value[: match.start()].rstrip()
    if not candidate or normalize(candidate) == normalize(value):
        return None, "empty_candidate"
    if normalize(candidate) in glossary.norm_index["scientific_name"]:
        return candidate, "applied"
    return None, "candidate_not_in_glossary"


def n2_fuzzy_german(value: str, glossary: TrainGlossary) -> tuple[str | None, str]:
    """N2: fuzzy-map a German variant onto its unique glossary form (ratio >= 0.85)."""
    if len(value) < MIN_VALUE_LENGTH:
        return None, "value_too_short"
    key = normalize(value)
    index = glossary.norm_index["german_name"]
    if key in index:
        return None, "already_canonical"
    # Score against every normalized glossary key; pick the unique maximum.
    scored = [
        (difflib.SequenceMatcher(None, key, cand).ratio(), cand)
        for cand in glossary.norm_keys["german_name"]
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    best_ratio, best_key = scored[0]
    if best_ratio < FUZZY_THRESHOLD:
        return None, f"below_threshold:{best_ratio:.3f}"
    ties = [cand for ratio, cand in scored if abs(ratio - best_ratio) < 1e-9]
    if len(ties) > 1:
        return None, f"ambiguous_tie:{ties[:3]}"
    surfaces = sorted(index[best_key])
    if len(surfaces) != 1:
        # Case/whitespace variants of the same form: pick deterministically.
        return surfaces[0], f"applied_multi_surface:{best_ratio:.3f}"
    return surfaces[0], f"applied:{best_ratio:.3f}"


def n3_hyphen_compound(value: str, field: str, glossary: TrainGlossary) -> tuple[str | None, str]:
    """N3: map a hyphenation variant onto the unique glossary compound form."""
    if len(value) < MIN_VALUE_LENGTH:
        return None, "value_too_short"
    key = collapse(value)
    index = glossary.collapsed_index[field]
    if key not in index:
        return None, "no_collapsed_match"
    if normalize(value) in glossary.norm_index[field]:
        return None, "already_canonical"
    surfaces = sorted(index[key])
    if len(surfaces) == 1:
        return surfaces[0], "applied"
    # Multiple surface forms share the collapsed key (e.g. "A-B" and "AB").
    # Keep the one that differs from the value only by hyphens/spaces if it is
    # unique; otherwise treat as ambiguous and skip (never guess).
    differing = [s for s in surfaces if normalize(s) != normalize(value)]
    if len(differing) == 1:
        return differing[0], "applied_variant"
    return None, f"ambiguous:{surfaces[:3]}"


# ---------------------------------------------------------------------------
# Stage application over prediction records
# ---------------------------------------------------------------------------
# Stage -> which rules are active for which field.
STAGE_RULES: dict[str, dict[str, list[str]]] = {
    "original": {},
    "n1": {"scientific_name": ["n1"]},
    "n2": {"german_name": ["n2"]},
    "n3": {"scientific_name": ["n3"], "german_name": ["n3"]},
    "n4": {"scientific_name": ["n1", "n3"], "german_name": ["n2", "n3"]},
}


def apply_stage(
    stage: str,
    predictions: dict[str, dict[str, Any]],
    gold_records: dict[str, dict[str, Any]],
    glossary: TrainGlossary,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Apply one normalization stage to (a deep copy of) the predictions.

    Returns the rewritten predictions and a change ledger. Each ledger entry
    records the rule that fired, before/after values, and the outcome class
    against the same paper's gold set (won/lost/neutral).
    """
    rules_by_field = STAGE_RULES[stage]
    rewritten: dict[str, dict[str, Any]] = {}
    ledger: list[dict[str, Any]] = []

    for zid, record in predictions.items():
        taxa = record.get("taxa")
        if not taxa or not isinstance(taxa, list) or not rules_by_field:
            rewritten[zid] = record
            continue
        gold_set = _gold_field_sets(gold_records.get(zid, {}))
        pred_set_before = _pred_field_sets(record)
        new_record = copy.deepcopy(record)
        new_taxa = []
        changed_in_record = False
        for taxon in taxa:
            if not isinstance(taxon, dict):
                new_taxa.append(taxon)
                continue
            new_taxon = dict(taxon)
            for field, rules in rules_by_field.items():
                raw = new_taxon.get(field)
                if raw is None or not str(raw).strip():
                    continue
                before = str(raw).strip()
                after = before
                fired_rule = None
                fired_reason = None
                for rule in rules:
                    if rule == "n1":
                        candidate, reason = n1_truncate_author(after, glossary)
                    elif rule == "n2":
                        candidate, reason = n2_fuzzy_german(after, glossary)
                    else:
                        candidate, reason = n3_hyphen_compound(after, field, glossary)
                    if candidate is not None:
                        after = candidate
                        fired_rule = rule
                        fired_reason = reason
                if after != before and fired_rule is not None:
                    new_taxon[field] = after
                    changed_in_record = True
                    ledger.append(
                        _ledger_entry(
                            zid, field, fired_rule, fired_reason,
                            before, after, gold_set.get(field, set()),
                            pred_set_before.get(field, set()),
                        )
                    )
            new_taxa.append(new_taxon)
        if changed_in_record:
            new_record["taxa"] = new_taxa
            rewritten[zid] = new_record
        else:
            rewritten[zid] = record
    return rewritten, ledger


def _gold_field_sets(record: dict[str, Any]) -> dict[str, set[str]]:
    """Gold value sets for the two target fields of one paper.

    Note: iterate the plain field names here -- unpacking the SCI_FIELD /
    GER_FIELD tuples would yield "taxa" twice and collapse both sets.
    """
    out: dict[str, set[str]] = {}
    taxa = record.get("taxa")
    if taxa and isinstance(taxa, list):
        for field in ("scientific_name", "german_name"):
            out[field] = {
                str(t.get(field)).strip()
                for t in taxa
                if isinstance(t, dict) and t.get(field) and str(t.get(field)).strip()
            }
    return out


def _pred_field_sets(record: dict[str, Any]) -> dict[str, set[str]]:
    """Predicted value sets for the two target fields of one paper."""
    return _gold_field_sets(record)  # identical extraction logic


def _ledger_entry(
    zid: str,
    field: str,
    rule: str,
    reason: str,
    before: str,
    after: str,
    gold_set: set[str],
    pred_set_before: set[str],
) -> dict[str, Any]:
    """Classify one applied change against the same paper's gold set."""
    was_tp = before in gold_set
    now_tp = after in gold_set
    if not was_tp and now_tp:
        outcome = "fp_to_tp_won"
    elif was_tp and not now_tp:
        outcome = "tp_to_fp_lost"
    elif was_tp and now_tp:
        outcome = "tp_to_tp_neutral"
    else:
        outcome = "fp_to_fp_neutral"
    # Flag duplicate-target changes: the predicted set already contained the
    # target value, so the metric effect is pure FP removal (dedupe), not a
    # genuine TP gain -- relevant for interpreting "won" counts.
    deduped = outcome == "fp_to_tp_won" and after in pred_set_before
    return {
        "zotitem_id": zid,
        "field": field,
        "rule": rule,
        "reason": reason,
        "before": before,
        "after": after,
        "outcome": outcome,
        "deduped_into_existing_pred": deduped,
    }


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------
def evaluate_stage(
    title: str,
    predictions: dict[str, dict[str, Any]],
    gold_records: dict[str, dict[str, Any]],
    dev_ids: set[str],
) -> dict[str, Any]:
    """Run the official evaluator on one stage and condense the name-field metrics."""
    full = evaluate_predictions(gold_records, predictions, filter_ids=dev_ids)
    condensed: dict[str, Any] = {"stage": title}
    for path in TARGET_FIELD_PATHS:
        m = full["fields"][path]
        prefix = "sci" if path.endswith("scientific_name") else "ger"
        condensed[f"{prefix}_f1"] = m["f1"]
        condensed[f"{prefix}_precision"] = m["precision"]
        condensed[f"{prefix}_recall"] = m["recall"]
        condensed[f"{prefix}_tp"] = m["tp"]
        condensed[f"{prefix}_fp"] = m["fp"]
        condensed[f"{prefix}_fn"] = m["fn"]
    condensed["c1_macro_f1_unchanged_check"] = full["c1_macro_f1"]
    condensed["micro_f1"] = full["micro_f1"]
    return condensed


def summarize_ledger(ledger: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate change counts per rule and outcome class."""
    by_rule: dict[str, dict[str, int]] = {}
    pairs_by_rule: dict[str, set[tuple[str, str]]] = {}
    for entry in ledger:
        rule = entry["rule"]
        rule_stats = by_rule.setdefault(rule, {
            "applied": 0, "fp_to_tp_won": 0, "tp_to_fp_lost": 0,
            "tp_to_tp_neutral": 0, "fp_to_fp_neutral": 0,
            "unique_before_after_pairs": 0, "deduped_wins": 0,
        })
        rule_stats["applied"] += 1
        rule_stats[entry["outcome"]] += 1
        if entry["deduped_into_existing_pred"]:
            rule_stats["deduped_wins"] += 1
        pairs_by_rule.setdefault(rule, set()).add((entry["before"], entry["after"]))
    for rule, pairs in pairs_by_rule.items():
        by_rule[rule]["unique_before_after_pairs"] = len(pairs)
    return by_rule


def format_ascii_report(stack_name: str, glossary_stats: dict[str, int], stage_metrics: dict[str, dict[str, Any]], ledger_by_stage: dict[str, list[dict[str, Any]]]) -> str:
    """Human-readable ASCII summary for stdout and the saved report file."""
    lines = [
        "=" * 78,
        f" NAME NORMALIZER POST-HOC EXPERIMENT -- {stack_name}",
        "=" * 78,
        f" Train glossary: {glossary_stats['sci_forms']} sci forms, {glossary_stats['ger_forms']} german forms",
        f" {'Stage':<10} | {'sci F1':>7} | {'d sci':>7} | {'ger F1':>7} | {'d ger':>7} | {'changes':>7} {'won':>5} {'lost':>5}",
        "-" * 78,
    ]
    baseline = stage_metrics["original"]
    for stage in ["original", "n1", "n2", "n3", "n4"]:
        m = stage_metrics[stage]
        ledger = ledger_by_stage.get(stage, [])
        outcome_counts = Counter(e["outcome"] for e in ledger)
        lines.append(
            f" {stage:<10} | {m['sci_f1']:>7.4f} | {m['sci_f1'] - baseline['sci_f1']:>+7.4f} "
            f"| {m['ger_f1']:>7.4f} | {m['ger_f1'] - baseline['ger_f1']:>+7.4f} "
            f"| {len(ledger):>7} {outcome_counts['fp_to_tp_won']:>5} {outcome_counts['tp_to_fp_lost']:>5}"
        )
    lines.append("-" * 78)
    lines.append(" Change ledger (all stages):")
    for stage in ["n1", "n2", "n3", "n4"]:
        for entry in ledger_by_stage.get(stage, []):
            lines.append(
                f"   [{stage}/{entry['rule']}] {entry['field']} {entry['before']!r} -> {entry['after']!r}"
                f"  outcome={entry['outcome']}  paper={entry['zotitem_id']}"
            )
    lines.append("=" * 78)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main experiment driver
# ---------------------------------------------------------------------------
def run_stack_experiment(
    stack_name: str,
    predictions_path: Path,
    gold_records: dict[str, dict[str, Any]],
    dev_ids: set[str],
    glossary: TrainGlossary,
) -> dict[str, Any]:
    """Apply every normalization stage to one prediction stack and measure."""
    print(f"\n### Stack: {stack_name}\n    predictions: {predictions_path.name}")
    predictions = {}
    with open(predictions_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                predictions[obj["zotitem_ptr_id"]] = obj

    stage_metrics: dict[str, dict[str, Any]] = {}
    ledger_by_stage: dict[str, list[dict[str, Any]]] = {}
    for stage in ["original", "n1", "n2", "n3", "n4"]:
        stage_preds, ledger = apply_stage(stage, predictions, gold_records, glossary)
        stage_metrics[stage] = evaluate_stage(stage, stage_preds, gold_records, dev_ids)
        ledger_by_stage[stage] = ledger

    report = format_ascii_report(stack_name, glossary.stats, stage_metrics, ledger_by_stage)
    print(report)

    # Example transformations for the write-up: prefer genuine wins, then
    # informative neutral renames, capped at 8 per stack.
    examples = []
    for stage in ["n4", "n2", "n3", "n1"]:
        for entry in ledger_by_stage.get(stage, []):
            if entry["rule"] == "n1" and stage == "n4":
                continue  # avoid duplicating single-rule entries in the N4 chain
            examples.append({"stage": stage, **entry})
    wins = [e for e in examples if e["outcome"] == "fp_to_tp_won" and not e["deduped_into_existing_pred"]]
    neutrals = [e for e in examples if e["outcome"] != "fp_to_tp_won"]
    examples = wins[:4] + neutrals[:4]

    return {
        "stack_name": stack_name,
        "predictions_path": str(predictions_path),
        "stage_metrics": stage_metrics,
        "ledger_counts": {
            stage: summarize_ledger(ledger_by_stage.get(stage, []))
            for stage in ["n1", "n2", "n3", "n4"]
        },
        "all_changes": {
            stage: ledger_by_stage.get(stage, []) for stage in ["n1", "n2", "n3", "n4"]
        },
        "example_transformations": examples,
        "ascii_report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Post-hoc taxa name normalization experiment (offline, no API calls)."
    )
    parser.add_argument("--ds-predictions", type=Path, default=DEFAULT_DS_PREDICTIONS,
                        help="DeepSeek-biknn predictions JSONL")
    parser.add_argument("--stack1-predictions", type=Path, default=DEFAULT_STACK1_PREDICTIONS,
                        help="Qwen-Stack1 predictions JSONL (bonus measurement)")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD, help="Gold dev.jsonl")
    parser.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS, help="dev_100_ids.txt")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN, help="train.jsonl glossary source")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory for the results JSON and report")
    args = parser.parse_args()

    started = time.time()
    glossary = TrainGlossary(args.train)
    print(f"Loaded train glossary: {glossary.stats['sci_forms']} sci / "
          f"{glossary.stats['ger_forms']} german forms, {len(glossary.pairs)} pairs")

    dev_ids = {line.strip() for line in args.dev_ids.read_text().splitlines() if line.strip()}
    gold_records = {}
    with open(args.gold, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if obj["zotitem_ptr_id"] in dev_ids:
                    gold_records[obj["zotitem_ptr_id"]] = obj
    print(f"Gold records for {len(gold_records)} of {len(dev_ids)} dev papers")

    results = {
        "experiment": "post_hoc_name_normalizer",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fuzzy_threshold_n2": FUZZY_THRESHOLD,
        "glossary_stats": glossary.stats,
        "inputs": {
            "ds_predictions": str(args.ds_predictions),
            "stack1_predictions": str(args.stack1_predictions),
            "gold": str(args.gold),
            "dev_ids": str(args.dev_ids),
            "train": str(args.train),
        },
        "stacks": {},
    }
    for stack_name, path in [
        ("deepseek_biknn", args.ds_predictions),
        ("qwen_stack1", args.stack1_predictions),
    ]:
        if path.exists():
            results["stacks"][stack_name] = run_stack_experiment(
                stack_name, path, gold_records, dev_ids, glossary
            )
        else:
            print(f"WARNING: predictions not found, skipping {stack_name}: {path}")

    results["runtime_seconds"] = round(time.time() - started, 2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "name_normalizer_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_report = args.output_dir / "name_normalizer_report.txt"
    out_report.write_text(
        "\n\n".join(
            stack["ascii_report"] for stack in results["stacks"].values()
        ),
        encoding="utf-8",
    )
    print(f"\nSaved results to {out_json}")
    print(f"Saved report to   {out_report}")


if __name__ == "__main__":
    main()
