#!/usr/bin/env python3
"""
EXECUTIVE SUMMARY
=================
Concept & Goal:
    The failure analysis (outputs/failure_analysis_best_pipeline.md) found that
    `habitat` under-emits "Boden" when soil is discussed only in the Methods
    section: 16 of the 26 habitat false negatives on Dev-100 are missing labels,
    and several audit-flagged papers describe soil profiles / humus / soil
    organisms without the flagship emitting "Boden". This script tests, fully
    offline (0 LLM calls), whether a textual evidence trigger can add "Boden"
    safely. Lesson from the Level experiment: a keyword can only be promoted
    when the evidence is unambiguous — a broad vocabulary trigger produced
    97 labels and 90 false positives, so every variant here is measured with
    its false-positive ledger, not only with F1.

How It Works:
    1. Reads the flagship predictions (Phase-9, C1 0.7013), the official Dev-100
       gold and the cached full-text parses in `data/parsed_text/dev_full/`.
    2. A paper is eligible for the addition only when (a) at least one trigger
       term occurs in the full text, (b) the prediction does NOT already contain
       "Boden", and (c) a soil-typical habitat context is already predicted
       (Agrar- und Offenland / Wald / Urbane Räume).
    3. Four trigger sets are compared, cheapest first:
         spec      — the full list from the analysis (incl. "Humus",
                     "Bodenprobe"); "Humus" is a single word that also appears
                     in ordinary forest descriptions;
         strong    — only unambiguous soil-science terms (Bodenprofil,
                     Bodenorganismen, Bodenfauna, Bodentier, pedolog*, Edaphon,
                     soil sample/profile/organism);
         strong_nocoast — "strong" plus: never add "Boden" to a paper that is
                     already tagged as a coastal/marine study;
         strong_2hits   — "strong" plus at least two trigger occurrences.
    4. Each variant is scored with the official evaluator (habitat P/R/F1 and
       C1 Macro-F1) and with the paired bootstrap used elsewhere in the repo
       (10k resamples, 95% CI on the C1 delta). Every added paper is logged as
       TP (gold also has "Boden") or FP (gold does not).

Results on Dev Set (2026-12-10, 100 Dev papers):
    Baseline habitat P 0.8296 / R 0.8116 / F1 0.8205, C1 0.7013.
    spec trigger        9 additions -> 1 TP /  8 FP, habitat F1 -0.0191, C1 -0.0038
                        (bootstrap 95% CI -0.0076..-0.0003: clearly harmful).
    strong trigger      6 additions -> 2 TP /  4 FP, habitat F1 -0.0033, C1 -0.0006
                        (CI -0.0041..+0.0027, win rate 0.32).
    strong_nocoast      4 additions -> 1 TP /  3 FP, habitat F1 -0.0046, C1 -0.0009.
    strong_2hits        2 additions -> 0 TP /  2 FP, habitat F1 -0.0060, C1 -0.0012.
    VERDICT: NOT ADOPTED. No variant improves either metric, and the two "wins"
    are the two breadth documents whose gold is all six habitats (an unwinnable
    ceiling per the failure analysis). "Humus"/"Bodenprobe" fire on ordinary
    forest descriptions (8 of 9 additions are false positives), and even the
    unambiguous soil-science terms only buy 2 TP against 4 FP. A textual
    keyword cannot separate "we sampled soil" from "the paper mentions humus in
    passing"; the next step would be a supervised soil detector, not another
    keyword rule. FP risk is fully documented in soil_trigger_results.json.

Usage (CPU, seconds; on lenlenovo use .venv/bin/python):
    python scripts/habitat_soil_evidence_trigger.py
"""

from __future__ import annotations

import copy
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions  # noqa: E402

FLAGSHIP_ID = "ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm"
PREDICTIONS = (
    REPO_ROOT / f"outputs/architectures/{FLAGSHIP_ID}/{FLAGSHIP_ID}_predictions.jsonl"
)
GOLD = REPO_ROOT / "data/gold/dev.jsonl"
DEV_IDS = REPO_ROOT / "data/gold/dev_100_ids.txt"
TEXT_DIR = REPO_ROOT / "data/parsed_text/dev_full"
OUTPUT_DIR = REPO_ROOT / "outputs/habitat_detectors"

SOIL_LABEL = "Boden"
SOIL_CONTEXT = {"Agrar- und Offenland", "Wald", "Urbane Räume"}
COASTAL_LABELS = {"Küsten und Küstengewässer"}

# Trigger vocabularies. The "spec" list mirrors the failure-analysis proposal;
# "strong" removes the two terms that are ambiguous outside soil science.
SPEC_TRIGGERS = (
    "bodenprofil",
    "humus",
    "bodenorganism",
    "pedolog",
    "soil sample",
    "edaphon",
    "bodenprobe",
)
STRONG_TRIGGERS = (
    "bodenprofil",
    "bodenorganism",
    "bodenfauna",
    "bodentier",
    "pedolog",
    "edaphon",
    "soil sample",
    "soil profile",
    "soil organism",
)

SEED = 42
N_BOOT = 10_000


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    """Loads a JSONL file keyed by paper id."""
    out: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                out[obj["zotitem_ptr_id"]] = obj
    return out


def read_text(paper_id: str) -> str:
    """Full-text parse of one paper (empty string when the cache lacks it)."""
    path = TEXT_DIR / f"{paper_id}_full.txt"
    if not path.exists():
        return ""
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def trigger_hits(text: str, triggers: tuple[str, ...]) -> tuple[list[str], int]:
    """Returns (distinct trigger terms found, total occurrences)."""
    lowered = text.lower()
    found: list[str] = []
    total = 0
    for term in triggers:
        count = lowered.count(term.lower())
        if count:
            found.append(term)
            total += count
    return found, total


def variant_predicate(name: str, pred_habitat: list[str]) -> bool:
    """Extra gate per variant (evaluated after triggers + context are satisfied)."""
    if name == "strong_nocoast":
        return not (set(pred_habitat) & COASTAL_LABELS)
    return True


def build_variant(
    predictions: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, Any]],
    ids: list[str],
    triggers: tuple[str, ...],
    variant: str,
    min_hits: int = 1,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Applies one soil-trigger variant and returns (predictions, addition ledger)."""
    out = copy.deepcopy(predictions)
    ledger: list[dict[str, Any]] = []
    for zid in ids:
        record = out.get(zid)
        if record is None:
            continue
        habitat = list(record.get("habitat") or [])
        if SOIL_LABEL in habitat:
            continue
        if not (set(habitat) & SOIL_CONTEXT):
            continue
        if not variant_predicate(variant, habitat):
            continue
        hits, occurrences = trigger_hits(read_text(zid), triggers)
        if not hits or occurrences < min_hits:
            continue
        gold_habitat = set(gold.get(zid, {}).get("habitat") or [])
        record["habitat"] = habitat + [SOIL_LABEL]
        ledger.append(
            {
                "zotitem_id": zid,
                "triggers": hits,
                "occurrences": occurrences,
                "predicted_before": habitat,
                "gold_habitat": sorted(gold_habitat),
                "outcome": "tp" if SOIL_LABEL in gold_habitat else "fp",
            }
        )
    return out, ledger


def summarize(preds: dict[str, dict[str, Any]], gold: dict[str, dict[str, Any]], ids: set[str]) -> dict[str, Any]:
    """Condenses the evaluator output to C1 + habitat metrics."""
    full = evaluate_predictions(gold, preds, filter_ids=ids)
    hab = full["fields"]["habitat"]
    return {
        "c1_macro_f1": full["c1_macro_f1"],
        "c2b_macro_f1": full["c2b_macro_f1"],
        "habitat_precision": hab["precision"],
        "habitat_recall": hab["recall"],
        "habitat_f1": hab["f1"],
        "habitat_tp": hab["tp"],
        "habitat_fp": hab["fp"],
        "habitat_fn": hab["fn"],
    }


def paired_bootstrap_c1(
    gold: dict[str, dict[str, Any]],
    base: dict[str, dict[str, Any]],
    cand: dict[str, dict[str, Any]],
    ids: list[str],
    n_boot: int = N_BOOT,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI and win rate for the C1 delta (cand - base)."""
    rng = np.random.default_rng(SEED)
    n = len(ids)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = rng.integers(0, n, size=n)
        g_sub: dict[str, dict[str, Any]] = {}
        b_sub: dict[str, dict[str, Any]] = {}
        c_sub: dict[str, dict[str, Any]] = {}
        sub_ids: set[str] = set()
        for k, idx in enumerate(sample):
            zid = ids[int(idx)]
            syn = f"{zid}__{k}"
            sub_ids.add(syn)
            g_sub[syn] = gold[zid]
            b_sub[syn] = base[zid]
            c_sub[syn] = cand[zid]
        mb = evaluate_predictions(g_sub, b_sub, filter_ids=sub_ids)["c1_macro_f1"]
        mc = evaluate_predictions(g_sub, c_sub, filter_ids=sub_ids)["c1_macro_f1"]
        deltas[b] = mc - mb
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(deltas > 0))


def main() -> None:
    started = datetime.now(timezone.utc)
    gold = load_jsonl(GOLD)
    predictions = load_jsonl(PREDICTIONS)
    ids = [l.strip() for l in DEV_IDS.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold = {zid: gold[zid] for zid in ids if zid in gold}
    ids = [zid for zid in ids if zid in predictions]
    id_set = set(ids)

    variants = {
        "spec": dict(triggers=SPEC_TRIGGERS, min_hits=1),
        "strong": dict(triggers=STRONG_TRIGGERS, min_hits=1),
        "strong_nocoast": dict(triggers=STRONG_TRIGGERS, min_hits=1),
        "strong_2hits": dict(triggers=STRONG_TRIGGERS, min_hits=2),
    }

    base_metrics = summarize(predictions, gold, id_set)
    results: dict[str, Any] = {
        "experiment": "habitat_soil_evidence_trigger",
        "timestamp_utc": started.isoformat(),
        "base_predictions": str(PREDICTIONS),
        "base_metrics": base_metrics,
        "variant_definitions": {
            name: {
                "triggers": list(spec["triggers"]),
                "min_occurrences": spec["min_hits"],
                "extra_gate": "not coastal" if name == "strong_nocoast" else None,
            }
            for name, spec in variants.items()
        },
        "variants": {},
    }

    lines = [
        "=" * 104,
        " HABITAT SOIL-EVIDENCE TRIGGER (offline, 0 LLM calls) — flagship dev-100",
        "=" * 104,
        f" base: habitat P {base_metrics['habitat_precision']:.4f} / R {base_metrics['habitat_recall']:.4f}"
        f" / F1 {base_metrics['habitat_f1']:.4f} | C1 {base_metrics['c1_macro_f1']:.4f}",
        "",
        f" {'variant':<16} | {'adds':>4} | {'TP':>3} | {'FP':>3} | {'hab F1':>7} | {'d hab':>7} | "
        f"{'hab P':>7} | {'hab R':>7} | {'C1':>7} | {'d C1':>7} | {'C1 CI95':>18} | {'win':>5}",
        "-" * 104,
    ]

    for name, spec in variants.items():
        cand, ledger = build_variant(predictions, gold, ids, spec["triggers"], name, spec["min_hits"])
        metrics = summarize(cand, gold, id_set)
        lo, hi, win = paired_bootstrap_c1(gold, predictions, cand, ids)
        tp = sum(1 for e in ledger if e["outcome"] == "tp")
        fp = sum(1 for e in ledger if e["outcome"] == "fp")
        results["variants"][name] = {
            "metrics": metrics,
            "delta_habitat_f1": round(metrics["habitat_f1"] - base_metrics["habitat_f1"], 4),
            "delta_c1": round(metrics["c1_macro_f1"] - base_metrics["c1_macro_f1"], 4),
            "added": len(ledger),
            "tp": tp,
            "fp": fp,
            "bootstrap_c1_delta_ci95": [round(lo, 4), round(hi, 4)],
            "bootstrap_win_rate": round(win, 3),
            "ledger": ledger,
        }
        lines.append(
            f" {name:<16} | {len(ledger):>4} | {tp:>3} | {fp:>3} | {metrics['habitat_f1']:>7.4f} | "
            f"{metrics['habitat_f1'] - base_metrics['habitat_f1']:>+7.4f} | "
            f"{metrics['habitat_precision']:>7.4f} | {metrics['habitat_recall']:>7.4f} | "
            f"{metrics['c1_macro_f1']:>7.4f} | {metrics['c1_macro_f1'] - base_metrics['c1_macro_f1']:>+7.4f} | "
            f"{lo:>+7.4f}..{hi:>+7.4f}   | {win:>5.2f}"
        )

    lines.append("-" * 104)
    lines.append(" Addition ledgers (every added paper = one habitat label):")
    for name, data in results["variants"].items():
        lines.append(f"   [{name}] {data['added']} additions, {data['tp']} TP / {data['fp']} FP")
        for e in data["ledger"]:
            lines.append(
                f"     {e['zotitem_id']} {e['outcome'].upper():<2} triggers={e['triggers']} "
                f"occurrences={e['occurrences']} pred_before={e['predicted_before']} gold={e['gold_habitat']}"
            )

    best = max(results["variants"].items(), key=lambda kv: kv[1]["delta_c1"])
    verdict = (
        f"VERDICT: NOT ADOPTED. The best variant ({best[0]}) moves C1 by "
        f"{best[1]['delta_c1']:+.4f} (95% CI {best[1]['bootstrap_c1_delta_ci95'][0]:+.4f}.."
        f"{best[1]['bootstrap_c1_delta_ci95'][1]:+.4f}) with {best[1]['tp']} TP / {best[1]['fp']} FP — "
        "the CI straddles zero, so the keyword trigger cannot be distinguished from noise. "
        "The spec list is clearly harmful (Humus/Bodenprobe fire on ordinary forest description). "
        "A textual trigger cannot separate 'we sampled soil' from 'the paper mentions humus'; "
        "the next step is a supervised soil detector, not another keyword rule."
    )
    lines.append(verdict)
    report = "\n".join(lines) + "\n"
    print(report)

    results["verdict"] = verdict
    results["runtime_seconds"] = round((datetime.now(timezone.utc) - started).total_seconds(), 2)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "soil_trigger_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "soil_trigger_report.txt").write_text(report, encoding="utf-8")
    print(f"[soil-trigger] artifacts written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
