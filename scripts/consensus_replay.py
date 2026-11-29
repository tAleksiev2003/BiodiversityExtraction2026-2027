#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Consensus replay across fresh member runs (offline, 0 API calls)
========================================================================================
- Concept & Goal:
    Label-level voting across the fresh (post-26-Nov) member runs answers: does a
    consensus of heterogeneous pipelines beat the best single member? Members span
    both providers, two architectures (our recipe / Minh's pipeline F) and four
    parser inputs — diversity is the point.
- How It Works:
    Loads each member's predictions, builds per-field label candidate universes,
    and counts how many members contain each label. A label survives with >= k
    votes (k swept over 1..max). Evaluates every (member set, k) with the official
    evaluator on dev_100. Writes nothing except stdout.
- Results on Dev Set:
    See docs/experiment_log.md consensus section (rerun after new member runs by
    editing the MEMBERS/SETS blocks below).
========================================================================================
"""

from __future__ import annotations

import glob
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.evaluator import (  # noqa: E402
    evaluate_predictions,
    extract_field_set,
    load_jsonl_by_id,
)

MINH_QWEN = "/home/lennard/Home/minhanh_repro/runs/20261128-174532_full_text_dev_model_hu_reasoning/predictions.jsonl"
MINH_DS = "/home/lennard/Home/minhanh_repro/runs/20261125-180748_full_text_dev/predictions.jsonl"

MEMBERS = {
    "minh_ds": MINH_DS,
    "minh_qwen": MINH_QWEN,
    "stack1_qwen": "outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs",
    "stack2_qwen": "outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_dtsc",
    "biknn_saia": "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn",
    "ctaxa_v4_saia": "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa",
    "minhjson_saia": "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_minhjson_ctaxa_v4",
    "marker_ev_saia": "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_marker_ev_ctaxa",
}

SETS = {
    "MIX6 (both providers, 2 architectures)": [
        "minh_ds", "minh_qwen", "stack1_qwen", "biknn_saia", "ctaxa_v4_saia", "minhjson_saia",
    ],
    "MIX4 (2 models x 2 pipelines)": ["minh_ds", "minh_qwen", "stack1_qwen", "biknn_saia"],
    "DS3 (DeepSeek members)": ["minh_ds", "biknn_saia", "minhjson_saia"],
    "HU4 (Qwen members)": ["minh_qwen", "stack1_qwen", "stack2_qwen"],
}

EVAL_FIELDS = [
    "habitat", "biodiversity_level", "taxa.species_group",
    "taxa.scientific_name", "taxa.german_name",
    "ecosystem_type.category", "ecosystem_type.term",
    "ecosystem_service.category", "ecosystem_service.term",
]


def eval_voting(preds: dict, names: list[str], k: int) -> tuple[float, float, float]:
    """A label survives when at least k members contain it (per-field set votes)."""
    gold = load_jsonl_by_id(Path("data/gold/dev.jsonl"))
    ids = {l.strip() for l in (Path("data/gold/dev_100_ids.txt")).read_text().splitlines() if l.strip()}
    merged = {}
    for zid in ids:
        votes: Counter = Counter()
        for name in names:
            p = preds[name].get(zid, {})
            for field in EVAL_FIELDS:
                for value in extract_field_set(p, field):
                    votes[(field, value)] += 1
        rec: dict = {}
        for (field, value), c in votes.items():
            if c < k:
                continue
            parent, _, child = field.partition(".")
            if child:
                entries = rec.setdefault(parent, [])
                if not any(str(e.get(child)) == value for e in entries):
                    entries.append({child: value})
            else:
                rec.setdefault(parent, []).append(value)
        m = evaluate_predictions(gold, merged := (merged | {zid: rec}), filter_ids={zid})  # noqa: F841
    # final corpus evaluation on all papers at once
    m = evaluate_predictions(gold, merged, filter_ids=ids)
    return m["c1_macro_f1"], m["c2b_macro_f1"], m["micro_f1"]


def main() -> None:
    gold = load_jsonl_by_id(Path("data/gold/dev.jsonl"))
    ids = [l.strip() for l in (Path("data/gold/dev_100_ids.txt")).read_text().splitlines() if l.strip()]
    id_set = set(ids)

    preds = {}
    for name, run_or_path in MEMBERS.items():
        path = run_or_path if run_or_path.endswith(".jsonl") else str(
            Path(glob.glob(f"{run_or_path}/*_predictions.jsonl")[0])
        )
        preds[name] = load_jsonl_by_id(Path(path))
        print(f"member {name}: {len(preds[name])} papers")

    print("\n=== individual members (reference) ===")
    for name in sorted(preds):
        m = evaluate_predictions(gold, preds[name], filter_ids=id_set)
        print("%-14s C1 %.4f | C2b %.4f | Micro %.4f" % (name, m["c1_macro_f1"], m["c2b_macro_f1"], m["micro_f1"]))

    print("\n=== consensus sweep (label survives with >= k votes) ===")
    print("%-42s %4s %8s %8s %8s" % ("set", "k", "C1", "C2b", "Micro"))
    best = None
    for set_name, names in SETS.items():
        names = [n for n in names if n in preds]
        for k in range(1, len(names) + 1):
            merged = {}
            for zid in ids:
                votes: Counter = Counter()
                for name in names:
                    p = preds[name].get(zid, {})
                    for field in EVAL_FIELDS:
                        for value in extract_field_set(p, field):
                            votes[(field, value)] += 1
                rec: dict = {}
                for (field, value), c in votes.items():
                    if c < k:
                        continue
                    parent, _, child = field.partition(".")
                    if child:
                        entries = rec.setdefault(parent, [])
                        if not any(str(e.get(child)) == value for e in entries):
                            entries.append({child: value})
                    else:
                        rec.setdefault(parent, []).append(value)
                merged[zid] = rec
            m = evaluate_predictions(gold, merged, filter_ids=id_set)
            print("%-42s %4d %8.4f %8.4f %8.4f" % (set_name, k, m["c1_macro_f1"], m["c2b_macro_f1"], m["micro_f1"]))
            key = (round(m["c2b_macro_f1"], 4), round(m["c1_macro_f1"], 4))
            if best is None or key > best[0]:
                best = (key, set_name, k, m["c1_macro_f1"], m["c2b_macro_f1"], m["micro_f1"])
    print("\nBEST C1+C2b: %s k=%d -> C1 %.4f | C2b %.4f | Micro %.4f" % (best[1], best[2], best[3], best[4], best[5]))


if __name__ == "__main__":
    main()
