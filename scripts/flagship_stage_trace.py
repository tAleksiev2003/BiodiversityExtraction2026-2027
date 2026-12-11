#!/usr/bin/env python3
"""Trace the DeepSeek flagship through its assembly stages (zero API calls).

EXECUTIVE SUMMARY
  Concept & goal
    The submitted DeepSeek flagship is NOT the plain LLM run. Four prediction files
    lie between the 1-call run and the submission:
      1. raw run       `llm_rag_sections_saia_..._biknn_lvlsys2` (the LLM call)
      2. phase-7 post  `ds41_1call_lvlsys2_post_oof12_habeco`
      3. phase 8       `ds41_phase8_crossarch_hab_lvlunion_sc3of3_ecoterm`
      4. phase 9       `ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm` (= flagship)
    An error analysis of "our errors" must know which stage an error comes from:
    a label the LLM got right can still be wrong in the submission. This script
    measures, per leaderboard field, what every stage changes - how many papers,
    how many got better, how many got worse - so a stage that helps one field but
    quietly damages another becomes visible.
  How it works
    For every stage: C1, C1+C2b and per-field F1 on the Dev-100 papers. For every
    step from one stage to the next and every field: the papers whose label set
    changed, split into improved / worsened / sideways (by the number of wrong labels
    per paper), and the corpus-level F1 delta. The changed papers are listed for the fields
    given with `--list`.
  Results on Dev Set
    See the printed table; the 2026-12-11 run is written up in
    docs/pipeline_fields_and_errors.md (section 5.9).

Usage (from the repo root; the prediction files may be scratch copies outside the repo):
    python3 scripts/flagship_stage_trace.py \
        --stage "raw=/tmp/x/raw_predictions.jsonl" \
        --stage "phase7=/tmp/x/p7_predictions.jsonl" \
        --stage "phase8=/tmp/x/p8_predictions.jsonl" \
        --stage "phase9=/tmp/x/p9_predictions.jsonl" \
        --list taxa.species_group --out outputs/c1_error_causes/flagship_stage_trace.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import C1_FIELDS, evaluate_predictions, extract_field_set  # noqa: E402

ALL_FIELDS = C1_FIELDS + ["taxa.scientific_name", "taxa.german_name",
                          "ecosystem_service.category", "ecosystem_service.term"]


def load(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return out


def paper_f1(gold: set[str], pred: set[str]) -> float:
    """Per-paper F1 (only used to sort the listings)."""
    p = len(gold & pred) / len(pred) if pred else 0.0
    r = len(gold & pred) / len(gold) if gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def effect_of(gold: set[str], before: set[str], after: set[str]) -> str:
    """Improved / worsened / sideways by the NUMBER of wrong labels (false + missed).

    The per-paper F1 cannot see an improvement on a paper with empty gold: removing
    a false label leaves that F1 at 0. The error count does see it.
    """
    e_before = len(before - gold) + len(gold - before)
    e_after = len(after - gold) + len(gold - after)
    return "improved" if e_after < e_before else ("worsened" if e_after > e_before else "sideways")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", action="append", required=True, metavar="NAME=PATH",
                        help="prediction file of one stage, in pipeline order (repeatable)")
    parser.add_argument("--list", nargs="*", default=[], help="fields whose changed papers are listed")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    gold: dict[str, dict] = {}
    for line in (REPO_ROOT / "data/gold/dev.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            gold[rec["zotitem_ptr_id"]] = rec
    ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    stages = []
    for spec in args.stage:
        name, _, path = spec.partition("=")
        stages.append((name, load(Path(path))))

    lines: list[str] = ["# Flagship stage trace\n",
                        "Per leaderboard field: F1 on Dev-100 at every stage, and for every step the papers whose "
                        "label set changed (number of wrong labels per paper: improved / worsened / sideways).\n",
                        "| stage | C1 | C1+C2b | " + " | ".join(f.split(".")[-1] for f in C1_FIELDS) + " |",
                        "|---|---:|---:|" + "---:|" * len(C1_FIELDS)]
    for name, pred in stages:
        m = evaluate_predictions(gold, pred, filter_ids=set(ids))
        f = m["fields"]
        lines.append(f"| {name} | {m['c1_macro_f1']:.4f} | {m['c2b_macro_f1']:.4f} | "
                     + " | ".join(f"{f[k]['f1']:.3f}" for k in C1_FIELDS) + " |")
    lines += ["", "| step | field | changed papers | improved | worsened | sideways | F1 before | F1 after | dF1 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    listings: list[str] = []
    for (n0, a), (n1, b) in zip(stages, stages[1:]):
        m0 = evaluate_predictions(gold, a, filter_ids=set(ids))["fields"]
        m1 = evaluate_predictions(gold, b, filter_ids=set(ids))["fields"]
        for k in ALL_FIELDS:
            imp = wor = side = 0
            changed: list[tuple[str, set[str], set[str], set[str]]] = []
            for z in ids:
                g, x, y = extract_field_set(gold[z], k), extract_field_set(a[z], k), extract_field_set(b[z], k)
                if x == y:
                    continue
                kind = effect_of(g, x, y)
                imp += kind == "improved"
                wor += kind == "worsened"
                side += kind == "sideways"
                changed.append((z, g, x, y))
            if not changed:
                continue
            lines.append(f"| {n0} → {n1} | `{k}` | {len(changed)} | {imp} | {wor} | {side} | "
                         f"{m0[k]['f1']:.3f} | {m1[k]['f1']:.3f} | {m1[k]['f1'] - m0[k]['f1']:+.3f} |")
            if k in args.list:
                listings.append(f"\n## `{k}`: {n0} → {n1} ({len(changed)} papers)\n")
                listings.append("| paper | gold | before | after | effect |")
                listings.append("|---|---|---|---|---|")
                order = {"worsened": 0, "improved": 1, "sideways": 2}
                for z, g, x, y in sorted(changed, key=lambda c: (order[effect_of(c[1], c[2], c[3])], c[0])):
                    effect = effect_of(g, x, y)
                    show = lambda s: ", ".join(sorted(s)) or "∅"  # noqa: E731
                    listings.append(f"| {z} | {show(g)} | {show(x)} | {show(y)} | {effect} |")
                listings.append("")
    lines += listings
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
