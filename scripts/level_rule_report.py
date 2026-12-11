#!/usr/bin/env python3
"""Granular report for prompt rules that target biodiversity_level (R15, R13 v3).

A level rule can raise the C1 score while quietly damaging something else - for
example a stricter "Zusammensetzung" rule could also suppress Artenvielfalt. This
report fixes the evaluation BEFORE the runs are read:

  1. precision and recall of every single level value, above all
     "Zusammensetzung der Artengemeinschaft" (the biggest shared false-positive motor)
     and "Artenvielfalt" (the value a stricter rule could suppress);
  2. the four other leaderboard fields (F1 / P / R with false and missed labels);
  3. C1 on the audit-clean and on the audit-flagged Dev papers separately;
  4. the emitted volume of level labels against gold (over / equal / under per paper);
  5. per-paper transitions (improved / worsened / sideways) and the list of changed papers.

Usage (from the repo root):
    .venv/bin/python scripts/level_rule_report.py \
        --baseline outputs/architectures/<baseline_run> \
        --runs outputs/architectures/<rule_run_a> outputs/architectures/<rule_run_b> \
        [--out outputs/catchup_queue/level_rules_report.md]
The changed-paper list is written next to --out as <stem>_papers.csv.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import C1_FIELDS, extract_field_set  # noqa: E402

LEVELS = [
    "Artenvielfalt",
    "Zusammensetzung der Artengemeinschaft",
    "Habitatdiversität",
    "Funktionelle Diversität",
    "Genetische Diversität",
    "Strukturelle Diversität",
    "Phylogenetische Diversität",
]
LEVEL_FIELD = "biodiversity_level"
N_BOOT = 2000


def load_jsonl_map(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return out


def load_run(run_dir: Path) -> tuple[str, dict[str, dict]]:
    hits = glob.glob(str(run_dir / "*_predictions.jsonl"))
    if not hits:
        raise SystemExit(f"no *_predictions.jsonl in {run_dir}")
    return run_dir.name, load_jsonl_map(Path(hits[0]))


def flagged_ids() -> set[str]:
    """Paper ids marked in the 'Flagged Papers' section of the Dev-100 audit table."""
    text = (REPO_ROOT / "docs/dev_100_paper_audit_table.md").read_text(encoding="utf-8")
    m = re.search(r"## Flagged Papers.*?\n(.*?)(?:\n## |\Z)", text, re.S)
    out: set[str] = set()
    if m:
        for line in m.group(1).splitlines():
            mm = re.match(r"\|\s*`([A-Z0-9]{8})`\s*\|", line)
            if mm:
                out.add(mm.group(1))
    return out


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def paper_counts(gold: dict, pred: dict, ids: list[str]) -> np.ndarray:
    """(papers x 5 C1 fields x [tp, fp, fn])."""
    arr = np.zeros((len(ids), len(C1_FIELDS), 3), dtype=np.float64)
    for i, z in enumerate(ids):
        for j, f in enumerate(C1_FIELDS):
            g = extract_field_set(gold[z], f)
            p = extract_field_set(pred.get(z, {}), f)
            arr[i, j] = (len(g & p), len(p - g), len(g - p))
    return arr


def macro_from_sums(s: np.ndarray) -> np.ndarray:
    tp, fp, fn = s[..., 0], s[..., 1], s[..., 2]
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-9), 0.0).mean(axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True, help="Run directory of the no-rule baseline")
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories of the level-rule variants")
    parser.add_argument("--gold", default=None, help="Gold JSONL (default: data/gold/dev.jsonl)")
    parser.add_argument("--ids-file", default=None,
                        help="Paper list (default: data/gold/dev_100_ids.txt; for Train-300 arms: "
                             "outputs/trainval_300/trainval_ids.txt with --gold data/gold/train.jsonl)")
    parser.add_argument("--out", default=None, help="Optional markdown output file")
    args = parser.parse_args()

    gold = load_jsonl_map(Path(args.gold) if args.gold else REPO_ROOT / "data/gold/dev.jsonl")
    ids_path = Path(args.ids_file) if args.ids_file else REPO_ROOT / "data/gold/dev_100_ids.txt"
    ids = [l.strip() for l in ids_path.read_text().splitlines() if l.strip()]
    # The audit clean / flagged split exists for Dev-100 only (the audit table covers Dev).
    is_dev = ids_path.name == "dev_100_ids.txt"
    flagged = flagged_ids() if is_dev else set()
    clean = [i for i, z in enumerate(ids) if z not in flagged]
    flag = [i for i, z in enumerate(ids) if z in flagged]
    base_name, base = load_run(Path(args.baseline))
    base_c = paper_counts(gold, base, ids)
    rng = np.random.default_rng(42)

    def boot(pred_c: np.ndarray, subset: list[int]) -> tuple[float, float, float, float]:
        """Paired bootstrap of the C1 delta on a paper subset: mean, low, high, P(delta > 0)."""
        n = len(subset)
        draws = np.array(subset)[rng.integers(0, n, size=(N_BOOT, n))]
        d = macro_from_sums(pred_c[draws].sum(axis=1)) - macro_from_sums(base_c[draws].sum(axis=1))
        lo, hi = np.percentile(d, [2.5, 97.5])
        return float(d.mean()), float(lo), float(hi), float((d > 0).mean())

    split_note = (f"Audit-clean papers: {len(clean)} | audit-flagged papers: {len(flag)}"
                  if is_dev else "No audit clean / flagged split for this paper list (that split exists for Dev-100 only)")
    lines: list[str] = [f"# Level-rule report - baseline `{base_name}`\n",
                        f"{split_note} | paired bootstrap {N_BOOT} draws.\n",
                        "| run | C1 | dC1 all [95% CI] | P(>0) | C1 clean | dC1 clean [95% CI] | C1 flagged | dC1 flagged [95% CI] | C1+C2b |",
                        "|---|---:|---|---:|---:|---|---:|---|---:|"]
    b_all = macro_from_sums(base_c.sum(axis=0)[None])[0]
    # The clean / flagged split exists for Dev-100 only; for any other paper list the
    # two extra columns are reported as "n/a" instead of being computed on no papers.
    b_clean = macro_from_sums(base_c[clean].sum(axis=0)[None])[0] if is_dev else 0.0
    b_flag = macro_from_sums(base_c[flag].sum(axis=0)[None])[0] if is_dev else 0.0

    def c2b(pred: dict) -> float:
        all_f = C1_FIELDS + ["taxa.scientific_name", "taxa.german_name",
                             "ecosystem_service.category", "ecosystem_service.term"]
        f1s = []
        for f in all_f:
            tp = fp = fn = 0
            for z in ids:
                g = extract_field_set(gold[z], f)
                p = extract_field_set(pred.get(z, {}), f)
                tp += len(g & p)
                fp += len(p - g)
                fn += len(g - p)
            f1s.append(prf(tp, fp, fn)[2])
        return float(np.mean(f1s))

    lines.append(f"| baseline | {b_all:.4f} | ref | ref | {b_clean:.4f} | ref | {b_flag:.4f} | ref | {c2b(base):.4f} |"
                 if is_dev else f"| baseline | {b_all:.4f} | ref | ref | n/a | n/a | n/a | n/a | {c2b(base):.4f} |")
    details: list[str] = []
    for run in args.runs:
        name, pred = load_run(Path(run))
        if not set(ids) <= set(pred):
            lines.append(f"| `{name}` | incomplete ({len(set(ids) & set(pred))}/{len(ids)} papers) | | | | | | | |")
            continue
        pc = paper_counts(gold, pred, ids)
        a, a_lo, a_hi, a_p = boot(pc, list(range(len(ids))))
        if is_dev:
            c_, c_lo, c_hi, _ = boot(pc, clean)
            f_, f_lo, f_hi, _ = boot(pc, flag)
            tail = (f"{macro_from_sums(pc[clean].sum(axis=0)[None])[0]:.4f} | {c_:+.4f} [{c_lo:+.4f}, {c_hi:+.4f}] | "
                    f"{macro_from_sums(pc[flag].sum(axis=0)[None])[0]:.4f} | {f_:+.4f} [{f_lo:+.4f}, {f_hi:+.4f}]")
        else:
            tail = "n/a | n/a | n/a | n/a"
        lines.append(
            f"| `{name}` | {macro_from_sums(pc.sum(axis=0)[None])[0]:.4f} | {a:+.4f} [{a_lo:+.4f}, {a_hi:+.4f}] | {a_p:.2f} | "
            f"{tail} | {c2b(pred):.4f} |"
        )

        details.append(f"\n## `{name}`\n")
        details.append("### biodiversity_level, per value (TP / FP / FN -> P / R)\n")
        details.append("| value | baseline | rule run | dFP | dFN |")
        details.append("|---|---|---|---:|---:|")
        for lab in LEVELS:
            bt = bf = bn = rt = rf = rn = 0
            for z in ids:
                g = lab in extract_field_set(gold[z], LEVEL_FIELD)
                if lab in extract_field_set(base.get(z, {}), LEVEL_FIELD):
                    bt += g
                    bf += not g
                else:
                    bn += g
                if lab in extract_field_set(pred.get(z, {}), LEVEL_FIELD):
                    rt += g
                    rf += not g
                else:
                    rn += g
            bp, br, _ = prf(bt, bf, bn)
            rp, rr, _ = prf(rt, rf, rn)
            details.append(f"| {lab} | {bt}/{bf}/{bn} -> {bp:.2f}/{br:.2f} | {rt}/{rf}/{rn} -> {rp:.2f}/{rr:.2f} | "
                           f"{rf - bf:+d} | {rn - bn:+d} |")

        vol_b = sum(len(extract_field_set(base.get(z, {}), LEVEL_FIELD)) for z in ids)
        vol_r = sum(len(extract_field_set(pred.get(z, {}), LEVEL_FIELD)) for z in ids)
        vol_g = sum(len(extract_field_set(gold[z], LEVEL_FIELD)) for z in ids)
        over = equal = under = 0
        improved = worsened = sideways = 0
        changed_rows: list[dict] = []
        for z in ids:
            g = extract_field_set(gold[z], LEVEL_FIELD)
            b_ = extract_field_set(base.get(z, {}), LEVEL_FIELD)
            r_ = extract_field_set(pred.get(z, {}), LEVEL_FIELD)
            over += len(r_) > len(g)
            equal += len(r_) == len(g)
            under += len(r_) < len(g)
            if r_ != b_:
                fb, fr = prf(len(g & b_), len(b_ - g), len(g - b_))[2], prf(len(g & r_), len(r_ - g), len(g - r_))[2]
                kind = "improved" if fr > fb + 1e-12 else ("worsened" if fr < fb - 1e-12 else "sideways")
                improved += kind == "improved"
                worsened += kind == "worsened"
                sideways += kind == "sideways"
                changed_rows.append({
                    "paper": z, "bibtex_type": gold[z].get("bibtex_type"), "audit": "flagged" if z in flagged else "clean",
                    "change": kind, "gold": " | ".join(sorted(g)), "baseline": " | ".join(sorted(b_)), "rule_run": " | ".join(sorted(r_)),
                })
        details.append("")
        details.append(f"Emitted level labels: baseline {vol_b}, rule run {vol_r}, gold {vol_g}. "
                       f"Papers over / equal / under gold volume with the rule: {over} / {equal} / {under}.\n")
        details.append("### the other four leaderboard fields\n")
        details.append("| field | baseline F1 (P/R, fp/fn) | rule run F1 (P/R, fp/fn) | dF1 |")
        details.append("|---|---|---|---:|")
        for f in C1_FIELDS:
            if f == LEVEL_FIELD:
                continue
            bt = bf = bn = rt = rf = rn = 0
            for z in ids:
                g = extract_field_set(gold[z], f)
                b_ = extract_field_set(base.get(z, {}), f)
                r_ = extract_field_set(pred.get(z, {}), f)
                bt += len(g & b_)
                bf += len(b_ - g)
                bn += len(g - b_)
                rt += len(g & r_)
                rf += len(r_ - g)
                rn += len(g - r_)
            bp, br, bfl = prf(bt, bf, bn)
            rp, rr, rfl = prf(rt, rf, rn)
            details.append(f"| {f} | {bfl:.3f} ({bp:.2f}/{br:.2f}, {bf}/{bn}) | {rfl:.3f} ({rp:.2f}/{rr:.2f}, {rf}/{rn}) | {rfl - bfl:+.3f} |")
        details.append("")
        details.append(f"### papers whose level set changed: {len(changed_rows)} "
                       f"(improved {improved}, worsened {worsened}, sideways {sideways})\n")
        if args.out:
            csv_path = Path(args.out).with_name(f"{Path(args.out).stem}_{Path(run).name[-28:]}_papers.csv")
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(changed_rows[0].keys()) if changed_rows else ["paper"])
                w.writeheader()
                w.writerows(changed_rows)
            details.append(f"List: `{csv_path.name}`\n")

    lines += details
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
