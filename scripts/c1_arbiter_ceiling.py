#!/usr/bin/env python3
"""C1 arbiter ceiling: how much can ANY combiner of DeepSeek, Qwen and the encoder
stacker gain on the five leaderboard fields? (zero API calls)

EXECUTIVE SUMMARY
  Concept & goal
    A label-level arbiter between the two flagships is only worth building if two
    conditions hold: (1) the providers DISAGREE on many C1 labels, and (2) the
    disagreements contain enough correct answers on one side. This script measures
    both, per leaderboard (C1) field, and adds ORACLE bounds: the best any arbiter
    could do that may only choose between the existing outputs. If the oracle gain
    is small, no arbiter - free or paid - can close the gap to Group 9.
  How it works
    Per C1 field and Dev paper the label sets of the DeepSeek flagship (DS), the
    Qwen flagship (QW) and the train-OOF-thresholded encoder stacker are combined:
      union, intersection, 2-of-3 majority, a confidence arbiter (the candidate set
      DS / QW / intersection / union with the highest mean stacker likelihood), and
      four oracles (better of DS/QW; best of five candidates; gold subset of the
      union; gold subset of union + stacker).
    Every strategy is reported with TP / FP / FN / P / R / F1 and its C1 delta with a
    paired bootstrap over the 100 Dev papers. A second table counts on how many
    labels both providers agree while both are wrong (shared false positives and
    shared misses), and a third splits the DeepSeek errors into "shared with Qwen"
    vs "DeepSeek only" x "audit-clean" vs "audit-flagged" paper. Nothing is fitted
    on Dev: the stacker thresholds are the stored Train-OOF thresholds.
  Results on Dev Set (2026-12-11, DeepSeek flagship C1 0.7013 / C1+C2b 0.5518 / Micro 0.5533)
    Identical DS/QW label sets on 81 / 74 / 97 / 90 / 78 of 100 papers (habitat,
    level, category, term, species_group). 192 of the 251 DeepSeek C1 errors (76 %)
    are made by Qwen in the same way (98 shared false labels, 94 shared misses).
    No realizable combiner beats DeepSeek: every union / intersection / 2-of-3 /
    confidence-arbiter cell lies within +-0.004 C1 of zero, except "stacker alone"
    on ecosystem_type.category (+0.0124 C1, P 0.97); its pair-level realisation
    ("stacker gates the pairs") reaches +0.0171 (flagship 0.7013 -> 0.7182, g10_9
    0.7090 -> 0.7259). Oracles: choosing the better provider per paper is worth
    +0.017 C1 in total over all five fields; a perfect label filter over
    DS | QW | stacker would be worth +0.192 (C1 0.894). The headroom is in
    FILTERING, not in choosing between providers, and the stacker cannot separate
    true from false labels. The category cell did NOT replicate on the independent
    Train holdout (scripts/holdout_train_check.py), so it is a Dev selection
    artifact and was not adopted.

Usage (from the repo root):
    .venv/bin/python scripts/c1_arbiter_ceiling.py \
        --a outputs/architectures/ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm/<id>_predictions.jsonl \
        --b outputs/architectures/qwen27b_lvlsys2_post_oofmeta_hab_hier_ecoterm/<id>_predictions.jsonl
Writes outputs/offline_arbiter/c1_arbiter_ceiling.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

# BIO_REPO lets a scratch copy (outside the repo, e.g. ~/sft/) run against the checkout.
REPO_ROOT = Path(os.environ.get("BIO_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import C1_FIELDS, extract_field_set  # noqa: E402

N_BOOT = 2000
NEUTRAL = 0.05  # stacker score assumed for labels the stacker has no column for

# Encoder suites the real stacker draws from (scripts/c1_oof_meta_stacker.py,
# ENCODER_CANDIDATES). Pinned on purpose: a plain name glob also catches suites that
# are not stacker members (the e5_large runs), and every stacker number would then
# depend on whatever happens to be in outputs/c1_encoders.
STACKER_ENCODERS = (
    "e5_base_firstpages", "e5_base_grobid", "e5_small_firstpages", "e5_small_grobid",
    "gbert_base_firstpages", "gbert_base_grobid", "mdeberta_v3_firstpages", "mdeberta_v3_grobid",
)


def load_jsonl_map(path: Path) -> dict[str, dict]:
    """Reads a JSONL file into an id -> record map."""
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return out


def field_set(rec: dict, field: str) -> set[str]:
    return extract_field_set(rec, field)


class Stacker:
    """Mean dev scores + mean Train-OOF thresholds of the stacker encoder suites of one field.

    Only suites named in `STACKER_ENCODERS` are read, so the result does not change
    when unrelated encoder runs appear in outputs/c1_encoders.
    """

    def __init__(self, repo: Path, field: str):
        mats, thrs, labels, dev_ids = [], [], None, None
        self.members: list[str] = []  # encoder suites that were really averaged
        for name in STACKER_ENCODERS:
            d = str(repo / f"outputs/c1_encoders/c1_{field}_{name}_5ep")
            hits = glob.glob(d + "/*_dev_scores.npz")
            if not hits:
                continue
            z = np.load(hits[0], allow_pickle=True)
            labs = [str(x) for x in z["labels"]]
            ids = [str(x) for x in z["dev_ids"]]
            if labels is None:
                labels, dev_ids = labs, ids
                mats.append(np.asarray(z["dev_scores"], dtype=np.float64))
                thrs.append(np.asarray(z["thresholds"], dtype=np.float64))
                self.members.append(name)
                continue
            if set(labs) != set(labels) or set(ids) != set(dev_ids):
                continue
            col = [labs.index(x) for x in labels]
            row = {zid: i for i, zid in enumerate(ids)}
            mats.append(np.asarray(z["dev_scores"], dtype=np.float64)[np.ix_([row[x] for x in dev_ids], col)])
            thrs.append(np.asarray(z["thresholds"], dtype=np.float64)[col])
            self.members.append(name)
        self.ok = bool(mats)
        if not self.ok:
            return
        self.scores = np.mean(mats, axis=0)
        self.thr = np.mean(thrs, axis=0)
        self.row = {zid: i for i, zid in enumerate(dev_ids)}
        self.col = {lab: j for j, lab in enumerate(labels)}
        self.labels = labels

    def score(self, zid: str, label: str) -> float:
        if not self.ok or zid not in self.row or label not in self.col:
            return NEUTRAL
        return float(self.scores[self.row[zid], self.col[label]])

    def vote(self, zid: str, label: str) -> bool:
        if not self.ok or zid not in self.row or label not in self.col:
            return False
        j = self.col[label]
        return bool(self.scores[self.row[zid], j] >= self.thr[j])

    def voted(self, zid: str, prefix: str | None = None) -> set[str]:
        if not self.ok or zid not in self.row:
            return set()
        i = self.row[zid]
        return {lab for lab in self.labels if (prefix is None or lab.startswith(prefix))
                and self.scores[i, self.col[lab]] >= self.thr[self.col[lab]]}


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def counts_of(sets_by_paper: dict[str, set[str]], gold: dict, ids: list[str], field: str) -> np.ndarray:
    """(papers x [tp, fp, fn]) of one field."""
    arr = np.zeros((len(ids), 3), dtype=np.float64)
    for i, z in enumerate(ids):
        g = field_set(gold[z], field)
        p = sets_by_paper[z]
        arr[i] = (len(g & p), len(p - g), len(g - p))
    return arr


def f1_from_sums(s: np.ndarray) -> np.ndarray:
    tp, fp, fn = s[..., 0], s[..., 1], s[..., 2]
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-9), 0.0)


def flagged_ids(repo: Path) -> set[str]:
    """Paper ids marked in the 'Flagged Papers' section of the Dev-100 audit table."""
    text = (repo / "docs/dev_100_paper_audit_table.md").read_text(encoding="utf-8")
    m = re.search(r"## Flagged Papers.*?\n(.*?)(?:\n## |\Z)", text, re.S)
    out: set[str] = set()
    if m:
        for line in m.group(1).splitlines():
            mm = re.match(r"\|\s*`([A-Z0-9]{8})`\s*\|", line)
            if mm:
                out.add(mm.group(1))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="DeepSeek flagship predictions")
    parser.add_argument("--b", required=True, help="Qwen flagship predictions")
    parser.add_argument("--out-dir", default="outputs/offline_arbiter")
    args = parser.parse_args()

    gold = load_jsonl_map(REPO_ROOT / "data/gold/dev.jsonl")
    ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    a = load_jsonl_map(REPO_ROOT / args.a)
    b = load_jsonl_map(REPO_ROOT / args.b)
    flagged = flagged_ids(REPO_ROOT)

    stack = {
        "habitat": Stacker(REPO_ROOT, "habitat"),
        "biodiversity_level": Stacker(REPO_ROOT, "biodiversity_level"),
        "ecosystem_type": Stacker(REPO_ROOT, "ecosystem_type"),
        "taxa.species_group": Stacker(REPO_ROOT, "species_group"),
    }
    prefix_of = {"ecosystem_type.category": "CAT::", "ecosystem_type.term": "TERM::"}
    strip = lambda lab: lab.split("::", 1)[1] if "::" in lab else lab  # noqa: E731

    def stack_labels(field: str) -> list[str]:
        if field in ("ecosystem_type.category", "ecosystem_type.term"):
            return [strip(x) for x in stack["ecosystem_type"].labels if x.startswith(prefix_of[field])]
        return list(stack[field].labels)

    def score(field: str, z: str, lab: str) -> float:
        if field in prefix_of:
            return stack["ecosystem_type"].score(z, prefix_of[field] + lab)
        return stack[field].score(z, lab)

    def vote(field: str, z: str, lab: str) -> bool:
        if field in prefix_of:
            return stack["ecosystem_type"].vote(z, prefix_of[field] + lab)
        return stack[field].vote(z, lab)

    def voted(field: str, z: str) -> set[str]:
        if field in prefix_of:
            return {strip(x) for x in stack["ecosystem_type"].voted(z, prefix_of[field])}
        return stack[field].voted(z)

    # Per-paper base counts of DeepSeek for the paired bootstrap of the C1 delta.
    base_c = np.zeros((len(ids), len(C1_FIELDS), 3), dtype=np.float64)
    for i, z in enumerate(ids):
        for j, f in enumerate(C1_FIELDS):
            g = field_set(gold[z], f)
            p = field_set(a.get(z, {}), f)
            base_c[i, j] = (len(g & p), len(p - g), len(g - p))
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    sums_base = base_c[draws].sum(axis=1)  # (N_BOOT, fields, 3)
    base_c1 = f1_from_sums(sums_base).mean(axis=1)

    lines: list[str] = ["# C1 arbiter ceiling (zero API calls)\n",
                        "DS = DeepSeek-4.1 flagship, QW = Qwen3.6-27B flagship, stacker = encoder ensemble with its "
                        "Train-OOF thresholds. Each strategy replaces ONE leaderboard field; the C1 delta carries a "
                        f"paired bootstrap over the 100 Dev papers ({N_BOOT} draws). Audit-flagged papers: {len(flagged & set(ids))}.\n",
                        "Stacker encoder suites averaged per field (pinned, `STACKER_ENCODERS`): "
                        + "; ".join(f"{name} = {', '.join(stack[key].members)}"
                                    for name, key in (("habitat", "habitat"), ("level", "biodiversity_level"),
                                                      ("ecosystem_type", "ecosystem_type"),
                                                      ("species_group", "taxa.species_group")))
                        + ".\n"]
    summary_rows: list[str] = []

    for field in C1_FIELDS:
        j = C1_FIELDS.index(field)
        A = {z: field_set(a.get(z, {}), field) for z in ids}
        B = {z: field_set(b.get(z, {}), field) for z in ids}
        G = {z: field_set(gold[z], field) for z in ids}
        S = {z: voted(field, z) for z in ids}
        labs = stack_labels(field)

        variants: dict[str, dict[str, set[str]]] = {
            "DeepSeek (DS)": A,
            "Qwen (QW)": B,
            "Stacker": S,
            "Union DS|QW": {z: A[z] | B[z] for z in ids},
            "Intersection DS&QW": {z: A[z] & B[z] for z in ids},
            "2-of-3 (DS, QW, stacker)": {
                z: {lab for lab in A[z] | B[z] | S[z]
                    if (lab in A[z]) + (lab in B[z]) + (lab in S[z]) >= 2} for z in ids},
        }

        def paper_f1(p: set[str], z: str) -> float:
            return prf(len(G[z] & p), len(p - G[z]), len(G[z] - p))[2]

        def oracle(z: str, cands: list[set[str]], prefer_first: bool) -> set[str]:
            best, best_f = cands[0], -1.0
            for c in cands:
                f = paper_f1(c, z)
                if f > best_f + 1e-12:
                    best, best_f = c, f
            return best

        conf: dict[str, set[str]] = {}
        pick_counter: dict[str, int] = {}
        for z in ids:
            universe = A[z] | B[z] | G[z] | set(labs)
            cands = [A[z], B[z], A[z] & B[z], A[z] | B[z]]
            names = ["DS", "QW", "intersection", "union"]
            best_i, best_ll = 0, -1e9
            for i_c, c in enumerate(cands):
                ll = np.mean([score(field, z, lab) if lab in c else 1.0 - score(field, z, lab) for lab in universe])
                if ll > best_ll + 1e-12:
                    best_i, best_ll = i_c, ll
            conf[z] = cands[best_i]
            pick_counter[names[best_i]] = pick_counter.get(names[best_i], 0) + 1
            # an empty universe cannot happen for these fields, but keep the likelihood defined
        variants["Confidence arbiter (stacker likelihood)"] = conf
        variants["ORACLE better of DS/QW"] = {z: oracle(z, [A[z], B[z]], True) for z in ids}
        variants["ORACLE best of 5 candidates"] = {
            z: oracle(z, [A[z], B[z], A[z] & B[z], A[z] | B[z], S[z]], True) for z in ids}
        variants["ORACLE gold subset of DS|QW"] = {z: G[z] & (A[z] | B[z]) for z in ids}
        variants["ORACLE gold subset of DS|QW|stacker"] = {z: G[z] & (A[z] | B[z] | S[z]) for z in ids}

        lines += [f"## `{field}`\n"]
        lines.append("| strategy | TP | FP | FN | Precision | Recall | F1 | dC1 [95% CI] | P(dC1>0) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|")
        ds_f1 = None
        for name, sets in variants.items():
            c = counts_of(sets, gold, ids, field)
            tp, fp, fn = (int(v) for v in c.sum(axis=0))
            p, r, f = prf(tp, fp, fn)
            if name.startswith("DeepSeek"):
                ds_f1 = f
                lines.append(f"| {name} | {tp} | {fp} | {fn} | {p:.2f} | {r:.2f} | {f:.3f} | ref | ref |")
                continue
            sums_v = sums_base.copy()
            sums_v[:, j, :] = c[draws].sum(axis=1)
            d = f1_from_sums(sums_v).mean(axis=1) - base_c1
            lo, hi = np.percentile(d, [2.5, 97.5])
            lines.append(f"| {name} | {tp} | {fp} | {fn} | {p:.2f} | {r:.2f} | {f:.3f} | "
                         f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {(d > 0).mean():.2f} |")
            if not name.startswith("ORACLE"):
                summary_rows.append((field, name, f, d.mean(), (d > 0).mean()))
            else:
                summary_rows.append((field, name, f, d.mean(), float("nan")))
        lines.append("")
        lines.append(f"Confidence arbiter picks: " + ", ".join(f"{k} x{n}" for k, n in sorted(pick_counter.items())) + "\n")

        # ---- agreement structure: do the providers disagree, and who is right? ----
        agree = {k: 0 for k in ("both emit, gold yes", "both emit, gold NO (agree, both wrong)",
                                "only DS, gold yes", "only DS, gold no", "only QW, gold yes",
                                "only QW, gold no", "neither emits, gold yes (shared miss)")}
        for z in ids:
            for lab in G[z] | A[z] | B[z]:
                in_a, in_b, in_g = lab in A[z], lab in B[z], lab in G[z]
                if in_a and in_b:
                    agree["both emit, gold yes" if in_g else "both emit, gold NO (agree, both wrong)"] += 1
                elif in_a:
                    agree["only DS, gold yes" if in_g else "only DS, gold no"] += 1
                elif in_b:
                    agree["only QW, gold yes" if in_g else "only QW, gold no"] += 1
                elif in_g:
                    agree["neither emits, gold yes (shared miss)"] += 1
        same = [z for z in ids if A[z] == B[z]]
        same_ok = sum(1 for z in same if A[z] == G[z])
        diff = [z for z in ids if A[z] != B[z]]
        ds_better = sum(1 for z in diff if paper_f1(A[z], z) > paper_f1(B[z], z) + 1e-12)
        qw_better = sum(1 for z in diff if paper_f1(B[z], z) > paper_f1(A[z], z) + 1e-12)
        lines.append("| label case | count |")
        lines.append("|---|---:|")
        for k, v in agree.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")
        lines.append(f"Papers with identical DS/QW sets: **{len(same)}** (of which correct: {same_ok}, "
                     f"both wrong: {len(same) - same_ok}). Different sets: {len(diff)} "
                     f"(DS better {ds_better}, QW better {qw_better}, tie {len(diff) - ds_better - qw_better}).\n")

        # ---- DeepSeek error decomposition: shared with Qwen vs DS-only x audit flag ----
        dec = {k: 0 for k in ("FP shared with QW, clean paper", "FP shared with QW, flagged paper",
                              "FP DS-only, clean paper", "FP DS-only, flagged paper",
                              "FN shared with QW, clean paper", "FN shared with QW, flagged paper",
                              "FN DS-only, clean paper", "FN DS-only, flagged paper")}
        for z in ids:
            paper = "flagged paper" if z in flagged else "clean paper"
            for lab in A[z] - G[z]:
                dec[f"FP {'shared with QW' if lab in B[z] else 'DS-only'}, {paper}"] += 1
            for lab in G[z] - A[z]:
                dec[f"FN {'shared with QW' if lab not in B[z] else 'DS-only'}, {paper}"] += 1
        lines.append("| DeepSeek error | count |")
        lines.append("|---|---:|")
        for k, v in dec.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")

    lines += ["## Overview: non-oracle strategies, dC1 per field\n"]
    lines.append("| strategy | " + " | ".join(f.split(".")[-1][:8] for f in C1_FIELDS) + " |")
    lines.append("|---|" + "---:|" * len(C1_FIELDS))
    for strat in ("Qwen (QW)", "Stacker", "Union DS|QW", "Intersection DS&QW", "2-of-3 (DS, QW, stacker)",
                  "Confidence arbiter (stacker likelihood)", "ORACLE better of DS/QW", "ORACLE best of 5 candidates",
                  "ORACLE gold subset of DS|QW", "ORACLE gold subset of DS|QW|stacker"):
        cells = []
        for f in C1_FIELDS:
            hit = [r for r in summary_rows if r[0] == f and r[1] == strat]
            cells.append(f"{hit[0][3]:+.4f}" if hit else "")
        lines.append(f"| {strat} | " + " | ".join(cells) + " |")
    lines.append("")

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "c1_arbiter_ceiling.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir / 'c1_arbiter_ceiling.md'}")


if __name__ == "__main__":
    main()
