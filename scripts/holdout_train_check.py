#!/usr/bin/env python3
"""Independent check of C1 combiner rules on TRAIN papers (zero API calls).

EXECUTIVE SUMMARY
  Concept & goal
    The arbiter tables on Dev-100 are a selection experiment: scanning about 30
    cells and keeping the best one overstates its gain (winner's curse). This script
    re-measures the same strategies on papers that were never used for a decision:
    the Holdout-50 Train papers, scored by the same 1-call recipes with
    `--knn-exclude-self` (run directories `*_tr`). The stacker is read from its
    OUT-OF-FOLD rows, so every paper is scored by encoders that never saw it.
  How it works
    Per leaderboard (C1) field it reports TP / FP / FN / P / R / F1 for: the DeepSeek
    run, the Qwen run, the stacker alone, union, intersection, the 2-of-3 majority
    and the stacker-likelihood confidence arbiter; plus the realizable pair-level
    variant "stacker gates the ecosystem_type pairs" (keep an LLM pair only when the
    stacker supports its category; add stacker-only categories without a term).
    Deltas are F1 of the field against the DeepSeek run, with a paired bootstrap
    over the papers.
  Results on the Holdout-50 Train papers (2026-12-11; DeepSeek base C1 0.6442)
    Same picture as on Dev: no strategy beats the DeepSeek run on any C1 field
    (every confidence interval crosses zero or lies below it). The Dev highlight
    "stacker for ecosystem_type.category" does NOT replicate: stacker F1 0.652 vs.
    DeepSeek 0.667 (P 0.71 vs. 0.57, R 0.60 vs. 0.80), and its pair-level
    realisation gives dC1 -0.0027. Two cells are weakly positive here and negative
    on Dev (level union +0.030 F1 here, -0.012 on Dev; species_group union +0.015
    here, -0.018 on Dev) - noise. Takeaway: the category gate was a Dev selection
    artifact (winner's curse over about 30 cells); any per-field source choice must
    be made on Train-side runs, with Dev-100 kept for the final check only.

Usage (from the repo root):
    .venv/bin/python scripts/holdout_train_check.py \
        --ds outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_tr \
        --hu outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_lvlsys2_tr
Writes outputs/offline_arbiter/holdout_train_check.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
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


def load_run(run_dir: Path) -> tuple[str, dict[str, dict]]:
    """Reads <run_id>_predictions.jsonl of a run directory into an id -> record map."""
    hits = glob.glob(str(run_dir / "*_predictions.jsonl"))
    if not hits:
        raise SystemExit(f"no *_predictions.jsonl in {run_dir}")
    out: dict[str, dict] = {}
    for line in Path(hits[0]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return run_dir.name, out


class OofStacker:
    """Mean OUT-OF-FOLD scores + mean Train-OOF thresholds of the stacker encoder suites.

    Only suites named in `STACKER_ENCODERS` are read, so the result does not change
    when unrelated encoder runs appear in outputs/c1_encoders.
    """

    def __init__(self, repo: Path, field: str, train_ids: list[str]):
        mats, thrs, labels = [], [], None
        self.members: list[str] = []  # encoder suites that were really averaged
        for name in STACKER_ENCODERS:
            d = str(repo / f"outputs/c1_encoders/c1_{field}_{name}_5ep")
            hits = glob.glob(d + "/*_dev_scores.npz")
            if not hits:
                continue
            z = np.load(hits[0], allow_pickle=True)
            labs = [str(x) for x in z["labels"]]
            if labels is None:
                labels = labs
                mats.append(np.asarray(z["oof"], dtype=np.float64))
                thrs.append(np.asarray(z["thresholds"], dtype=np.float64))
                self.members.append(name)
                continue
            if set(labs) != set(labels):
                continue
            col = [labs.index(x) for x in labels]
            mats.append(np.asarray(z["oof"], dtype=np.float64)[:, col])
            thrs.append(np.asarray(z["thresholds"], dtype=np.float64)[col])
            self.members.append(name)
        self.ok = bool(mats)
        if not self.ok:
            return
        # The encoder suite writes OOF rows in sorted Train-id order.
        self.row = {zid: i for i, zid in enumerate(sorted(train_ids))}
        self.scores = np.mean(mats, axis=0)
        self.thr = np.mean(thrs, axis=0)
        self.col = {lab: j for j, lab in enumerate(labels)}
        self.labels = labels

    def score(self, zid: str, label: str) -> float:
        if not self.ok or zid not in self.row or label not in self.col:
            return NEUTRAL
        return float(self.scores[self.row[zid], self.col[label]])

    def voted(self, zid: str, prefix: str | None = None) -> set[str]:
        if not self.ok or zid not in self.row:
            return set()
        i = self.row[zid]
        return {lab for lab in self.labels if (prefix is None or lab.startswith(prefix))
                and self.scores[i, self.col[lab]] >= self.thr[self.col[lab]]}


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def counts(sets_by_paper: dict[str, set[str]], gold: dict, ids: list[str], field: str) -> np.ndarray:
    arr = np.zeros((len(ids), 3), dtype=np.float64)
    for i, z in enumerate(ids):
        g = extract_field_set(gold[z], field)
        p = sets_by_paper[z]
        arr[i] = (len(g & p), len(p - g), len(g - p))
    return arr


def f1_from_sums(s: np.ndarray) -> np.ndarray:
    tp, fp, fn = s[..., 0], s[..., 1], s[..., 2]
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-9), 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ds", required=True, help="Run directory of the DeepSeek *_tr run")
    parser.add_argument("--hu", required=True, help="Run directory of the Qwen *_tr run")
    parser.add_argument("--out-dir", default="outputs/offline_arbiter")
    args = parser.parse_args()

    gold: dict[str, dict] = {}
    for line in (REPO_ROOT / "data/gold/train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            gold[rec["zotitem_ptr_id"]] = rec
    _, a = load_run(Path(args.ds))
    _, b = load_run(Path(args.hu))
    ids = sorted(set(a) & set(b))
    train_ids = sorted(gold)

    stack = {f: OofStacker(REPO_ROOT, f, train_ids)
             for f in ("habitat", "biodiversity_level", "ecosystem_type", "species_group")}
    prefix_of = {"ecosystem_type.category": "CAT::", "ecosystem_type.term": "TERM::"}
    strip = lambda lab: lab.split("::", 1)[1] if "::" in lab else lab  # noqa: E731

    def score(field: str, z: str, lab: str) -> float:
        if field in prefix_of:
            return stack["ecosystem_type"].score(z, prefix_of[field] + lab)
        return stack[field.split(".")[-1]].score(z, lab)

    def voted(field: str, z: str) -> set[str]:
        if field in prefix_of:
            return {strip(x) for x in stack["ecosystem_type"].voted(z, prefix_of[field])}
        return stack[field.split(".")[-1]].voted(z)

    base_c = np.zeros((len(ids), len(C1_FIELDS), 3), dtype=np.float64)
    for i, z in enumerate(ids):
        for j, f in enumerate(C1_FIELDS):
            g = extract_field_set(gold[z], f)
            p = extract_field_set(a.get(z, {}), f)
            base_c[i, j] = (len(g & p), len(p - g), len(g - p))
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    sums_base = base_c[draws].sum(axis=1)
    base_c1 = f1_from_sums(sums_base).mean(axis=1)

    lines: list[str] = [f"# Independent check on {len(ids)} Train papers (zero API calls)\n",
                        "DeepSeek and Qwen 1-call recipes with `--knn-exclude-self`; stacker = OUT-OF-FOLD "
                        "scores with Train-OOF thresholds. Deltas are field-F1 against the DeepSeek run with a "
                        f"paired bootstrap ({N_BOOT} draws); dC1 is the leaderboard delta of changing this field only.\n",
                        "Stacker encoder suites averaged per field (pinned, `STACKER_ENCODERS`): "
                        + "; ".join(f"{name} = {', '.join(stack[key].members)}"
                                    for name, key in (("habitat", "habitat"), ("level", "biodiversity_level"),
                                                      ("ecosystem_type", "ecosystem_type"),
                                                      ("species_group", "species_group"))) + ".\n"]

    for field in C1_FIELDS:
        j = C1_FIELDS.index(field)
        A = {z: extract_field_set(a.get(z, {}), field) for z in ids}
        B = {z: extract_field_set(b.get(z, {}), field) for z in ids}
        G = {z: extract_field_set(gold[z], field) for z in ids}
        S = {z: voted(field, z) for z in ids}
        variants: dict[str, dict[str, set[str]]] = {
            "DeepSeek (DS)": A,
            "Qwen (QW)": B,
            "Stacker (OOF)": S,
            "Union DS|QW": {z: A[z] | B[z] for z in ids},
            "Intersection DS&QW": {z: A[z] & B[z] for z in ids},
            "2-of-3 (DS, QW, stacker)": {z: {lab for lab in A[z] | B[z] | S[z]
                                             if (lab in A[z]) + (lab in B[z]) + (lab in S[z]) >= 2} for z in ids},
        }
        conf: dict[str, set[str]] = {}
        for z in ids:
            universe = A[z] | B[z] | G[z] | set(S[z])
            cands = [A[z], B[z], A[z] & B[z], A[z] | B[z]]
            best_i, best_ll = 0, -1e9
            for i_c, c in enumerate(cands):
                ll = np.mean([score(field, z, lab) if lab in c else 1.0 - score(field, z, lab) for lab in universe])
                if ll > best_ll + 1e-12:
                    best_i, best_ll = i_c, ll
            conf[z] = cands[best_i]
        variants["Confidence arbiter (stacker likelihood)"] = conf

        # Realizable pair-level variant: the stacker gates the ecosystem_type pairs.
        if field in prefix_of:
            gated: dict[str, set[str]] = {}
            for z in ids:
                sc = {strip(x) for x in stack["ecosystem_type"].voted(z, "CAT::")}
                pl = [(str(e.get("category") or "").strip(), str(e.get("term") or "").strip())
                      for e in (a.get(z, {}) or {}).get("ecosystem_type") or [] if isinstance(e, dict)]
                keep = [p for p in pl if p[0] in sc]
                keep += [(c, "") for c in sorted(sc - {c for c, _ in pl})]
                gated[z] = {p[0] if field.endswith("category") else p[1] for p in keep} - {""}
            variants["Stacker gates the pairs (DS pairs + stacker categories)"] = gated

        lines += [f"## `{field}`\n", "| strategy | TP | FP | FN | Precision | Recall | F1 | dF1 | dC1 [95% CI] | P(dC1>0) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
        ds_f1 = 0.0
        for name, sets in variants.items():
            c = counts(sets, gold, ids, field)
            tp, fp, fn = (int(v) for v in c.sum(axis=0))
            p, r, f = prf(tp, fp, fn)
            if name.startswith("DeepSeek"):
                ds_f1 = f
                lines.append(f"| {name} | {tp} | {fp} | {fn} | {p:.2f} | {r:.2f} | {f:.3f} | ref | ref | ref |")
                continue
            sums_v = sums_base.copy()
            sums_v[:, j, :] = c[draws].sum(axis=1)
            d = f1_from_sums(sums_v).mean(axis=1) - base_c1
            lo, hi = np.percentile(d, [2.5, 97.5])
            lines.append(f"| {name} | {tp} | {fp} | {fn} | {p:.2f} | {r:.2f} | {f:.3f} | {f - ds_f1:+.3f} | "
                         f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {(d > 0).mean():.2f} |")
        lines.append("")

        # Agreement structure (pre-registered dimension "shared errors"): on how many
        # labels do both runs decide the same way, and how often are both wrong?
        agree: dict[str, int] = {k: 0 for k in (
            "both emit, gold yes", "both emit, gold NO (agree, both wrong)", "only DS, gold yes",
            "only DS, gold no", "only QW, gold yes", "only QW, gold no", "neither emits, gold yes (shared miss)")}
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
        n_same = sum(1 for z in ids if A[z] == B[z])
        n_same_ok = sum(1 for z in ids if A[z] == B[z] == G[z])
        ds_err = agree["both emit, gold NO (agree, both wrong)"] + agree["only DS, gold no"] \
            + agree["neither emits, gold yes (shared miss)"] + agree["only QW, gold yes"]
        shared_err = agree["both emit, gold NO (agree, both wrong)"] + agree["neither emits, gold yes (shared miss)"]
        lines.append("| label case | count |")
        lines.append("|---|---:|")
        for k, v in agree.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")
        lines.append(f"Identical DS/QW sets on **{n_same} of {len(ids)}** papers ({n_same_ok} correct, "
                     f"{n_same - n_same_ok} both wrong). DS errors shared with QW: "
                     f"**{shared_err} of {ds_err}**.\n")

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "holdout_train_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir / 'holdout_train_check.md'}")


if __name__ == "__main__":
    main()
