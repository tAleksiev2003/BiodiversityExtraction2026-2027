#!/usr/bin/env python3
"""Offline label-level arbiter between the two flagship providers (zero API calls).

EXECUTIVE SUMMARY
  Concept & goal
    The DeepSeek-4.1 flagship (A) and the Qwen3.6-27B flagship (B) disagree on a
    subset of Dev-100 papers. Before spending LLM calls on an arbiter, this script
    measures which combiner wins PER FIELD if the disagreement is resolved without
    a third model: union (recall mode), intersection (precision mode), and a 2-of-3
    majority vote in which the third voter is the trained encoder stacker with its
    Train-OOF-calibrated per-label thresholds.
  How it works
    Only the field under test is replaced in A; every other field stays the flagship's.
    Enum lists (habitat, biodiversity_level) and pair lists (ecosystem_type,
    ecosystem_service) are combined as label sets / (category, term) pairs; taxa are
    combined as ENTRIES because species_group, scientific_name and german_name are
    scored on the same entry list. Point estimates come from the official evaluator;
    every C1 delta carries a paired bootstrap over the 100 Dev papers (paper-level
    resampling, 2000 draws), so "gain" and "noise" can be told apart.
    The stacker score of a field is the mean of its finished encoder matrices in
    `outputs/c1_encoders/`, aligned by label name; the vote threshold is the mean of
    the stored Train-OOF thresholds. Nothing is fitted on Dev.
  Caveat
    Choosing one combiner per field from this table IS a Dev-informed choice. The
    bootstrap says how stable a cell is; a recipe picked here must be re-checked on
    the extra-dev papers before it goes into a submission.
  Results on Dev Set (2026-12-11, DS flagship vs Qwen flagship)
    C1 0.7013 / C1+C2b 0.5518 / Micro 0.5533 (base). No combiner beats the base on C1:
    habitat, every variant within +-0.003; biodiversity_level union -0.0025 (bootstrap
    interval entirely below zero), intersection -0.0086, 2-of-3 vote -0.0005 (level F1
    0.506 -> 0.504: it trades 17 false labels for 6 missed ones); ecosystem_type
    intersection +0.0013 (inside noise); taxa union -0.004, intersection -0.020.
    The single positive cell is services from Qwen: service category F1 0.375 -> 0.625,
    C1 unchanged, C1+C2b +0.041. That donor is already part of g10_9.
    Takeaway: a third (LLM) arbiter would resolve the same disagreements without new
    information, so it is deprioritized; the name fields are C2b-only and unions hurt.

Usage (from the repo root):
    .venv/bin/python scripts/offline_provider_arbiter.py \
        --a outputs/architectures/ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm/<id>_predictions.jsonl \
        --b outputs/architectures/qwen27b_lvlsys2_post_oofmeta_hab_hier_ecoterm/<id>_predictions.jsonl
Writes outputs/offline_arbiter/arbiter_report.md.
"""
from __future__ import annotations

import argparse
import copy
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

from src.evaluation.evaluator import ALL_EVAL_FIELDS, C1_FIELDS, evaluate_predictions, extract_field_set  # noqa: E402

C1_IDX = [ALL_EVAL_FIELDS.index(f) for f in C1_FIELDS]
TAXA_SUBS = ("species_group", "scientific_name", "german_name")
N_BOOT = 2000
# Encoder suites the real stacker draws from (scripts/c1_oof_meta_stacker.py,
# ENCODER_CANDIDATES). Pinned so that the numbers do not depend on which encoder runs
# happen to be in outputs/c1_encoders (the e5_large runs are not stacker members).
STACKER_ENCODERS = (
    "e5_base_firstpages", "e5_base_grobid", "e5_small_firstpages", "e5_small_grobid",
    "gbert_base_firstpages", "gbert_base_grobid", "mdeberta_v3_firstpages", "mdeberta_v3_grobid",
)


def load_jsonl_map(path: Path) -> dict[str, dict]:
    """Reads a predictions JSONL file into an id -> record map."""
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return out


def nrm(value: object) -> str:
    """Lower-cased, whitespace-collapsed key for taxa entry matching."""
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def pairs(rec: dict, field: str) -> set[tuple[str, str]]:
    """(category, term) pairs of an ecosystem_type / ecosystem_service list."""
    return {
        (str(e.get("category") or "").strip(), str(e.get("term") or "").strip())
        for e in rec.get(field) or []
        if isinstance(e, dict)
    }


def set_pairs(rec: dict, field: str, value: set[tuple[str, str]]) -> None:
    rec[field] = [{"category": c, "term": (t or None)} for c, t in sorted(value)]


def taxa_key(t: dict) -> tuple[str, str, str]:
    return (nrm(t.get("species_group")), nrm(t.get("scientific_name")), nrm(t.get("german_name")))


def load_stacker(field: str, repo: Path) -> tuple[list[str], list[str], np.ndarray, np.ndarray] | None:
    """Mean dev scores + mean Train-OOF thresholds of the stacker encoder suites of a field.

    Only suites named in `STACKER_ENCODERS` are read, so the result does not change
    when unrelated encoder runs appear in outputs/c1_encoders.

    Returns (dev_ids, labels, scores[100 x L], thresholds[L]) or None when no encoder
    published dev scores for the field.
    """
    mats, thrs, labels, dev_ids = [], [], None, None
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
            continue
        if set(labs) != set(labels) or set(ids) != set(dev_ids):
            continue  # only average encoders with an identical label / paper layout
        col = [labs.index(x) for x in labels]
        row = {zid: i for i, zid in enumerate(ids)}
        rows = [row[zid] for zid in dev_ids]
        mats.append(np.asarray(z["dev_scores"], dtype=np.float64)[np.ix_(rows, col)])
        thrs.append(np.asarray(z["thresholds"], dtype=np.float64)[col])
    if not mats:
        return None
    return dev_ids, labels, np.mean(mats, axis=0), np.mean(thrs, axis=0)


class Support:
    """Train-OOF-thresholded stacker vote for one enum field."""

    def __init__(self, field: str, repo: Path):
        loaded = load_stacker(field, repo)
        self.ok = loaded is not None
        if loaded is None:
            return
        dev_ids, self.labels, self.scores, self.thr = loaded
        self.row = {zid: i for i, zid in enumerate(dev_ids)}
        self.col = {lab: j for j, lab in enumerate(self.labels)}

    def vote(self, zid: str, label: str) -> bool:
        """True when the stacker's calibrated score says 'yes' for this label."""
        if not self.ok or zid not in self.row or label not in self.col:
            return False
        i, j = self.row[zid], self.col[label]
        return bool(self.scores[i, j] >= self.thr[j])


def per_paper_counts(gold: dict, pred: dict, ids: list[str]) -> np.ndarray:
    """(papers x fields x [tp, fp, fn]) - the input of the paired bootstrap."""
    arr = np.zeros((len(ids), len(ALL_EVAL_FIELDS), 3), dtype=np.float64)
    for i, z in enumerate(ids):
        for j, f in enumerate(ALL_EVAL_FIELDS):
            g = extract_field_set(gold[z], f)
            p = extract_field_set(pred.get(z, {}), f)
            arr[i, j] = (len(g & p), len(p - g), len(g - p))
    return arr


def macro(arr: np.ndarray, field_idx: list[int]) -> float:
    """Macro-F1 over the given fields from summed TP/FP/FN (corpus arithmetic)."""
    s = arr.sum(axis=0)
    tp, fp, fn = s[:, 0], s[:, 1], s[:, 2]
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-9), 0.0)
    return float(f1[field_idx].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="DeepSeek flagship predictions (base)")
    parser.add_argument("--b", required=True, help="Qwen flagship predictions (donor)")
    parser.add_argument("--out-dir", default="outputs/offline_arbiter")
    args = parser.parse_args()

    gold = load_jsonl_map(REPO_ROOT / "data/gold/dev.jsonl")
    ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    id_set = set(ids)
    a = load_jsonl_map(REPO_ROOT / args.a)
    b = load_jsonl_map(REPO_ROOT / args.b)

    sup = {f: Support(f, REPO_ROOT) for f in ("habitat", "biodiversity_level", "ecosystem_type", "species_group")}
    lines: list[str] = ["# Offline provider arbiter (zero API calls)\n",
                        "A = DeepSeek-4.1 flagship (base), B = Qwen3.6-27B flagship (donor). Only the field under "
                        "test is replaced in A. Deltas carry a paired bootstrap over the 100 Dev papers "
                        f"({N_BOOT} draws).\n"]
    lines.append("Stacker voters available: " + ", ".join(
        f"{f}={'yes (' + str(len(s.labels)) + ' labels)' if s.ok else 'no'}" for f, s in sup.items()) + "\n")

    base_counts = per_paper_counts(gold, a, ids)
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    boot_base_c1 = np.array([macro(base_counts[d], C1_IDX) for d in draws])
    boot_base_all = np.array([macro(base_counts[d], list(range(len(ALL_EVAL_FIELDS)))) for d in draws])

    def report(title: str, field_filter: list[str], variants: dict[str, dict]) -> None:
        """Prints one table: every variant's official per-field metrics + bootstrap CIs."""
        lines.append(f"## {title}\n")
        lines.append("| variant | " + " | ".join(field_filter) + " | C1 | dC1 [95% CI] | P(dC1>0) | dC1+C2b |")
        lines.append("|---|" + "---:|" * len(field_filter) + "---:|---|---:|---:|")
        m0 = evaluate_predictions(gold, a, filter_ids=id_set)
        row = ["A (DeepSeek flagship)"] + [
            f"{m0['fields'][f]['f1']:.3f} (P{m0['fields'][f]['precision']:.2f}/R{m0['fields'][f]['recall']:.2f} "
            f"fp{m0['fields'][f]['fp']}/fn{m0['fields'][f]['fn']})" for f in field_filter]
        row += [f"{m0['c1_macro_f1']:.4f}", "ref", "ref", f"{m0['c2b_macro_f1']:.4f}"]
        lines.append("| " + " | ".join(row) + " |")
        for name, pred in variants.items():
            m = evaluate_predictions(gold, pred, filter_ids=id_set)
            c = per_paper_counts(gold, pred, ids)
            d_c1 = np.array([macro(c[d], C1_IDX) for d in draws]) - boot_base_c1
            d_all = np.array([macro(c[d], list(range(len(ALL_EVAL_FIELDS)))) for d in draws]) - boot_base_all
            lo, hi = np.percentile(d_c1, [2.5, 97.5])
            row = [name] + [
                f"{m['fields'][f]['f1']:.3f} (P{m['fields'][f]['precision']:.2f}/R{m['fields'][f]['recall']:.2f} "
                f"fp{m['fields'][f]['fp']}/fn{m['fields'][f]['fn']})" for f in field_filter]
            row += [f"{m['c1_macro_f1']:.4f}",
                    f"{d_c1.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]", f"{(d_c1 > 0).mean():.2f}",
                    f"{m['c2b_macro_f1']:.4f} ({d_all.mean():+.4f})"]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # ---- simple enum lists: habitat and biodiversity_level ------------------
    for field in ("habitat", "biodiversity_level"):
        f = field
        variants: dict[str, dict] = {}

        def build(fn) -> dict:
            out = {}
            for z in ids:
                rec = copy.deepcopy(a.get(z, {}))
                rec[f] = sorted(fn(z, extract_field_set(a.get(z, {}), f), extract_field_set(b.get(z, {}), f)))
                out[z] = rec
            return out

        variants["B instead of A"] = build(lambda z, sa, sb: sb)
        variants["union A|B"] = build(lambda z, sa, sb: sa | sb)
        variants["intersection A&B"] = build(lambda z, sa, sb: sa & sb)
        if sup[f].ok:
            variants["stacker only"] = build(lambda z, sa, sb: {v for v in sup[f].labels if sup[f].vote(z, v)})
            variants["A + stacker-supported B additions"] = build(
                lambda z, sa, sb: sa | {v for v in sb - sa if sup[f].vote(z, v)})
            variants["A - stacker-rejected A extras"] = build(
                lambda z, sa, sb: sa - {v for v in sa - sb if not sup[f].vote(z, v)})
            variants["2-of-3 vote (A, B, stacker)"] = build(
                lambda z, sa, sb: {v for v in sa | sb
                                   if (v in sa) + (v in sb) + int(sup[f].vote(z, v)) >= 2})
        report(f"`{f}`", [f], variants)

    # ---- pair lists: ecosystem_type and ecosystem_service --------------------
    for field in ("ecosystem_type", "ecosystem_service"):
        sup_f = sup["ecosystem_type"] if field == "ecosystem_type" else None
        variants: dict[str, dict] = {}

        def buildp(fn) -> dict:
            out = {}
            for z in ids:
                rec = copy.deepcopy(a.get(z, {}))
                set_pairs(rec, field, fn(z, pairs(a.get(z, {}), field), pairs(b.get(z, {}), field)))
                out[z] = rec
            return out

        def cat_vote(z: str, c: str) -> bool:
            # The stacker scores the ecosystem_type CATEGORY; a pair inherits its category's vote.
            return bool(sup_f is not None and sup_f.ok and sup_f.vote(z, c))

        variants["B instead of A"] = buildp(lambda z, pa, pb: pb)
        variants["union of pairs A|B"] = buildp(lambda z, pa, pb: pa | pb)
        variants["intersection of pairs A&B"] = buildp(lambda z, pa, pb: pa & pb)
        if field == "ecosystem_type" and sup_f.ok:
            variants["A + stacker-supported B pairs"] = buildp(
                lambda z, pa, pb: pa | {p for p in pb - pa if cat_vote(z, p[0])})
            variants["A - stacker-rejected A pairs"] = buildp(
                lambda z, pa, pb: pa - {p for p in pa - pb if not cat_vote(z, p[0])})
            variants["2-of-3 vote on pairs (A, B, stacker category)"] = buildp(
                lambda z, pa, pb: {p for p in pa | pb
                                   if (p in pa) + (p in pb) + int(cat_vote(z, p[0])) >= 2})
        report(f"`{field}` (pairs: category and term change together)", [f"{field}.category", f"{field}.term"], variants)

    # ---- taxa entries: species_group + both names change together ------------
    variants: dict[str, dict] = {}

    def buildt(fn) -> dict:
        out = {}
        for z in ids:
            rec = copy.deepcopy(a.get(z, {}))
            rec["taxa"] = fn(z, list((a.get(z, {}) or {}).get("taxa") or []), list((b.get(z, {}) or {}).get("taxa") or []))
            out[z] = rec
        return out

    def union_entries(z, ta, tb):
        seen = {taxa_key(t) for t in ta if isinstance(t, dict)}
        return ta + [t for t in tb if isinstance(t, dict) and not (taxa_key(t) in seen or seen.add(taxa_key(t)))]

    def inter_by_sci(z, ta, tb):
        sb = {nrm(t.get("scientific_name")) for t in tb if isinstance(t, dict)}
        return [t for t in ta if isinstance(t, dict) and nrm(t.get("scientific_name")) in sb]

    def union_by_sci(z, ta, tb):
        sa = {nrm(t.get("scientific_name")) for t in ta if isinstance(t, dict)}
        return ta + [t for t in tb if isinstance(t, dict) and nrm(t.get("scientific_name")) not in sa]

    variants["B instead of A"] = buildt(lambda z, ta, tb: tb)
    variants["union of entries A|B"] = buildt(union_entries)
    variants["union by scientific name"] = buildt(union_by_sci)
    variants["intersection by scientific name"] = buildt(inter_by_sci)
    report("`taxa` (entries: species_group, scientific_name, german_name change together)",
           ["taxa.species_group", "taxa.scientific_name", "taxa.german_name"], variants)

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "arbiter_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir / 'arbiter_report.md'}")


if __name__ == "__main__":
    main()
