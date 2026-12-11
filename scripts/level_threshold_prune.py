#!/usr/bin/env python3
"""Calibrated per-label pruning of `biodiversity_level` with 4-encoder scores (idea #4).

EXECUTIVE SUMMARY
  Concept & goal
    The Dev-100 error direction of the flagship says C1 fields emit 12-36% too many
    values: `biodiversity_level` runs at P 0.44 / R 0.60 (F1 0.506). The zero-cost
    question is whether a separately trained level ensemble (4 encoders, each with
    Train-OOF-calibrated per-label thresholds) can veto the LLM's over-emissions.
    The veto must be a-priori: only Train-908 out-of-fold thresholds are allowed
    (no Dev sweep), otherwise the gain would be Dev-optimistic.

  How it works
    1. Average the four finished `c1_biodiversity_level_*_dev_scores.npz` matrices
       (e5-base firstpages, e5-small firstpages, e5-base grobid, gbert-base grobid)
       into one (100 x 7) ensemble score matrix aligned to `dev_100_ids.txt`, and do
       the same for their (908 x 7) OOF matrices.
    2. Re-derive per-label thresholds on the ENSEMBLE OOF against Train-908 gold
       (`data/gold/train.jsonl`) with the same 0.10-0.90 grid the encoders use.
    3. Prune the existing prediction file with three variants:
         a  drop every level label whose ensemble score < its Train-OOF threshold
         b  drop only "Zusammensetzung der Artengemeinschaft" below its threshold
         c  drop every level label with ensemble score < 0.30 (hard-coded constant)
    4. Score every variant with the official evaluator (C1 Macro-F1, C1+C2b, Micro,
       level P/R/F1) and print the deltas.

  Results on Dev-100 (2026-12-11, zero API calls)
    Nothing reaches the +0.005 C1 adoption criterion, so no submission was built:
      flagship (C1 0.7013, level F1 0.5063)
        a  C1 -0.0089  level F1 0.4615 (P 0.54 / R 0.40)
        b  C1 -0.0042  level F1 0.4853
        c  C1 +0.0014  level F1 0.5132  -> below the criterion
      g10_9 fusion (C1 0.7090, level F1 0.5371)
        a  C1 -0.0151   b  C1 -0.0034   c  C1 -0.0004
    Using the mean of the four encoders' own OOF thresholds instead of the
    re-derived ensemble threshold is just as negative (flagship C1 -0.0063).
    Takeaway: the ensemble ranks level labels well on Dev (AUC 0.75-0.90) but its
    absolute scores sit well below the OOF threshold regime, so a pure threshold
    veto trades precision for far more recall than it buys. A usable veto needs a
    meta-model that is recalibrated on the LLM's own score distribution, not the
    raw encoder probabilities.

Usage
  .venv/bin/python scripts/level_threshold_prune.py \
      --base outputs/architectures/ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm/<id>_predictions.jsonl \
      --base outputs/codabench_submissions/g10_9_fusion_breadth_rankaware.zip \
      --out-dir outputs/level_calibration
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions  # noqa: E402

# The four finished biodiversity_level encoders, in the stacker's candidate order.
LEVEL_NPZ_DIRS = [
    "outputs/c1_encoders/c1_biodiversity_level_e5_base_firstpages_5ep",
    "outputs/c1_encoders/c1_biodiversity_level_e5_small_firstpages_5ep",
    "outputs/c1_encoders/c1_biodiversity_level_e5_base_grobid_5ep",
    "outputs/c1_encoders/c1_biodiversity_level_gbert_base_grobid_5ep",
]
COMPOSITION_LABEL = "Zusammensetzung der Artengemeinschaft"
# Hard-coded constant for variant (c): no fitting anywhere, so it cannot be Dev-informed.
HARD_CUTOFF = 0.30
THRESHOLD_GRID = np.linspace(0.10, 0.90, 81)


def load_jsonl(path: Path) -> dict[str, dict]:
    """Reads a JSONL file (or the predictions.jsonl inside a ZIP) into an id->record map."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            text = zf.read("predictions.jsonl").decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    out: dict[str, dict] = {}
    for line in text.splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return out


def best_thresholds(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-label F1-optimal threshold on Train-OOF scores (never on Dev)."""
    thrs = np.full(scores.shape[1], 0.5, dtype=np.float32)
    for j in range(scores.shape[1]):
        s, y = scores[:, j], labels[:, j] > 0
        if y.sum() == 0:
            continue
        best_f1, best_t = -1.0, 0.5
        for t in THRESHOLD_GRID:
            pred = s >= t
            tp = float((pred & y).sum())
            fp = float((pred & ~y).sum())
            fn = float((~pred & y).sum())
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thrs[j] = best_t
    return thrs


def build_ensemble(dev_ids: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Returns (labels, dev_ensemble_scores aligned to dev_ids, oof_ensemble_scores)."""
    dev_mats, oof_mats, labels = [], [], None
    for d in LEVEL_NPZ_DIRS:
        npz_path = next((REPO_ROOT / d).glob("*_dev_scores.npz"))
        z = np.load(npz_path, allow_pickle=True)
        if labels is None:
            labels = [str(x) for x in z["labels"]]
        else:
            assert [str(x) for x in z["labels"]] == labels, f"label order mismatch in {npz_path}"
        saved = [str(x) for x in z["dev_ids"]]
        idx = {zid: i for i, zid in enumerate(saved)}
        dev_mats.append(np.stack([z["dev_scores"][idx[zid]] for zid in dev_ids]).astype(np.float32))
        oof_mats.append(z["oof"].astype(np.float32))
    return labels, np.mean(dev_mats, axis=0), np.mean(oof_mats, axis=0)


def prune(preds: dict[str, dict], score_map: dict[str, np.ndarray], label_idx: dict[str, int],
          thresholds: np.ndarray, variant: str) -> dict[str, dict]:
    """Drops biodiversity_level values below the variant's score cutoff (all else untouched)."""
    comp_j = label_idx[COMPOSITION_LABEL]
    out: dict[str, dict] = {}
    for zid, rec in preds.items():
        rec = json.loads(json.dumps(rec))
        levels = rec.get("biodiversity_level") or []
        if levels and zid in score_map:
            scores = score_map[zid]
            kept = []
            for value in levels:
                if value not in label_idx:  # never silently drop an unknown value
                    kept.append(value)
                    continue
                j = label_idx[value]
                if variant == "a":
                    ok = scores[j] >= thresholds[j]
                elif variant == "b":
                    ok = (scores[j] >= thresholds[j]) if j == comp_j else True
                elif variant == "c":
                    ok = scores[j] >= HARD_CUTOFF
                else:
                    raise ValueError(f"unknown variant {variant}")
                if ok:
                    kept.append(value)
            rec["biodiversity_level"] = kept
        out[zid] = rec
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", action="append", required=True,
                        help="Prediction file or g10 ZIP to prune (repeatable)")
    parser.add_argument("--out-dir", default="outputs/level_calibration")
    args = parser.parse_args()

    dev_gold = load_jsonl(REPO_ROOT / "data/gold/dev.jsonl")
    train_gold = load_jsonl(REPO_ROOT / "data/gold/train.jsonl")
    dev100 = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]

    labels, dev_ens, oof_ens = build_ensemble(dev100)
    label_idx = {v: i for i, v in enumerate(labels)}

    # Train targets in the OOF row order (sorted ids, as written by the encoder suite).
    train_ids = sorted(train_gold)
    assert oof_ens.shape[0] == len(train_ids), (oof_ens.shape, len(train_ids))
    y_train = np.zeros((len(train_ids), len(labels)), dtype=np.float32)
    for row, zid in enumerate(train_ids):
        for value in train_gold[zid].get("biodiversity_level") or []:
            if value in label_idx:
                y_train[row, label_idx[value]] = 1.0
    thresholds = best_thresholds(oof_ens, y_train)

    print("label                                train-OOF threshold   train positives")
    for j, label in enumerate(labels):
        print(f"{label:<36} {thresholds[j]:20.2f} {int(y_train[:, j].sum()):16d}")

    score_map = {zid: dev_ens[i] for i, zid in enumerate(dev100)}
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "level_ensemble_thresholds.npz", labels=np.array(labels),
             thresholds=thresholds, dev_scores=dev_ens, dev_ids=np.array(dev100))

    report = ["# Level threshold pruning (#4), Dev-100", ""]
    for base_path in args.base:
        base = Path(base_path)
        preds = load_jsonl(base if base.is_absolute() else REPO_ROOT / base)
        name = base.stem if base.suffix != ".zip" else base.stem
        m0 = evaluate_predictions(dev_gold, preds, set(dev100))
        lv0 = m0["fields"]["biodiversity_level"]
        print(f"\n=== BASE {name}: C1 {m0['c1_macro_f1']:.4f} | level F1 {lv0['f1']:.4f} "
              f"(P {lv0['precision']:.4f} / R {lv0['recall']:.4f}, tp {lv0['tp']} fp {lv0['fp']} fn {lv0['fn']})")
        report.append(f"## Base `{name}`: C1 {m0['c1_macro_f1']:.4f}, level F1 {lv0['f1']:.4f} "
                      f"(P {lv0['precision']:.4f} / R {lv0['recall']:.4f})")
        report.append("")
        report.append("| variant | C1 | d C1 | level P | level R | level F1 | adopted? |")
        report.append("|---|---:|---:|---:|---:|---:|---|")
        for variant in ("a", "b", "c"):
            pruned = prune(preds, score_map, label_idx, thresholds, variant)
            m = evaluate_predictions(dev_gold, pruned, set(dev100))
            lv = m["fields"]["biodiversity_level"]
            d_c1 = m["c1_macro_f1"] - m0["c1_macro_f1"]
            verdict = "yes" if d_c1 >= 0.005 else "no"
            print(f"    {variant}: C1 {m['c1_macro_f1']:.4f} ({d_c1:+.4f}) | level F1 {lv['f1']:.4f} "
                  f"(P {lv['precision']:.4f} / R {lv['recall']:.4f}, tp {lv['tp']} fp {lv['fp']} fn {lv['fn']})")
            report.append(f"| {variant} | {m['c1_macro_f1']:.4f} | {d_c1:+.4f} | {lv['precision']:.4f} | "
                          f"{lv['recall']:.4f} | {lv['f1']:.4f} | {verdict} |")
            (out_dir / f"{name}_levelprune_{variant}.jsonl").write_text(
                "\n".join(json.dumps(pruned[zid], ensure_ascii=False) for zid in dev100) + "\n",
                encoding="utf-8",
            )
        report.append("")
    report.append("Adoption criterion: C1 delta >= +0.005; thresholds are Train-OOF only "
                  f"(no Dev sweep), variant c uses the hard-coded score cutoff {HARD_CUTOFF}.")
    (out_dir / "level_threshold_prune_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nreport: {out_dir / 'level_threshold_prune_report.md'}")


if __name__ == "__main__":
    main()
