#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Supervised TF-IDF label-prior baseline (external review proposal)
========================================================================================
- Concept & Goal:
    Tests whether a cheap supervised classifier (character-n-gram TF-IDF +
    one-vs-rest logistic regression, trained ONLY on the 908 train papers) can
    produce vocabulary-grounded labels that (a) stand alone as a CPU baseline and
    (b) compensate weak-LLM runs (llama-8B) or complement strong ones (stack) when
    merged. Follows the llama diagnostics: llama's service collapse is a recall
    problem (13% coverage), its taxa names are 62% invented — a supervised
    classifier emits vocabulary-grounded labels mechanically.
- How It Works:
    Vectorizes the 908 cached train texts (char_wb 3-5, 50k features, sublinear).
    For each enumerable field (habitat, biodiversity_level, eco_type.category,
    eco_type.term, service.category, service.term, taxa.species_group) with train
    support >= 5, fits ONE sparse OneVsRestClassifier over all label values.
    Field thresholds are chosen on 5-fold OUT-OF-FOLD train predictions (never on
    dev) by maximizing per-field F1. Eco-type/service pairs are reconstructed from
    predicted terms via the train term->category vocabulary. Taxa NAMES are
    deliberately NOT classified (candidate-dictionary retrieval is a separate
    queued idea).
- Results on Dev Set:
    Printed: classifier-only per-field scores on dev_100 (unseen), plus merge
    variants (union / empty-field backfill) with llama-8B, stack1-Qwen and
    biknn-DeepSeek predictions. See docs/experiment_log.md for the verdict.
- Usage (on lenlenovo, from repo root):
    .venv/bin/python scripts/supervised_baseline.py
========================================================================================
"""

from __future__ import annotations

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import KFold

sys.path.insert(0, ".")
from src.evaluation.evaluator import evaluate_predictions, extract_field_set, load_jsonl_by_id  # noqa: E402

SEED = 42
MIN_SUPPORT = 5
N_FOLDS = 5
MAX_CHARS = 16000
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]

FIELDS = {
    "habitat": ("habitat", None),
    "biodiversity_level": ("biodiversity_level", None),
    "ecosystem_type.category": ("ecosystem_type", "category"),
    "ecosystem_type.term": ("ecosystem_type", "term"),
    "service.category": ("ecosystem_service", "category"),
    "service.term": ("ecosystem_service", "term"),
    "species_group": ("taxa", "species_group"),
}

dev = load_jsonl_by_id(Path("data/gold/dev.jsonl"))
train = load_jsonl_by_id(Path("data/gold/train.jsonl"))
DEV_IDS = [l.strip() for l in Path("data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
TRAIN_IDS = sorted(train.keys())


def field_values(rec: dict, key: str) -> set[str]:
    parent, child = FIELDS[key]
    return extract_field_set(rec, f"{parent}.{child}" if child else parent)


def read_text(directory: Path, zid: str) -> str | None:
    for name in (f"{zid}_p2.txt", f"{zid}.txt"):
        path = directory / name
        if path.exists():
            return path.read_text(errors="ignore")[:MAX_CHARS]
    return None


def load_split(train_dir: Path, ids: list[str]) -> tuple[list[str], list[str]]:
    kept, docs = [], []
    for zid in ids:
        text = read_text(train_dir, zid)
        if text is not None:
            kept.append(zid)
            docs.append(text)
    return kept, docs


def build_vocab() -> dict[str, list[str]]:
    """Label values per field with >= MIN_SUPPORT train papers."""
    index: dict[str, Counter] = defaultdict(Counter)
    for rec in train.values():
        for key in FIELDS:
            for value in field_values(rec, key):
                index[key][value] += 1
    return {key: sorted(v for v, c in counter.items() if c >= MIN_SUPPORT) for key, counter in index.items()}


def build_term_to_cat() -> dict[str, str]:
    """term -> category from train gold (each term belongs to exactly one category)."""
    mapping: dict[str, str] = {}
    for rec in train.values():
        for e in rec.get("ecosystem_type") or []:
            term = str(e.get("term")).strip() if e.get("term") else None
            cat = str(e.get("category") or "").strip()
            if term and cat:
                mapping.setdefault(term, cat)
    return mapping


def main() -> None:
    vocab = build_vocab()
    term_to_cat = build_term_to_cat()
    for key, values in vocab.items():
        print(f"vocab {key}: {len(values)} labels")

    train_dir = Path("data/parsed_text/train")
    tr_kept, tr_docs = load_split(train_dir, TRAIN_IDS)
    dev_dir = Path("data/parsed_text/dev_full")
    if not (dev_dir / f"{DEV_IDS[0]}.txt").exists():
        dev_dir = Path("data/parsed_text/dev")
    dv_kept, dv_docs = load_split(dev_dir, DEV_IDS)
    print(f"train docs: {len(tr_kept)}/{len(TRAIN_IDS)} | dev docs: {len(dv_kept)}/{len(DEV_IDS)}")

    vec = TfidfVectorizer(max_features=50000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    X_train = vec.fit_transform(tr_docs)
    X_dev = vec.transform(dv_docs)

    train_pos = {z: i for i, z in enumerate(tr_kept)}
    dev_pos = {z: i for i, z in enumerate(dv_kept)}

    def field_matrix(key: str, ids_subset: list[str]) -> np.ndarray:
        values = vocab[key]
        label_pos = {v: j for j, v in enumerate(values)}
        Y = np.zeros((len(ids_subset), len(values)))
        for r, zid in enumerate(ids_subset):
            for v in field_values((train if zid in train else dev)[zid], key):
                if v in label_pos:
                    Y[r, label_pos[v]] = 1
        return Y

    def oof_probs(key: str) -> np.ndarray:
        values = vocab[key]
        Y = field_matrix(key, tr_kept)
        oof = np.zeros_like(Y, dtype=float)
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for tr_idx, te_idx in kf.split(Y):
            clf = OneVsRestClassifier(LogisticRegression(max_iter=2000, solver="liblinear"))
            clf.fit(X_train[tr_idx], np.ascontiguousarray(Y[tr_idx], dtype=float))
            oof[te_idx] = clf.predict_proba(X_train[te_idx])
        return oof

    thresholds: dict[str, float] = {}
    print("\n=== OOF threshold selection (train folds only) ===")
    for key in vocab:
        oof = oof_probs(key)
        Y = field_matrix(key, tr_kept)
        best_t, best_f1 = 0.5, -1.0
        for t in THRESHOLDS:
            pred = oof >= t
            tp = int((pred & (Y == 1)).sum())
            fp = int((pred & (Y == 0)).sum())
            fn = int((~pred & (Y == 1)).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            if f1 > best_f1:
                best_t, best_f1 = t, f1
        thresholds[key] = best_t
        print(f"  {key}: {best_t:.2f} (OOF F1 {best_f1:.3f})")

    clf_models: dict[str, OneVsRestClassifier] = {}
    for key in vocab:
        Y = field_matrix(key, tr_kept)
        clf = OneVsRestClassifier(LogisticRegression(max_iter=2000, solver="liblinear"))
        clf.fit(X_train, Y)
        clf_models[key] = clf

    clf_preds: dict[str, dict] = {}
    for i, zid in enumerate(dv_kept):
        rec: dict = {"habitat": [], "biodiversity_level": [], "ecosystem_type": [], "taxa": [], "ecosystem_service": []}
        for key, clf in clf_models.items():
            parent, child = FIELDS[key]
            probs = clf.predict_proba(X_dev[i:i + 1])[0]
            picked = [v for j, v in enumerate(vocab[key]) if probs[j] >= thresholds[key]]
            if key in ("ecosystem_type.category", "service.category"):
                rec[parent].extend(f"__CAT__{v}" for v in picked)
            elif key in ("ecosystem_type.term", "service.term"):
                rec[parent].extend(f"__TERM__{v}" for v in picked)
            elif key == "species_group":
                rec[parent].extend({"species_group": v} for v in picked)
            else:
                rec[parent].extend(picked)
        # rebuild pair entries from the __CAT__/__TERM__ markers
        rebuilt: dict[str, list] = {"habitat": [], "biodiversity_level": [], "ecosystem_type": [], "taxa": [], "ecosystem_service": []}
        for parent in ("ecosystem_type", "ecosystem_service"):
            cats = [v[len("__CAT__"):] for v in rec[parent] if v.startswith("__CAT__")]
            terms = [v[len("__TERM__"):] for v in rec[parent] if v.startswith("__TERM__")]
            seen = set()
            for t in terms:
                cat = term_to_cat.get(t, "")
                pair = json.dumps({"category": cat, "term": t}, ensure_ascii=False)
                if pair not in seen:
                    seen.add(pair)
                    rebuilt[parent].append({"category": cat, "term": t})
            for c in cats:
                pair = json.dumps({"category": c, "term": None}, ensure_ascii=False)
                if pair not in seen:
                    seen.add(pair)
                    rebuilt[parent].append({"category": c, "term": None})
        rec["ecosystem_type"] = rebuilt["ecosystem_type"]
        rec["ecosystem_service"] = rebuilt["ecosystem_service"]
        clf_preds[zid] = rec

    def corpus_eval(record_set) -> tuple[float, float, float]:
        m = evaluate_predictions(dev, record_set, filter_ids=set(DEV_IDS))
        return m["c1_macro_f1"], m["c2b_macro_f1"], m["micro_f1"]

    c1, c2b, micro = corpus_eval(clf_preds)
    print("\n=== classifier-only (dev_100, unseen) ===")
    print("C1 %.4f | C1+C2b %.4f | Micro %.4f" % (c1, c2b, micro))

    other = {
        "llama_8b": "llm_rag_sections_saia_meta-llama-3.1-8b-instruct_autoparser_ctaxa_v4_biknn",
        "stack1_qwen": "llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs",
        "biknn_ds": "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn",
    }
    model_preds = {
        name: load_jsonl_by_id(Path(sorted(glob.glob(f"outputs/architectures/{run}/*_predictions.jsonl"))[0]))
        for name, run in other.items()
    }

    def add_value(rec: dict, parent: str, value: str) -> None:
        if parent in ("ecosystem_type", "ecosystem_service"):
            cat, term = (value[len("__CAT__"):], None) if value.startswith("__CAT__") else (None, value[len("__TERM__"):])
            entries = rec.setdefault(parent, [])
            if not any(str(e.get("category")) == (cat or "") and str(e.get("term") or "") == (term or "") for e in entries):
                entries.append({"category": cat or "", "term": term})
        else:
            entries = rec.setdefault(parent, [])
            if value not in entries:
                entries.append(value)

    def clf_values(rec: dict, parent_full: str) -> set[str]:
        parent, child = FIELDS[parent_full]
        return extract_field_set(rec, f"{parent}.{child}" if child else parent)

    def merge(model_preds: dict, mode: str) -> dict:
        out = {}
        for zid in DEV_IDS:
            base = json.loads(json.dumps(model_preds.get(zid, {}), ensure_ascii=False))
            clf_rec = clf_preds.get(zid, {})
            for parent_full in FIELDS:
                parent, child = FIELDS[parent_full]
                base_values = extract_field_set(base, parent_full)
                clf_vals = clf_values(clf_rec, parent_full)
                if mode == "union":
                    for v in clf_vals - base_values:
                        if child:
                            entries = base.setdefault(parent, [])
                            if not any(str(e.get(child)) == v for e in entries):
                                entries.append({child: v})
                        else:
                            entries = base.setdefault(parent, [])
                            if v not in entries:
                                entries.append(v)
                elif mode == "backfill" and not base_values:
                    for v in clf_vals:
                        if child:
                            entries = base.setdefault(parent, [])
                            if not any(str(e.get(child)) == v for e in entries):
                                entries.append({child: v})
                        else:
                            entries = base.setdefault(parent, [])
                            if v not in entries:
                                entries.append(v)
            out[zid] = base
        return out

    print("\n=== merges (dev_100) ===")
    print("%-32s %8s %8s %8s" % ("system", "C1", "C2b", "Micro"))
    rows = [("classifier only", c1, c2b, micro)]
    for mname, mp in model_preds.items():
        for mode in ("union", "backfill"):
            c1m, c2bm, micm = corpus_eval(merge(mp, mode))
            rows.append((f"{mname} + clf ({mode})", c1m, c2bm, micm))
    for name, a, b, c in rows:
        print("%-32s %8.4f %8.4f %8.4f" % (name, a, b, c))

    out_dir = Path("outputs/supervised_baseline")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for zid in DEV_IDS:
            fh.write(json.dumps(dict(clf_preds[zid], zotitem_ptr_id=zid), ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps({"rows": rows, "thresholds": thresholds, "vocab_sizes": {k: len(v) for k, v in vocab.items()}}, indent=2)
    )
    print("written:", out_dir / "summary.json")


if __name__ == "__main__":
    main()
