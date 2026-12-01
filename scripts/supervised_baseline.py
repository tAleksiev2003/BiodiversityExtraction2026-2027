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
    First-pages baseline (default dirs): C1 0.5046 / C1+C2b 0.3073 / Micro 0.3521,
    habitat P/R/F1 0.71/0.70/0.703.
- Route-text variant (--train-text-dir data/parsed_text/grobid_train):
    Trains and predicts on the SAME GROBID route texts the LLM pipeline sees
    (TEI XML converted to plain text) instead of cached first-pages (_p2).
    Everything else is held constant (same vocabulary support >= 5, same 5-fold
    OOF threshold search, same vectorizer) so the comparison stays one-factor.
- Usage (on lenlenovo, from repo root):
    .venv/bin/python scripts/supervised_baseline.py
    .venv/bin/python scripts/supervised_baseline.py \
        --train-text-dir data/parsed_text/grobid_train \
        --dev-text-dir data/parsed_text/grobid_dev \
        --out-dir outputs/supervised_baseline_route
    Dev texts fall back per paper: given dirs -> marker_dev -> dev_full -> dev.
========================================================================================
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import KFold

sys.path.insert(0, ".")
from src.evaluation.evaluator import (  # noqa: E402
    evaluate_predictions,
    extract_field_set,
    format_report,
    load_jsonl_by_id,
)

SEED = 42
MIN_SUPPORT = 5
N_FOLDS = 5
MAX_CHARS = 16000
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]

TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}
# File name patterns tried per paper id, in order: cached first-pages text
# (_p2.txt), plain dumps, full-page dumps, GROBID TEI XML (route texts) and
# Marker markdown.
TEXT_SUFFIXES = ("_p2.txt", ".txt", "_full.txt", ".tei.xml", ".md")
# Per-paper fallback directories for dev texts when --dev-text-dir is given.
DEV_FALLBACK_DIRS = ("data/parsed_text/marker_dev", "data/parsed_text/dev_full", "data/parsed_text/dev")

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


def tei_to_text(path: Path) -> str | None:
    """
    Extracts plain text from a GROBID TEI XML file: abstract + all body sections,
    whitespace-normalized the same way the LLM chunking pipeline does it.
    """
    try:
        root = ET.fromstring(path.read_text(errors="ignore"))
    except ET.ParseError:
        return None
    parts: list[str] = []
    abstract_el = root.find(".//tei:profileDesc/tei:abstract", TEI_NS)
    if abstract_el is not None:
        parts.append(" ".join("".join(abstract_el.itertext()).split()))
    for div in root.findall(".//tei:body/tei:div", TEI_NS):
        parts.append(" ".join("".join(div.itertext()).split()))
    if not parts:  # unusual TEI without body divs: take the whole text element
        text_el = root.find(".//tei:text", TEI_NS)
        if text_el is not None:
            parts.append(" ".join("".join(text_el.itertext()).split()))
    return " ".join(p for p in parts if p).strip() or None


def read_text(directory: Path, zid: str) -> str | None:
    """Loads the route text for one paper, trying all known file name patterns."""
    for suffix in TEXT_SUFFIXES:
        path = directory / f"{zid}{suffix}"
        if not path.exists():
            continue
        if suffix == ".tei.xml":
            text = tei_to_text(path)
        else:
            text = path.read_text(errors="ignore")
        if text:
            return text[:MAX_CHARS]
    return None


def load_split(dirs: list[Path], ids: list[str]) -> tuple[list[str], list[str], dict[str, str]]:
    """
    Loads texts for the given ids; per paper the first directory that has a file
    wins (per-paper fallback). Returns kept ids, docs and the source dir per id.
    """
    kept, docs, sources = [], [], {}
    for zid in ids:
        for directory in dirs:
            text = read_text(directory, zid)
            if text is not None:
                kept.append(zid)
                docs.append(text)
                sources[zid] = str(directory)
                break
    return kept, docs, sources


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


def parse_args() -> argparse.Namespace:
    """Command line interface: text source directories and output directory."""
    parser = argparse.ArgumentParser(
        description="Supervised TF-IDF label-prior baseline (first-pages or GROBID route texts)."
    )
    parser.add_argument(
        "--train-text-dir",
        default="data/parsed_text/train",
        help="Train text directory (default: cached first-pages data/parsed_text/train; "
        "use data/parsed_text/grobid_train for the route-text variant).",
    )
    parser.add_argument(
        "--dev-text-dir",
        default=None,
        help="Dev text directory, comma-separated list allowed (default: dev_full with "
        "fallback dev, i.e. the historical first-pages behavior).",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/supervised_baseline",
        help="Output directory for predictions.jsonl and summary.json.",
    )
    return parser.parse_args()


def resolve_text_dirs(dev_text_dir: str | None) -> list[Path]:
    """
    Builds the ordered list of dev text directories. Without --dev-text-dir this
    reproduces the historical behavior (dev_full when present, otherwise dev).
    With --dev-text-dir, the given directories are tried first and the standard
    dumps (marker_dev, dev_full, dev) are appended as per-paper fallbacks.
    """
    dev_full, dev_plain = Path("data/parsed_text/dev_full"), Path("data/parsed_text/dev")
    if dev_text_dir:
        dirs = [Path(p.strip()) for p in dev_text_dir.split(",") if p.strip()]
        for fallback in DEV_FALLBACK_DIRS:
            fb = Path(fallback)
            if fb not in dirs:
                dirs.append(fb)
        return dirs
    return [dev_full if (dev_full / f"{DEV_IDS[0]}.txt").exists() else dev_plain]


def main() -> None:
    args = parse_args()
    vocab = build_vocab()
    term_to_cat = build_term_to_cat()
    for key, values in vocab.items():
        print(f"vocab {key}: {len(values)} labels")

    train_dirs = [Path(args.train_text_dir)]
    dev_dirs = resolve_text_dirs(args.dev_text_dir)
    print(f"train dirs: {[str(d) for d in train_dirs]} | dev dirs: {[str(d) for d in dev_dirs]}")
    tr_kept, tr_docs, tr_sources = load_split(train_dirs, TRAIN_IDS)
    dv_kept, dv_docs, dv_sources = load_split(dev_dirs, DEV_IDS)
    print(f"train docs: {len(tr_kept)}/{len(TRAIN_IDS)} | dev docs: {len(dv_kept)}/{len(DEV_IDS)}")
    print("dev text sources:", dict(sorted(Counter(dv_sources.values()).items())))
    missing_train = sorted(set(TRAIN_IDS) - set(tr_kept))
    if missing_train:
        print(f"train papers without text ({len(missing_train)}): {', '.join(missing_train[:10])}")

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

    def corpus_eval(record_set):
        m = evaluate_predictions(dev, record_set, filter_ids=set(DEV_IDS))
        return m["c1_macro_f1"], m["c2b_macro_f1"], m["micro_f1"], m["fields"]

    c1, c2b, micro, field_metrics = corpus_eval(clf_preds)
    print("\n=== classifier-only (dev_100, unseen) ===")
    print("C1 %.4f | C1+C2b %.4f | Micro %.4f" % (c1, c2b, micro))
    print(format_report("TF-IDF classifier per-field", evaluate_predictions(dev, clf_preds, filter_ids=set(DEV_IDS))))
    hab = field_metrics.get("habitat", {})
    print("habitat P/R/F1: %.4f / %.4f / %.4f" % (hab.get("precision", 0.0), hab.get("recall", 0.0), hab.get("f1", 0.0)))

    other = {
        "llama_8b": "llm_rag_sections_saia_meta-llama-3.1-8b-instruct_autoparser_ctaxa_v4_biknn",
        "stack1_qwen": "llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs",
        "biknn_ds": "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn",
    }
    # Merge partners are optional: missing prediction dirs on a different machine
    # must not abort the standalone classifier run (merges are secondary).
    model_preds: dict[str, dict] = {}
    try:
        for name, run in other.items():
            matches = sorted(glob.glob(f"outputs/architectures/{run}/*_predictions.jsonl"))
            if not matches:
                raise FileNotFoundError(f"no predictions for {name} under outputs/architectures/{run}")
            model_preds[name] = load_jsonl_by_id(Path(matches[0]))
    except (FileNotFoundError, IndexError) as exc:
        print(f"[merge] skipping merges, prediction files unavailable: {exc}")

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
            c1m, c2bm, micm, _ = corpus_eval(merge(mp, mode))
            rows.append((f"{mname} + clf ({mode})", c1m, c2bm, micm))
    for name, a, b, c in rows:
        print("%-32s %8.4f %8.4f %8.4f" % (name, a, b, c))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for zid in DEV_IDS:
            fh.write(json.dumps(dict(clf_preds[zid], zotitem_ptr_id=zid), ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "rows": rows,
                "thresholds": thresholds,
                "vocab_sizes": {k: len(v) for k, v in vocab.items()},
                "classifier_only": {
                    "c1_macro_f1": c1,
                    "c2b_macro_f1": c2b,
                    "micro_f1": micro,
                    "fields": field_metrics,
                },
                "config": {
                    "train_text_dirs": [str(d) for d in train_dirs],
                    "dev_text_dirs": [str(d) for d in dev_dirs],
                    "dev_text_sources": dict(sorted(Counter(dv_sources.values()).items())),
                    "train_docs_loaded": len(tr_kept),
                    "train_docs_total": len(TRAIN_IDS),
                    "dev_docs_loaded": len(dv_kept),
                    "train_missing_text": missing_train,
                    "max_chars": MAX_CHARS,
                    "seed": SEED,
                    "min_support": MIN_SUPPORT,
                    "n_folds": N_FOLDS,
                },
            },
            indent=2,
        )
    )
    print("written:", out_dir / "summary.json")


if __name__ == "__main__":
    main()
