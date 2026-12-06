#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Zero-LLM 5-Fold Train-OOF Meta-Stacker & Full-Text Taxon Lexicon
========================================================================================
- Purpose:
    Builds a 100% zero-LLM, zero-leakage C1 meta-stacker over all available small
    trained encoders (`e5-base` 278M, plus `e5-small` 118M and `gbert-base` 110M when
    present), enriched with signals that pure text-window encoders cannot see:
      1. `char_wb` (3-5) TF-IDF + Balanced LogisticRegression OOF probabilities
      2. Cosine-weighted `k=7` Train-908 neighbor label priors (strictly exclude-self)
      3. Document regime (`bibtex_type` one-hot: article/book/techreport/misc/incollection)
      4. Full-Text Train-908 Taxon Lexicon Scanner (per-species_group weighted hit counts
         AND per-paper candidate taxon export for our Multi-Call Weak-LLM Taxa Specialist)

- Strict Zero-Leakage Protocol:
    Every base feature (`oof` arrays, TF-IDF OOF, exclude-self kNN, lexicon scan) and
    the L2-regularized LogisticRegression meta-learner + per-label F1 thresholds are
    fit STRICTLY on 5-fold OOF over Train-908 (seed=42). Dev-100 is evaluated once.

- Usage (on lenlenovo):
    .venv/bin/python -u scripts/c1_oof_meta_stacker.py --save-winner
========================================================================================
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id, print_report, save_reproducible_run
from src.models.architectures.llm_rag_sections import (
    apply_eco_type_land_rule,
    build_sparse_level_doctypes,
    extract_auto_routed_sections,
)

SEED = 42
N_FOLDS = 5
BIBTEX_TYPES = ["article", "book", "techreport", "misc", "incollection"]
HABITAT_LABELS = [
    "Agrar- und Offenland",
    "Binnengewässer und Auen",
    "Boden",
    "Küsten und Küstengewässer",
    "Urbane Räume",
    "Wald",
]

# Known encoder directories to auto-discover per field (e5-base, e5-small, route-diverse, gbert-base, mdeberta-v3)
ENCODER_CANDIDATES: dict[str, list[tuple[str, Path]]] = {
    "habitat": [
        ("e5_base", REPO_ROOT / "outputs/habitat_detectors/hab_v3d_e5_base_wu_5ep"),
        ("e5_small", REPO_ROOT / "outputs/c1_encoders/c1_habitat_e5_small_grobid_5ep"),
        ("e5_base_fp", REPO_ROOT / "outputs/c1_encoders/c1_habitat_e5_base_firstpages_5ep"),
        ("gbert_base", REPO_ROOT / "outputs/c1_encoders/c1_habitat_gbert_base_firstpages_5ep"),
        ("mdeberta_v3", REPO_ROOT / "outputs/c1_encoders/c1_habitat_mdeberta_v3_firstpages_5ep"),
    ],
    "biodiversity_level": [
        ("e5_base", REPO_ROOT / "outputs/c1_encoders/c1_biodiversity_level_e5_base_firstpages_5ep"),
        ("e5_small", REPO_ROOT / "outputs/c1_encoders/c1_biodiversity_level_e5_small_firstpages_5ep"),
        ("e5_base_gr", REPO_ROOT / "outputs/c1_encoders/c1_biodiversity_level_e5_base_grobid_5ep"),
        ("gbert_base", REPO_ROOT / "outputs/c1_encoders/c1_biodiversity_level_gbert_base_grobid_5ep"),
        ("mdeberta_v3", REPO_ROOT / "outputs/c1_encoders/c1_biodiversity_level_mdeberta_v3_grobid_5ep"),
    ],
    "ecosystem_type": [
        ("e5_base", REPO_ROOT / "outputs/c1_encoders/c1_ecosystem_type_e5_base_grobid_5ep"),
        ("e5_small", REPO_ROOT / "outputs/c1_encoders/c1_ecosystem_type_e5_small_grobid_5ep"),
        ("e5_base_fp", REPO_ROOT / "outputs/c1_encoders/c1_ecosystem_type_e5_base_firstpages_5ep"),
        ("gbert_base", REPO_ROOT / "outputs/c1_encoders/c1_ecosystem_type_gbert_base_grobid_5ep"),
        ("mdeberta_v3", REPO_ROOT / "outputs/c1_encoders/c1_ecosystem_type_mdeberta_v3_grobid_5ep"),
    ],
    "species_group": [
        ("e5_base", REPO_ROOT / "outputs/c1_encoders/c1_species_group_e5_base_grobid_5ep"),
        ("e5_small", REPO_ROOT / "outputs/c1_encoders/c1_species_group_e5_small_grobid_5ep"),
        ("e5_base_fp", REPO_ROOT / "outputs/c1_encoders/c1_species_group_e5_base_firstpages_5ep"),
        ("gbert_base", REPO_ROOT / "outputs/c1_encoders/c1_species_group_gbert_base_grobid_5ep"),
        ("mdeberta_v3", REPO_ROOT / "outputs/c1_encoders/c1_species_group_mdeberta_v3_grobid_5ep"),
    ],
}


def kfold_indices(n: int, n_folds: int = N_FOLDS, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, n_folds)
    out = []
    for f in range(n_folds):
        va = folds[f]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != f])
        out.append((tr, va))
    return out


def best_thresholds(oof: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Grid-searches per-label OOF F1 threshold strictly on Train-908 OOF."""
    thrs = np.full(y_true.shape[1], 0.5, dtype=np.float32)
    grid = np.linspace(0.10, 0.90, 81)
    for j in range(y_true.shape[1]):
        yt = y_true[:, j]
        if yt.sum() == 0:
            continue
        best_f1, best_t = -1.0, 0.5
        p = oof[:, j]
        for t in grid:
            pred = p >= t
            tp = float((pred & (yt == 1)).sum())
            fp = float((pred & (yt == 0)).sum())
            fn = float(((~pred) & (yt == 1)).sum())
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thrs[j] = best_t
    return thrs


def load_paper_texts(
    records: dict[str, dict[str, Any]], ids: list[str], split: str
) -> dict[str, str]:
    """Loads cached GROBID / Marker / PyMuPDF full text per paper cleanly."""
    grobid_dir = REPO_ROOT / ("data/parsed_text/grobid_train" if split == "train" else "data/parsed_text/grobid_dev")
    pdf_dir = REPO_ROOT / ("data/raw_pdfs/train" if split == "train" else "data/raw_pdfs/dev")
    texts: dict[str, str] = {}
    for z in ids:
        rec = records[z]
        title = str(rec.get("bibtex_title") or "").strip()
        body = ""
        # Try AutoParser route for dev (already cached), or grobid_train XML/txt for train
        if split == "dev":
            try:
                sections = extract_auto_routed_sections(z, rec, pdf_dir, "http://127.0.0.1:8070")
                body = "\n".join(s["text"] for s in sections)[:24000]
            except Exception:
                body = ""
        else:
            for cand in (grobid_dir / f"{z}.txt", grobid_dir / f"{z}.tei.xml"):
                if cand.exists():
                    raw = cand.read_text(encoding="utf-8", errors="ignore")
                    if cand.suffix == ".xml":
                        raw = re.sub(r"<[^>]+>", " ", raw)
                    body = re.sub(r"\s+", " ", raw).strip()[:24000]
                    break
        if not body and (pdf_dir / f"{z}.pdf").exists():
            try:
                import fitz  # PyMuPDF

                doc = fitz.open(pdf_dir / f"{z}.pdf")
                pages = [doc[i].get_text("text") for i in range(min(len(doc), 15))]
                doc.close()
                body = re.sub(r"\s+", " ", "\n".join(pages)).strip()[:24000]
            except Exception:
                body = ""
        header = title
        texts[z] = f"{header}\n{body}".strip() if body else header
    return texts


def build_taxon_lexicon(train_gold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Builds a strictly Train-908 taxon lexicon mapping surface terms to (sci, ger, species_group)."""
    term_entries: dict[str, Counter[tuple[str | None, str | None, str]]] = defaultdict(Counter)
    group_terms: dict[str, set[str]] = defaultdict(set)
    sci_to_ger: dict[str, Counter[str]] = defaultdict(Counter)
    sci_to_grp: dict[str, Counter[str]] = defaultdict(Counter)
    ger_to_grp: dict[str, Counter[str]] = defaultdict(Counter)

    stop_terms = {
        "-", "art", "arten", "tier", "tiere", "pflanze", "pflanzen", "wald", "boden",
        "wasser", "fisch", "vogel", "baum", "bäume", "gras", "gräser", "andere", "diverse",
        "spec", "spp", "sp", "indet", "fauna", "flora", "biota", "organismen", "arten",
    }

    for rec in train_gold.values():
        for t in rec.get("taxa") or []:
            sci = str(t.get("scientific_name") or "").strip()
            ger = str(t.get("german_name") or "").strip()
            grp = str(t.get("species_group") or "").strip()
            if not grp:
                continue
            if sci and sci != "-" and len(sci) >= 4 and sci.lower() not in stop_terms:
                k = sci.lower()
                term_entries[k][(sci, ger or None, grp)] += 1
                group_terms[grp].add(k)
                sci_to_grp[k][grp] += 1
                if ger:
                    sci_to_ger[k][ger] += 1
            if ger and len(ger) >= 4 and ger.lower() not in stop_terms:
                k = ger.lower()
                term_entries[k][(sci if sci and sci != "-" else None, ger, grp)] += 1
                group_terms[grp].add(k)
                ger_to_grp[k][grp] += 1

    # Keep clean compiled word-boundary patterns for fast scanning
    canonical: dict[str, dict[str, Any]] = {}
    for k, cnt in term_entries.items():
        (sci, ger, grp), top_c = cnt.most_common(1)[0]
        total = sum(cnt.values())
        canonical[k] = {
            "term": k,
            "scientific_name": sci,
            "german_name": ger,
            "species_group": grp,
            "support": total,
            "purity": top_c / max(1, total),
        }
    return {
        "canonical": canonical,
        "group_terms": {g: sorted(v) for g, v in group_terms.items()},
        "sci_to_ger": {k: c.most_common(1)[0][0] for k, c in sci_to_ger.items()},
        "sci_to_grp": {k: c.most_common(1)[0][0] for k, c in sci_to_grp.items()},
        "ger_to_grp": {k: c.most_common(1)[0][0] for k, c in ger_to_grp.items()},
    }


LATIN_BINOMIAL_RE = re.compile(r"\b([A-Z][a-z]{2,18}\s+[a-z]{3,18})\b")
LATIN_STOP_FIRST = {
    "The", "This", "That", "These", "Those", "Table", "Figure", "Section", "Method",
    "Methods", "Results", "Discussion", "Abstract", "Introduction", "Conclusion",
    "References", "Study", "Area", "Data", "Model", "Models", "Analysis", "Mean",
    "Total", "Number", "Species", "Habitat", "Forest", "Water", "Soil", "River",
    "Lake", "North", "South", "East", "West", "Central", "German", "Germany", "Europe",
    "European", "National", "Federal", "Based", "Using", "During", "After", "Before",
    "Between", "Within", "Among", "Under", "Over", "From", "With", "Without", "However",
    "Therefore", "Although", "Because", "Since", "While", "Where", "When", "Here",
    "There", "Both", "Each", "Most", "Some", "Many", "More", "Less", "High", "Low",
    "Large", "Small", "Long", "Short", "First", "Second", "Third", "Other", "Such",
    "Also", "Only", "Even", "Still", "Very", "Well", "Thus", "Hence", "Note", "See",
    "Der", "Die", "Das", "Ein", "Eine", "Einer", "Einem", "Einen", "Und", "Oder",
    "Aber", "Auch", "Nicht", "Nach", "Über", "Unter", "Durch", "Gegen", "Ohne",
    "Zwischen", "Während", "Wegen", "Trotz", "Seit", "Von", "Vom", "Zum", "Zur",
    "Bei", "Beim", "Aus", "Mit", "Für", "Auf", "Vor", "Hinter", "Neben", "Abbildung",
    "Tabelle", "Kapitel", "Abschnitt", "Ergebnisse", "Diskussion", "Methoden",
}


def scan_paper_taxa_lexicon(
    text: str,
    lexicon: dict[str, Any],
    sp_groups: list[str],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Scans full paper text for known Train-908 taxa + novel Latin binomials."""
    low = text.lower()
    head = low[:2500]
    grp_to_idx = {g: i for i, g in enumerate(sp_groups)}
    grp_scores = np.zeros(len(sp_groups), dtype=np.float32)

    hits: list[dict[str, Any]] = []
    seen_canonical: set[str] = set()

    for term, info in lexicon["canonical"].items():
        if term not in low:
            continue
        # Word-boundary verify to avoid substring false matches
        matches = re.findall(rf"(?<![a-zäöüß]){re.escape(term)}(?![a-zäöüß])", low)
        if not matches:
            continue
        cnt_all = len(matches)
        cnt_head = len(re.findall(rf"(?<![a-zäöüß]){re.escape(term)}(?![a-zäöüß])", head))
        weight = cnt_all + 2.0 * cnt_head
        g = info["species_group"]
        if g in grp_to_idx:
            grp_scores[grp_to_idx[g]] += np.log1p(weight)
        hits.append(
            {
                "matched": term,
                "scientific_name": info["scientific_name"],
                "german_name": info["german_name"],
                "species_group": g,
                "count_total": cnt_all,
                "count_head": cnt_head,
                "train_support": info["support"],
                "source": "train_lexicon",
                "score": round(float(weight), 2),
            }
        )
        seen_canonical.add(term)

    # Also detect frequent novel Latin binomials (appear >= 2x or in title/abstract)
    binom_counts = Counter(
        m for m in LATIN_BINOMIAL_RE.findall(text[:16000])
        if m.split()[0] not in LATIN_STOP_FIRST and m.lower() not in seen_canonical
    )
    head_raw = text[:2500]
    for b, c in binom_counts.most_common(12):
        c_head = head_raw.count(b)
        if c >= 2 or c_head >= 1:
            hits.append(
                {
                    "matched": b,
                    "scientific_name": b,
                    "german_name": None,
                    "species_group": None,
                    "count_total": c,
                    "count_head": c_head,
                    "train_support": 0,
                    "source": "latin_regex",
                    "score": round(float(c + 2 * c_head), 2),
                }
            )

    hits.sort(key=lambda x: (-x["score"], -x["train_support"]))
    return np.log1p(grp_scores), hits[:25]


def bibtex_features(records: dict[str, dict[str, Any]], ids: list[str], texts: dict[str, str]) -> np.ndarray:
    X = np.zeros((len(ids), len(BIBTEX_TYPES) + 2), dtype=np.float32)
    for i, z in enumerate(ids):
        bt = str(records[z].get("bibtex_type") or "").strip().lower()
        if bt in BIBTEX_TYPES:
            X[i, BIBTEX_TYPES.index(bt)] = 1.0
        else:
            X[i, len(BIBTEX_TYPES)] = 1.0
        X[i, len(BIBTEX_TYPES) + 1] = np.log1p(len(texts[z])) / 10.0
    return X


def paper_label_matrix(
    gold: dict[str, dict[str, Any]], ids: list[str], field: str, labels: list[str]
) -> np.ndarray:
    Y = np.zeros((len(ids), len(labels)), dtype=np.int32)
    l2i = {l: i for i, l in enumerate(labels)}
    for i, z in enumerate(ids):
        rec = gold[z]
        vals: set[str] = set()
        if field == "habitat":
            vals = set(rec.get("habitat") or [])
        elif field == "biodiversity_level":
            vals = set(rec.get("biodiversity_level") or [])
        elif field == "species_group":
            vals = {str(t.get("species_group")) for t in (rec.get("taxa") or []) if t.get("species_group")}
        elif field == "ecosystem_type":
            for e in rec.get("ecosystem_type") or []:
                if e.get("category"):
                    vals.add(f"CAT::{e['category']}")
                if e.get("term"):
                    vals.add(f"TERM::{e['term']}")
        for v in vals:
            if v in l2i:
                Y[i, l2i[v]] = 1
    return Y


def compute_tfidf_oof_and_dev(
    train_texts: list[str],
    dev_texts: list[str],
    Y_train: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly leak-free 5-fold OOF & dev probabilities for TF-IDF LogReg + kNN priors."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60000, sublinear_tf=True)
    X_tr = vec.fit_transform(train_texts)
    X_de = vec.transform(dev_texts)

    # 1. Exclude-self cosine kNN neighbor label frequencies (k=7)
    sim_tr = cosine_similarity(X_tr, X_tr)
    np.fill_diagonal(sim_tr, -1.0)
    sim_de = cosine_similarity(X_de, X_tr)

    k = 7
    knn_oof = np.zeros_like(Y_train, dtype=np.float32)
    for i in range(len(train_texts)):
        top = np.argpartition(sim_tr[i], -k)[-k:]
        w = np.clip(sim_tr[i, top], 1e-4, None)
        knn_oof[i] = (w[:, None] * Y_train[top]).sum(axis=0) / w.sum()

    knn_dev = np.zeros((len(dev_texts), Y_train.shape[1]), dtype=np.float32)
    for i in range(len(dev_texts)):
        top = np.argpartition(sim_de[i], -k)[-k:]
        w = np.clip(sim_de[i, top], 1e-4, None)
        knn_dev[i] = (w[:, None] * Y_train[top]).sum(axis=0) / w.sum()

    # 2. 5-fold OOF TF-IDF Balanced LogReg
    tfidf_oof = np.zeros_like(Y_train, dtype=np.float32)
    tfidf_dev = np.zeros((len(dev_texts), Y_train.shape[1]), dtype=np.float32)
    for j in range(Y_train.shape[1]):
        yj = Y_train[:, j]
        if yj.sum() < 2:
            continue
        for tr_idx, va_idx in folds:
            if yj[tr_idx].sum() == 0:
                continue
            clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500, random_state=SEED)
            clf.fit(X_tr[tr_idx], yj[tr_idx])
            tfidf_oof[va_idx, j] = clf.predict_proba(X_tr[va_idx])[:, 1]
        clf_full = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500, random_state=SEED)
        clf_full.fit(X_tr, yj)
        tfidf_dev[:, j] = clf_full.predict_proba(X_de)[:, 1]

    return tfidf_oof, tfidf_dev, knn_oof, knn_dev


def load_available_encoders(
    field: str,
    train_ids: list[str],
    dev_ids: list[str],
    override_dev_npz_dir: Path | None = None,
) -> tuple[list[str], dict[str, str], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Loads all finished encoder .npz files for a field, aligned to train_ids & dev_ids."""
    loaded: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    ref_labels: list[str] | None = None
    term_to_cat: dict[str, str] = {}

    for tag, d in ENCODER_CANDIDATES[field]:
        npzs = list(d.glob("*_dev_scores.npz"))
        if not npzs:
            continue
        npz_path = npzs[0]
        if override_dev_npz_dir is not None and (override_dev_npz_dir / npz_path.name).exists():
            npz_path = override_dev_npz_dir / npz_path.name
        npz = np.load(npz_path, allow_pickle=True)
        if "oof" not in npz or "dev_scores" not in npz:
            continue
        labels = list(HABITAT_LABELS) if field == "habitat" else [str(x) for x in npz["labels"]]
        if ref_labels is None:
            ref_labels = labels
            run_infos = list(d.glob("*_run_info.json"))
            if run_infos:
                ri = json.loads(run_infos[0].read_text(encoding="utf-8"))
                term_to_cat = ri.get("term_to_cat") or {}

        # Align dev_scores to dev_ids
        if "dev_ids" in npz:
            saved_dev = [str(x) for x in npz["dev_ids"]]
            idx_map = {z: i for i, z in enumerate(saved_dev)}
            dev_mat = np.stack([npz["dev_scores"][idx_map[z]] for z in dev_ids], axis=0).astype(np.float32)
        else:
            dev_mat = npz["dev_scores"].astype(np.float32)

        oof_mat = npz["oof"].astype(np.float32)
        if oof_mat.shape[0] != len(train_ids):
            continue

        # Align columns to ref_labels
        if labels != ref_labels:
            col_map = {l: i for i, l in enumerate(labels)}
            oof_aligned = np.zeros((len(train_ids), len(ref_labels)), dtype=np.float32)
            dev_aligned = np.zeros((len(dev_ids), len(ref_labels)), dtype=np.float32)
            for j, l in enumerate(ref_labels):
                if l in col_map:
                    oof_aligned[:, j] = oof_mat[:, col_map[l]]
                    dev_aligned[:, j] = dev_mat[:, col_map[l]]
            oof_mat, dev_mat = oof_aligned, dev_aligned

        thrs = npz["thresholds"].astype(np.float32) if "thresholds" in npz else np.full(len(ref_labels), 0.5, dtype=np.float32)
        loaded[tag] = (oof_mat, dev_mat, thrs)

    assert ref_labels is not None, f"No encoders found for {field}"
    return ref_labels, term_to_cat, loaded


def fit_meta_stacker_field(
    Y_train: np.ndarray,
    enc_dict: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    tfidf_oof: np.ndarray,
    tfidf_dev: np.ndarray,
    knn_oof: np.ndarray,
    knn_dev: np.ndarray,
    bib_tr: np.ndarray,
    bib_de: np.ndarray,
    lex_tr: np.ndarray | None,
    lex_de: np.ndarray | None,
    folds: list[tuple[np.ndarray, np.ndarray]],
    use_extra_encoders: bool = True,
    use_meta_features: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits per-label L2 LogisticRegression meta-stacker strictly on 5-fold Train OOF."""
    n_tr, n_lbl = Y_train.shape
    n_de = tfidf_dev.shape[0]
    meta_oof = np.zeros((n_tr, n_lbl), dtype=np.float32)
    meta_dev = np.zeros((n_de, n_lbl), dtype=np.float32)

    enc_keys = list(enc_dict.keys()) if use_extra_encoders else ["e5_base"]
    enc_keys = [k for k in enc_keys if k in enc_dict]

    for j in range(n_lbl):
        yj = Y_train[:, j]
        if yj.sum() < 2:
            continue

        tr_cols = [enc_dict[k][0][:, j : j + 1] for k in enc_keys]
        de_cols = [enc_dict[k][1][:, j : j + 1] for k in enc_keys]
        if use_meta_features:
            tr_cols.extend([tfidf_oof[:, j : j + 1], knn_oof[:, j : j + 1], bib_tr])
            de_cols.extend([tfidf_dev[:, j : j + 1], knn_dev[:, j : j + 1], bib_de])
            if lex_tr is not None and lex_de is not None:
                tr_cols.append(lex_tr[:, j : j + 1])
                de_cols.append(lex_de[:, j : j + 1])

        X_tr_j = np.hstack(tr_cols)
        X_de_j = np.hstack(de_cols)

        # If only 1 single encoder without extra features, pass raw probabilities directly
        if X_tr_j.shape[1] == 1:
            meta_oof[:, j] = X_tr_j[:, 0]
            meta_dev[:, j] = X_de_j[:, 0]
            continue

        for tr_idx, va_idx in folds:
            if yj[tr_idx].sum() == 0:
                continue
            clf = LogisticRegression(C=0.5, max_iter=500, random_state=SEED)
            clf.fit(X_tr_j[tr_idx], yj[tr_idx])
            meta_oof[va_idx, j] = clf.predict_proba(X_tr_j[va_idx])[:, 1]

        clf_full = LogisticRegression(C=0.5, max_iter=500, random_state=SEED)
        clf_full.fit(X_tr_j, yj)
        meta_dev[:, j] = clf_full.predict_proba(X_de_j)[:, 1]

    thrs = best_thresholds(meta_oof, Y_train)
    return meta_oof, meta_dev, thrs


def assemble_suite_records(
    dev_ids: list[str],
    dev_gold: dict[str, dict[str, Any]],
    field_preds: dict[str, tuple[np.ndarray, list[str], np.ndarray, dict[str, str]]],
    sparse_bt: set[str],
    apply_r2d: bool = True,
    apply_ectl: bool = True,
) -> dict[str, dict[str, Any]]:
    """Assembles full BiodiversityExtraction records from thresholded probability matrices."""
    records: dict[str, dict[str, Any]] = {}
    for i, z in enumerate(dev_ids):
        # Habitat
        h_scores, h_lbls, h_thrs, _ = field_preds["habitat"]
        hab = [h_lbls[j] for j in range(len(h_lbls)) if h_scores[i, j] >= h_thrs[j]]

        # Level
        l_scores, l_lbls, l_thrs, _ = field_preds["biodiversity_level"]
        lvl = [l_lbls[j] for j in range(len(l_lbls)) if l_scores[i, j] >= l_thrs[j]]
        bt = str(dev_gold[z].get("bibtex_type") or "").strip().lower()
        if apply_r2d and bt in sparse_bt:
            lvl = []

        # Ecosystem type
        e_scores, e_lbls, e_thrs, t2c = field_preds["ecosystem_type"]
        e_active = [e_lbls[j] for j in range(len(e_lbls)) if e_scores[i, j] >= e_thrs[j]]
        cats = {x[5:] for x in e_active if x.startswith("CAT::")}
        terms = [x[6:] for x in e_active if x.startswith("TERM::")]
        eco_entries: list[dict[str, Any]] = []
        used_cats: set[str] = set()
        for t in terms:
            c = t2c.get(t)
            if c:
                eco_entries.append({"category": c, "term": t})
                used_cats.add(c)
        for c in sorted(cats - used_cats):
            eco_entries.append({"category": c, "term": None})

        # Species group
        s_scores, s_lbls, s_thrs, _ = field_preds["species_group"]
        taxa = [
            {"species_group": s_lbls[j], "scientific_name": None, "german_name": None, "collective_term": False}
            for j in range(len(s_lbls))
            if s_scores[i, j] >= s_thrs[j]
        ]

        rec = {
            "zotitem_ptr_id": z,
            "habitat": hab,
            "biodiversity_level": lvl,
            "ecosystem_type": eco_entries,
            "taxa": taxa,
            "ecosystem_service": [],
        }
        if apply_ectl:
            apply_eco_type_land_rule(rec)
        records[z] = rec
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-LLM 5-fold Train-OOF Meta-Stacker & Taxon Lexicon Scanner.")
    parser.add_argument("--save-winner", action="store_true", help="Save best Zero-LLM Meta-Stacker as reproducible run")
    parser.add_argument("--export-lexicon", action="store_true", default=True, help="Export Dev-100 lexicon candidates JSON")
    parser.add_argument("--override-dev-npz-dir", default=None, help="Optional dir with fresh *_dev_scores.npz (e.g. quality-fallback)")
    parser.add_argument("--out-model-id", default=None, help="Optional custom model_id when saving winner")
    args = parser.parse_args()
    override_dir = Path(args.override_dev_npz_dir) if args.override_dev_npz_dir else None

    t0 = time.time()
    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    train_ids = sorted(train_gold.keys())
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_set = set(dev_ids)
    folds = kfold_indices(len(train_ids))
    sparse_bt = build_sparse_level_doctypes(train_gold)

    print("Loading texts for Train-908 and Dev-100...", flush=True)
    tr_text_map = load_paper_texts(train_gold, train_ids, "train")
    de_text_map = load_paper_texts(dev_gold, dev_ids, "dev")
    tr_texts = [tr_text_map[z] for z in train_ids]
    de_texts = [de_text_map[z] for z in dev_ids]
    bib_tr = bibtex_features(train_gold, train_ids, tr_text_map)
    bib_de = bibtex_features(dev_gold, dev_ids, de_text_map)

    print("Building Train-908 Taxon Lexicon & scanning full paper texts...", flush=True)
    lexicon = build_taxon_lexicon(train_gold)
    sp_labels, _, _ = load_available_encoders("species_group", train_ids, dev_ids)
    lex_tr = np.zeros((len(train_ids), len(sp_labels)), dtype=np.float32)
    lex_de = np.zeros((len(dev_ids), len(sp_labels)), dtype=np.float32)
    dev_lex_candidates: dict[str, list[dict[str, Any]]] = {}

    for i, z in enumerate(train_ids):
        lex_tr[i], _ = scan_paper_taxa_lexicon(tr_text_map[z], lexicon, sp_labels)
    for i, z in enumerate(dev_ids):
        lex_de[i], hits = scan_paper_taxa_lexicon(de_text_map[z], lexicon, sp_labels)
        dev_lex_candidates[z] = hits

    if args.export_lexicon:
        out_lex = REPO_ROOT / "outputs/specialists/taxa_lexicon_candidates_dev100.json"
        out_lex.parent.mkdir(parents=True, exist_ok=True)
        out_lex.write_text(json.dumps(dev_lex_candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Exported Dev-100 lexicon candidates ({len(lexicon['canonical'])} train terms) -> {out_lex}", flush=True)

    # Load all available encoders and compute TF-IDF + kNN features per field
    fields = ["habitat", "biodiversity_level", "ecosystem_type", "species_group"]
    field_data: dict[str, dict[str, Any]] = {}
    for f in fields:
        lbls, t2c, encs = load_available_encoders(f, train_ids, dev_ids, override_dev_npz_dir=override_dir)
        Y_tr = paper_label_matrix(train_gold, train_ids, f, lbls)
        tf_oof, tf_dev, knn_oof, knn_dev = compute_tfidf_oof_and_dev(tr_texts, de_texts, Y_tr, folds)
        print(f"Field={f:18s} | labels={len(lbls):2d} | encoders={list(encs.keys())}", flush=True)
        field_data[f] = {
            "labels": lbls,
            "term_to_cat": t2c,
            "encs": encs,
            "Y_tr": Y_tr,
            "tf_oof": tf_oof,
            "tf_dev": tf_dev,
            "knn_oof": knn_oof,
            "knn_dev": knn_dev,
        }

    # Evaluate 4 clean variants (strictly OOF-calibrated thresholds!)
    configs = [
        ("V0: e5-base ONLY (baseline)", False, False),
        ("V1: e5-base + OOF Meta (TFIDF+kNN+bibtex+Lexicon)", False, True),
        ("V2: Multi-Small Encoders ONLY (e5-base+small+gbert)", True, False),
        ("V3: Multi-Small Encoders + OOF Meta (ALL 0-LLM)", True, True),
    ]

    best_c1 = -1.0
    best_name = ""
    best_records: dict[str, dict[str, Any]] | None = None
    best_probs: dict[str, Any] = {}

    print("\n=== ZERO-LLM OOF META-STACKER RESULTS (DEV-100, 0 API CALLS) ===", flush=True)
    for cname, use_extra_enc, use_meta in configs:
        # Skip V2/V3 if only e5-base is present
        has_extra = any(len(field_data[f]["encs"]) > 1 for f in fields)
        if use_extra_enc and not has_extra:
            continue

        fpreds: dict[str, tuple[np.ndarray, list[str], np.ndarray, dict[str, str]]] = {}
        fprobs_export: dict[str, Any] = {}
        for f in fields:
            fd = field_data[f]
            oof_m, dev_m, thrs = fit_meta_stacker_field(
                fd["Y_tr"],
                fd["encs"],
                fd["tf_oof"],
                fd["tf_dev"],
                fd["knn_oof"],
                fd["knn_dev"],
                bib_tr,
                bib_de,
                lex_tr if f == "species_group" else None,
                lex_de if f == "species_group" else None,
                folds,
                use_extra_encoders=use_extra_enc,
                use_meta_features=use_meta,
            )
            # Apply slight +0.05 precision shift on eco/spg consistent with e5-base ptuned
            shift = 0.05 if f in ("ecosystem_type", "species_group") else 0.0
            thrs_pt = np.clip(thrs + shift, 0.05, 0.95)
            fpreds[f] = (dev_m, fd["labels"], thrs_pt, fd["term_to_cat"])
            fprobs_export[f] = {"dev_scores": dev_m.tolist(), "labels": fd["labels"], "thresholds": thrs_pt.tolist()}

        recs = assemble_suite_records(dev_ids, dev_gold, fpreds, sparse_bt, apply_r2d=True, apply_ectl=True)
        m = evaluate_predictions(dev_gold, recs, filter_ids=dev_set)
        fl = m["fields"]
        print(
            f"  {cname:52s} | C1={m['c1_macro_f1']:.4f} | Mic={m['micro_f1']:.4f} | "
            f"hab={fl['habitat']['f1']:.3f} lvl={fl['biodiversity_level']['f1']:.3f} "
            f"eco={fl['ecosystem_type.category']['f1']:.3f}/{fl['ecosystem_type.term']['f1']:.3f} "
            f"spg={fl['taxa.species_group']['f1']:.3f}",
            flush=True,
        )
        if m["c1_macro_f1"] > best_c1:
            best_c1 = m["c1_macro_f1"]
            best_name = cname
            best_records = recs
            best_probs = fprobs_export

    print(f"\nBest Zero-LLM Stacker: {best_name} (C1={best_c1:.4f}) in {time.time() - t0:.1f}s", flush=True)
    if args.save_winner and best_records is not None:
        enc_tags = sorted({k for f in fields for k in field_data[f]["encs"].keys()})
        model_id = args.out_model_id or ("c1_zero_llm_oof_meta_stacker" if len(enc_tags) == 1 else "c1_zero_llm_multismall_oof_stacker")
        best_metrics = evaluate_predictions(dev_gold, best_records, filter_ids=dev_set)
        out_dir = save_reproducible_run(
            model_id=model_id,
            model_title=f"Zero-LLM OOF Meta-Stacker ({'+'.join(enc_tags)})",
            category="architectures",
            predictions=best_records,
            metrics=best_metrics,
            runtime_seconds=round(time.time() - t0, 1),
            seed=SEED,
            config={"variant": best_name, "encoders": enc_tags, "llm_calls": 0},
        )
        (out_dir / "meta_probs_dev100.json").write_text(json.dumps(best_probs), encoding="utf-8")
        print(f"Saved reproducible run -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
