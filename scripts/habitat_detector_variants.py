#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Trained per-label habitat detectors (V1/V2/V4, zero API calls)
========================================================================================
- Concept & Goal:
    The 0-API-call experiment: can cheap, locally trained per-label detectors beat the
    habitat F1 of the best LLM pipeline (Minh Qwen = 0.808; our DS pipeline = 0.811;
    best prior classifier = 0.703)? For every paper we make an INDEPENDENT binary
    decision per habitat value ("does this habitat occur in this paper?") for the 6
    schema values: Agrar- und Offenland, Binnengewaesser und Auen, Boden, Kuesten und
    Kuestengewaesser, Urbane Raeume, Wald. This script implements V1 (paper-level
    embedding + one-vs-rest logistic regression), V2 (window-level embedding + union
    of window hits -- the recall machine for breadth papers) and V4 (LightGBM on
    TF-IDF + lexical habitat indicators). V3 (fine-tuned transformer) lives in
    scripts/habitat_detector_v3_finetune.py and runs on a GPU.
- How It Works:
    * Texts: default route "firstpages" = cached train first-pages
      (data/parsed_text/train/<id>_p2.txt) and dev fallback marker_dev -> dev_full ->
      dev, identical to scripts/supervised_baseline.py so deltas are one-factor.
      Optional route "grobid" uses the GROBID route texts instead.
    * V1: multilingual-e5-small (sentence-transformers, "passage: " prefix, mean
      pooling) embeds each paper text (capped at 8k chars) into one 384-d vector.
      Six one-vs-rest logistic regressions (class_weight=balanced) predict the
      probability of each habitat value.
    * V2: same embedder applied to ~400-char windows (stride 200, within the same 8k
      char cap). A window-level logistic regression scores every (window, habitat)
      pair; the paper-level score is the MAX window probability per habitat (union
      semantics). Breadth papers that mention a habitat only once, deep in the text,
      should be caught here.
    * V4: LightGBM (one binary model per habitat value) on the union of word-level
      and char-level TF-IDF plus lexical indicator features (log occurrence counts of
      German habitat terms and their English equivalents).
    * Threshold calibration (eval discipline): thresholds are chosen ONLY from
      5-fold OUT-OF-FOLD predictions on the 908 train papers. For each habitat value
      the threshold maximizing label-F1 on OOF scores wins (grid 0.05..0.95). Dev-100
      is never touched except for the final reported score. V2 folds are grouped by
      paper so no paper's windows leak across the fold boundary.
    * Evaluation: src/evaluation/evaluator.py on Dev-100 (habitat field is the
      deliverable; the other 8 fields are empty by construction, so C1 macro is not
      meaningful for a habitat-only run and is reported but flagged).
- Results on Dev Set:
    Printed at the end of the run log and stored per variant in
    outputs/habitat_detectors/<model_id>/<model_id>_metrics.json. See
    outputs/habitat_detectors/COMPARISON.md for the final table including V3.
    Measured habitat P/R/F1 on Dev-100 (route firstpages, e5-small, train-OOF
    thresholds; log: outputs/habitat_detectors/run_v1v2v4_firstpages.log):
    - V1 paper-level OvR LogReg:   0.7280 / 0.6594 / 0.6920 (OOF micro 0.7142)
    - V2 window union (max):       0.6786 / 0.6884 / 0.6835 (OOF micro 0.7164)
    - V2 precision-tuned (+0.05):  0.7885 / 0.5942 / 0.6777
    - V4 LightGBM TF-IDF+lexical:  0.7879 / 0.7174 / 0.7507 (best CPU variant)
    None reaches the 0.703 TF-IDF-classifier x 0.808-target zone: on first-pages
    texts the frozen-embedding classifiers plateau at 0.68-0.75. The fine-tuned
    window transformer V3/V3b/V3c/V3d (scripts/habitat_detector_v3b_window_ft.py,
    gruenau GPU) reaches 0.7863 -- still below the 0.808 LLM-pipeline target.
    Diagnosis: Urbane Raeume (OOF F1 ~0.4-0.5) and Boden (~0.5) dominate the
    error mass for every trained detector; the DS pipeline's edge is precision
    (0.91 vs <= 0.85) from reading the full document.
- Usage (on lenlenovo, from repo root):
    .venv/bin/python scripts/habitat_detector_variants.py
    .venv/bin/python scripts/habitat_detector_variants.py --variants v1,v2
    .venv/bin/python scripts/habitat_detector_variants.py --route grobid --variants v1,v2
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import (  # noqa: E402
    evaluate_predictions,
    extract_field_set,
    load_jsonl_by_id,
    save_reproducible_run,
)

# --------------------------------------------------------------------------- constants
SEED = 42
HABITAT_LABELS = [
    "Agrar- und Offenland",
    "Binnengewässer und Auen",
    "Boden",
    "Küsten und Küstengewässer",
    "Urbane Räume",
    "Wald",
]
EMBED_MODEL_ID = "intfloat/multilingual-e5-small"
# e5 models are trained with instruction prefixes; "passage: " is the correct prefix
# for document embedding and measurably improves embedding quality.
E5_PASSAGE_PREFIX = "passage: "
N_FOLDS = 5
MAX_CHARS = 8000          # paper text cap (task spec), adjustable via --max-chars
WINDOW_SIZE = 400         # V2 window length in characters
WINDOW_STRIDE = 200       # V2 window stride in characters
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}

# Text sources per route. Each directory is tried in order; within a directory all
# suffixes are tried (mirrors scripts/supervised_baseline.py).
ROUTE_DIRS = {
    "firstpages": {
        "train": [("data/parsed_text/train", ("_p2.txt", ".txt"))],
        "dev": [
            ("data/parsed_text/marker_dev", (".md",)),
            ("data/parsed_text/dev_full", ("_full.txt", ".txt")),
            ("data/parsed_text/dev", ("_p2.txt",)),
        ],
    },
    "grobid": {
        "train": [("data/parsed_text/grobid_train", (".txt", ".tei.xml"))],
        "dev": [
            ("data/parsed_text/grobid_dev", (".tei.xml",)),
            ("data/parsed_text/marker_dev", (".md",)),
            ("data/parsed_text/dev_full", ("_full.txt", ".txt")),
        ],
    },
}

# Lexical indicator vocabulary for V4: German schema terms plus frequent English
# equivalents (the corpus mixes German and English papers).
LEXICON = {
    "Agrar- und Offenland": [
        "agrar", "acker", "offenland", "grünland", "wiese", "weide", "brache", "ackerflur",
        "agricultur", "agricultural", "grassland", "meadow", "pasture", "farmland",
        "cropland", "field margin", "hay meadow",
    ],
    "Binnengewässer und Auen": [
        "binnengewässer", "gewässer", "auen", "fluss", "bach", "see", "teich", "auwald",
        "river", "stream", "lake", "pond", "floodplain", "riparian", "freshwater",
        "watercourse", "creek",
    ],
    "Boden": [
        "boden", "bodenkund", "sediment", "humus", "bodenprobe",
        "soil", "sediment",
    ],
    "Küsten und Küstengewässer": [
        "küste", "küstengewässer", "wattenmeer", "nordsee", "ostsee", "düne", "salzwiese",
        "coast", "coastal", "wadden", "north sea", "baltic sea", "intertidal", "salt marsh",
        "estuar", "dune", "seagrass", "shore",
    ],
    "Urbane Räume": [
        "urban", "stadt", "städtisch", "großstadt", "stadtgebiet", "begrün", "straßenbaum",
        "city", "cities", "urbanis", "green roof", "street tree", "park", "garden",
        "sealing", "brownfield",
    ],
    "Wald": [
        "wald", "forst", "laubwald", "nadelwald", "mischwald", "baumkron", "waldrand",
        "forest", "forestry", "woodland", "tree canopy", "silviculture", "stand structure",
    ],
}


# --------------------------------------------------------------------------- text I/O
def tei_to_text(path: Path) -> str | None:
    """Extracts whitespace-normalized plain text from a GROBID TEI XML file."""
    try:
        root = ET.fromstring(path.read_text(encoding="utf-8", errors="ignore"))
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


def read_paper_text(
    directory: Path, zid: str, suffixes: tuple[str, ...]
) -> tuple[str, str] | None:
    """Loads one paper's text from a directory; returns (text, file_name) or None."""
    for suffix in suffixes:
        path = directory / f"{zid}{suffix}"
        if not path.exists():
            continue
        if suffix == ".tei.xml":
            text = tei_to_text(path)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        if text and text.strip():
            return text, path.name
    return None


def load_split_texts(
    dirs_spec: list[tuple[str, tuple[str, ...]]], ids: list[str]
) -> tuple[list[str], dict[str, str]]:
    """
    Loads texts for all ids with per-paper directory fallback (first dir that has the
    paper wins). Returns (texts in id order, source directory name per id).
    """
    texts: list[str] = []
    sources: dict[str, str] = {}
    for zid in ids:
        found = None
        for dir_spec, suffixes in dirs_spec:
            hit = read_paper_text(REPO_ROOT / dir_spec, zid, suffixes)
            if hit is not None:
                found = (hit[0][:MAX_CHARS], Path(dir_spec).name)
                break
        if found is None:
            texts.append("")
            sources[zid] = "missing"
        else:
            texts.append(found[0])
            sources[zid] = found[1]
    return texts, sources


def make_windows(text: str, size: int = WINDOW_SIZE, stride: int = WINDOW_STRIDE) -> list[str]:
    """Splits a text into overlapping character windows (last window may be short)."""
    if not text.strip():
        return []
    if len(text) <= size:
        return [text]
    return [text[i: i + size] for i in range(0, len(text) - size + 1, stride)]


# ----------------------------------------------------------------------- embedding API
class E5Embedder:
    """Lazy-loading multilingual-e5-small embedder with a fingerprint-guarded disk cache."""

    def __init__(self, cache_dir: Path):
        self.model = None
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(EMBED_MODEL_ID, device="cpu")
        return self.model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embeds raw texts (adds the e5 passage prefix; empty texts get a stable stub)."""
        model = self._ensure_model()
        prefixed = [f"{E5_PASSAGE_PREFIX}{t}" if t.strip() else "passage: (empty)" for t in texts]
        emb = model.encode(prefixed, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
        return emb.astype(np.float32)

    def encode_cached(self, key: str, texts: list[str]) -> np.ndarray:
        """encode() with a .npy cache; re-embedded only when the fingerprint changes."""
        path = self.cache_dir / f"{key}.npy"
        meta_path = self.cache_dir / f"{key}.meta.json"
        fingerprint = {
            "model": EMBED_MODEL_ID,
            "n": len(texts),
            "prefix": E5_PASSAGE_PREFIX,
            "max_chars": MAX_CHARS,
            "first_id_char": len(texts[0]) if texts else 0,
        }
        if path.exists() and meta_path.exists():
            if json.loads(meta_path.read_text()) == fingerprint:
                arr = np.load(path)
                if arr.shape[0] == len(texts):
                    return arr
        arr = self.encode(texts)
        np.save(path, arr)
        meta_path.write_text(json.dumps(fingerprint))
        return arr


# ------------------------------------------------------------------ training utilities
def paper_label_matrix(gold: dict[str, dict], ids: list[str]) -> np.ndarray:
    """(n_papers, 6) float matrix with 1.0 where the gold habitat value is present."""
    mat = np.zeros((len(ids), len(HABITAT_LABELS)), dtype=np.float32)
    label_to_idx = {v: i for i, v in enumerate(HABITAT_LABELS)}
    for row, zid in enumerate(ids):
        for value in extract_field_set(gold.get(zid, {}), "habitat"):
            if value in label_to_idx:
                mat[row, label_to_idx[value]] = 1.0
    return mat


def best_thresholds(scores: np.ndarray, labels: np.ndarray, grid=THRESHOLD_GRID) -> list[float]:
    """Per-label threshold maximizing label-F1 on (OOF) scores. Vectorized sweep."""
    thresholds = []
    for j in range(scores.shape[1]):
        s, y = scores[:, j], labels[:, j] > 0
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            pred = s >= t
            tp = float(np.sum(pred & y))
            fp = float(np.sum(pred & ~y))
            fn = float(np.sum(~pred & y))
            denom = 2 * tp + fp + fn
            f1 = (2 * tp / denom) if denom > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thresholds.append(best_t)
    return thresholds


def per_label_metrics(scores: np.ndarray, labels: np.ndarray, thresholds: list[float]) -> dict:
    """Per-label P/R/F1 plus micro P/R/F1 for a score matrix under given thresholds."""
    out: dict = {}
    tp_all = fp_all = fn_all = 0
    for j, label in enumerate(HABITAT_LABELS):
        pred = scores[:, j] >= thresholds[j]
        gold = labels[:, j] > 0
        tp = int(np.sum(pred & gold))
        fp = int(np.sum(pred & ~gold))
        fn = int(np.sum(~pred & gold))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[label] = {"precision": round(prec, 4), "recall": round(rec, 4),
                      "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn,
                      "threshold": thresholds[j]}
        tp_all += tp
        fp_all += fp
        fn_all += fn
    micro_p = tp_all / (tp_all + fp_all) if tp_all + fp_all else 0.0
    micro_r = tp_all / (tp_all + fn_all) if tp_all + fn_all else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if micro_p + micro_r else 0.0
    out["micro"] = {"precision": round(micro_p, 4), "recall": round(micro_r, 4),
                    "f1": round(micro_f1, 4)}
    return out


def kfold_indices(n: int, k: int = N_FOLDS, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Deterministic shuffled k-fold split over paper indices (train_idx, val_idx).
    Pure numpy (no sklearn) so the identical split can be reused by the V3 script
    on the GPU server where scikit-learn is not installed.
    """
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    splits = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((train, val))
    return splits


def fit_ovr_logreg(X: np.ndarray, Y: np.ndarray):
    """Fits one one-vs-rest logistic regression over all 6 habitat labels."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    clf = OneVsRestClassifier(
        LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=SEED),
        n_jobs=1,
    )
    clf.fit(X, Y)
    return clf


# ---------------------------------------------------------------------- variant models
def run_v1(train_texts, Y_train, dev_texts, embedder, cache_key: str) -> dict:
    """V1: one e5 embedding per paper -> OvR LogReg -> train-OOF thresholds."""
    X_train = embedder.encode_cached(f"{cache_key}_paper_train", train_texts)
    X_dev = embedder.encode_cached(f"{cache_key}_paper_dev", dev_texts)
    print(f"[v1] paper embeddings: train {X_train.shape}, dev {X_dev.shape}")

    # Out-of-fold probabilities per paper (each fold scored by a model that never saw it)
    oof = np.zeros_like(Y_train)
    for train_idx, val_idx in kfold_indices(len(train_texts)):
        clf = fit_ovr_logreg(X_train[train_idx], Y_train[train_idx])
        oof[val_idx] = clf.predict_proba(X_train[val_idx])
    thresholds = best_thresholds(oof, Y_train)
    oof_metrics = per_label_metrics(oof, Y_train, thresholds)

    # Final model on all 908 train papers -> dev probabilities
    clf = fit_ovr_logreg(X_train, Y_train)
    dev_scores = clf.predict_proba(X_dev)

    return {"dev_scores": dev_scores, "thresholds": thresholds,
            "oof_metrics": oof_metrics, "oof_scores": oof}


def run_v2(train_ids, train_texts, Y_train, dev_ids, dev_texts, embedder, cache_key: str) -> dict:
    """V2: window-level e5 embeddings -> window OvR LogReg -> paper score = max (union)."""
    # Build stable window lists per paper and record each paper's row span in the stack.
    def build_windows(texts, ids):
        win_texts: list[str] = []
        spans: dict[str, tuple[int, int]] = {}
        for zid, text in zip(ids, texts):
            start = len(win_texts)
            win_texts.extend(make_windows(text))
            spans[zid] = (start, len(win_texts))
        return win_texts, spans

    train_win_texts, train_spans = build_windows(train_texts, train_ids)
    dev_win_texts, dev_spans = build_windows(dev_texts, dev_ids)
    print(f"[v2] train windows: {len(train_win_texts)} | dev windows: {len(dev_win_texts)}")

    X_train_w = embedder.encode_cached(f"{cache_key}_win_train", train_win_texts)
    X_dev_w = embedder.encode_cached(f"{cache_key}_win_dev", dev_win_texts)

    def expand(paper_indices) -> tuple[np.ndarray, np.ndarray]:
        """Maps paper indices to (window row indices, repeated paper labels)."""
        rows: list[int] = []
        labels: list[np.ndarray] = []
        for i in paper_indices:
            zid = train_ids[int(i)]
            s, e = train_spans[zid]
            rows.extend(range(s, e))
            labels.extend([Y_train[int(i)]] * (e - s))
        return (np.asarray(rows, dtype=np.int64),
                np.asarray(labels, dtype=np.float32) if labels else np.zeros((0, Y_train.shape[1]), np.float32))

    # Out-of-fold paper-level scores; folds are grouped BY PAPER (no window leakage).
    oof = np.zeros_like(Y_train)
    for train_idx, val_idx in kfold_indices(len(train_ids)):
        tr_rows, tr_labels = expand(train_idx)
        clf = fit_ovr_logreg(X_train_w[tr_rows], tr_labels)
        for i in val_idx:
            zid = train_ids[int(i)]
            s, e = train_spans[zid]
            if e > s:
                oof[i] = clf.predict_proba(X_train_w[s:e]).max(axis=0)
    thresholds = best_thresholds(oof, Y_train)
    oof_metrics = per_label_metrics(oof, Y_train, thresholds)

    # Final window model on all train windows -> dev paper scores via max-union.
    all_rows, all_labels = expand(np.arange(len(train_ids)))
    clf = fit_ovr_logreg(X_train_w[all_rows], all_labels)
    dev_scores = np.zeros((len(dev_ids), len(HABITAT_LABELS)), dtype=np.float32)
    for i, zid in enumerate(dev_ids):
        s, e = dev_spans[zid]
        if e > s:
            dev_scores[i] = clf.predict_proba(X_dev_w[s:e]).max(axis=0)

    return {"dev_scores": dev_scores, "thresholds": thresholds,
            "oof_metrics": oof_metrics, "oof_scores": oof,
            "n_train_windows": len(train_win_texts), "n_dev_windows": len(dev_win_texts)}


def lexicon_counts(text: str) -> list[float]:
    """Log-scaled occurrence counts of the habitat lexicon terms (lowercased matching)."""
    low = text.lower()
    return [float(np.log1p(sum(low.count(term) for term in terms))) for terms in LEXICON.values()]


def run_v4(train_texts, Y_train, dev_texts) -> dict | None:
    """V4: LightGBM on word+char TF-IDF plus lexical habitat indicators."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer

    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        print("[v4] lightgbm not installed -> skipping V4 (pip install lightgbm)")
        return None

    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                               sublinear_tf=True, max_features=60000)
    Xw_tr = word_vec.fit_transform(train_texts)
    Xc_tr = char_vec.fit_transform(train_texts)
    Xw_de = word_vec.transform(dev_texts)
    Xc_de = char_vec.transform(dev_texts)
    lex_tr = csr_matrix(np.asarray([lexicon_counts(t) for t in train_texts], dtype=np.float32))
    lex_de = csr_matrix(np.asarray([lexicon_counts(t) for t in dev_texts], dtype=np.float32))
    X_train = hstack([Xw_tr, Xc_tr, lex_tr]).tocsr()
    X_dev = hstack([Xw_de, Xc_de, lex_de]).tocsr()
    print(f"[v4] feature matrix: {X_train.shape[1]} features")

    def fit_label(X, y):
        return LGBMClassifier(
            objective="binary", n_estimators=400, learning_rate=0.05, num_leaves=31,
            class_weight="balanced", random_state=SEED, n_jobs=4, verbose=-1,
        ).fit(X, y)

    # Out-of-fold probabilities per label; identical folds as V1/V2 (pure numpy split).
    oof = np.zeros_like(Y_train)
    for train_idx, val_idx in kfold_indices(len(train_texts)):
        for j in range(len(HABITAT_LABELS)):
            model = fit_label(X_train[train_idx], Y_train[train_idx, j])
            oof[val_idx, j] = model.predict_proba(X_train[val_idx])[:, 1]
    thresholds = best_thresholds(oof, Y_train)
    oof_metrics = per_label_metrics(oof, Y_train, thresholds)

    dev_scores = np.zeros((len(dev_texts), len(HABITAT_LABELS)), dtype=np.float32)
    for j in range(len(HABITAT_LABELS)):
        model = fit_label(X_train, Y_train[:, j])
        dev_scores[:, j] = model.predict_proba(X_dev)[:, 1]

    return {"dev_scores": dev_scores, "thresholds": thresholds,
            "oof_metrics": oof_metrics, "oof_scores": oof}


# ------------------------------------------------------------------------- evaluation
def build_pred_records(dev_ids: list[str], dev_scores: np.ndarray, thresholds: list[float]) -> dict:
    """Turns a score matrix + thresholds into evaluator-compatible prediction records."""
    preds = {}
    for i, zid in enumerate(dev_ids):
        labels = [HABITAT_LABELS[j] for j in range(len(HABITAT_LABELS))
                  if dev_scores[i, j] >= thresholds[j]]
        preds[zid] = {"zotitem_ptr_id": zid, "habitat": labels}
    return preds


def habitat_only_metrics(pred_records, dev_gold, dev_ids):
    """Runs the official evaluator restricted to the 100 dev papers (habitat-only run)."""
    return evaluate_predictions(dev_gold, pred_records, filter_ids=set(dev_ids))


def write_per_paper(out_dir: Path, model_id: str, dev_ids, dev_gold, pred_records,
                    dev_scores, dev_sources, route: str) -> None:
    """Mandatory per-paper record (AGENTS.md section 3.5): correctness + pipeline state."""
    with open(out_dir / f"{model_id}_per_paper.jsonl", "w", encoding="utf-8") as fh:
        for i, zid in enumerate(dev_ids):
            gold_h = sorted(extract_field_set(dev_gold.get(zid, {}), "habitat"))
            pred_h = sorted(pred_records[zid]["habitat"])
            fh.write(json.dumps({
                "zotitem_ptr_id": zid,
                "field": "habitat",
                "correct": gold_h == pred_h,
                "gold": gold_h,
                "pred": pred_h,
                "scores": {l: round(float(dev_scores[i, j]), 4)
                           for j, l in enumerate(HABITAT_LABELS)},
                "text_source": dev_sources.get(zid, "unknown"),
                "pipeline": {"parser": route, "model_id": model_id,
                             "cache_source": route},
            }, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------- main
def persist_run(model_id, title, res, thresholds, dev_ids, dev_gold, dev_scores,
                dev_sources, route, config, runtime, out_root, args_category,
                train_ids=None) -> dict:
    """Saves all standardized artifacts for one finished variant and returns metrics."""
    pred_records = build_pred_records(dev_ids, dev_scores, thresholds)
    metrics = habitat_only_metrics(pred_records, dev_gold, dev_ids)

    dev_labels = paper_label_matrix(dev_gold, dev_ids)
    metrics["habitat_per_label_dev"] = per_label_metrics(dev_scores, dev_labels, thresholds)
    metrics["habitat_per_label_train_oof"] = res["oof_metrics"]
    metrics["thresholds"] = {l: t for l, t in zip(HABITAT_LABELS, thresholds)}
    metrics["note"] = ("habitat-only run: all other fields empty by construction, "
                       "so C1/C2b macro scores are NOT meaningful for this model.")

    extra = {
        f"{model_id}_thresholds.json": {
            "labels": HABITAT_LABELS,
            "thresholds": thresholds,
            "threshold_selection": "max label-F1 on 5-fold train-OOF predictions",
            "oof_per_label_f1": {l: res["oof_metrics"][l]["f1"] for l in HABITAT_LABELS},
        },
    }
    out_dir = save_reproducible_run(
        model_id=model_id, model_title=title, category=args_category,
        predictions=pred_records, metrics=metrics, runtime_seconds=runtime,
        seed=SEED, config=config, extra_artifacts=extra,
    )
    write_per_paper(Path(out_dir), model_id, dev_ids, dev_gold, pred_records,
                    dev_scores, dev_sources, route)
    return metrics


def main() -> None:
    global MAX_CHARS
    parser = argparse.ArgumentParser(
        description="Habitat per-label detectors: V1 (paper e5+OvR), V2 (window union), V4 (LightGBM)."
    )
    parser.add_argument("--route", choices=["firstpages", "grobid"], default="firstpages",
                        help="Text route (default: firstpages, comparable to supervised_baseline).")
    parser.add_argument("--variants", default="v1,v2,v4", help="Comma list of variants to run.")
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS, help="Paper text char cap.")
    parser.add_argument("--category", default="habitat_detectors",
                        help="Output category under outputs/.")
    args = parser.parse_args()

    MAX_CHARS = args.max_chars
    variants = [v.strip().lower() for v in args.variants.split(",") if v.strip()]
    route = args.route
    cache_key = f"{route}_mc{MAX_CHARS}"

    out_root = REPO_ROOT / "outputs" / args.category
    out_root.mkdir(parents=True, exist_ok=True)

    # ----- gold data
    train_gold = load_jsonl_by_id(REPO_ROOT / "data" / "gold" / "train.jsonl")
    dev_gold = load_jsonl_by_id(REPO_ROOT / "data" / "gold" / "dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data" / "gold" / "dev_100_ids.txt")
               .read_text(encoding="utf-8").splitlines() if l.strip()]
    train_ids = sorted(train_gold.keys())
    Y_train = paper_label_matrix(train_gold, train_ids)
    print(f"train papers: {len(train_ids)} | dev papers: {len(dev_ids)} | "
          f"train label sum: {int(Y_train.sum())}")

    # ----- texts
    t0 = time.time()
    train_texts, train_sources = load_split_texts(ROUTE_DIRS[route]["train"], train_ids)
    dev_texts, dev_sources = load_split_texts(ROUTE_DIRS[route]["dev"], dev_ids)
    n_missing_train = sum(1 for s in train_sources.values() if s == "missing")
    n_missing_dev = sum(1 for s in dev_sources.values() if s == "missing")
    print(f"texts loaded in {time.time() - t0:.1f}s | missing train: {n_missing_train} | "
          f"missing dev: {n_missing_dev}")

    embedder = E5Embedder(cache_dir=out_root / "cache")
    finished: list[tuple[str, dict]] = []

    for variant in variants:
        t0 = time.time()
        if variant == "v1":
            model_id = f"hab_v1_e5_paper_ovr_{route}"
            title = "V1: e5-small paper embedding + OvR LogReg (train-OOF thresholds)"
            res = run_v1(train_texts, Y_train, dev_texts, embedder, cache_key)
            config = {"embedding_model": EMBED_MODEL_ID, "max_chars": MAX_CHARS,
                      "classifier": "OneVsRest LogisticRegression(C=1, balanced)",
                      "threshold_selection": "5-fold train-OOF, per-label max-F1",
                      "route": route, "provider": "local CPU lenlenovo",
                      "train_text_dir": ROUTE_DIRS[route]["train"][0][0],
                      "dev_text_dirs": [d for d, _ in ROUTE_DIRS[route]["dev"]]}
            metrics = persist_run(model_id, title, res, res["thresholds"], dev_ids, dev_gold,
                                  res["dev_scores"], dev_sources, route, config,
                                  time.time() - t0, out_root, args.category)
            finished.append((model_id, metrics))
        elif variant == "v2":
            model_id = f"hab_v2_e5_window_union_{route}"
            title = "V2: e5-small window embeddings + union (max) + train-OOF thresholds"
            res = run_v2(train_ids, train_texts, Y_train, dev_ids, dev_texts, embedder, cache_key)
            config = {"embedding_model": EMBED_MODEL_ID, "window_size_chars": WINDOW_SIZE,
                      "window_stride_chars": WINDOW_STRIDE, "aggregation": "max over windows",
                      "max_chars": MAX_CHARS, "threshold_selection": "paper-level 5-fold train-OOF",
                      "route": route, "provider": "local CPU lenlenovo",
                      "n_train_windows": res.get("n_train_windows")}
            metrics = persist_run(model_id, title, res, res["thresholds"], dev_ids, dev_gold,
                                  res["dev_scores"], dev_sources, route, config,
                                  time.time() - t0, out_root, args.category)
            finished.append((model_id, metrics))

            # Precision-tuned companion: +0.05 on every threshold, because the union
            # aggregation is recall-heavy by construction (registered as its own run).
            t0b = time.time()
            tuned = [min(0.95, t + 0.05) for t in res["thresholds"]]
            model_id_t = f"{model_id}_ptuned"
            config_t = {**config, "threshold_shift": 0.05}
            res_t = {**res, "oof_metrics": res["oof_metrics"]}
            metrics_t = persist_run(model_id_t, f"{title} -- thresholds +0.05 (precision-tuned)",
                                    res_t, tuned, dev_ids, dev_gold, res["dev_scores"],
                                    dev_sources, route, config_t, time.time() - t0b,
                                    out_root, args.category)
            finished.append((model_id_t, metrics_t))
        elif variant == "v4":
            model_id = f"hab_v4_lgbm_tfidf_lex_{route}"
            title = "V4: LightGBM on TF-IDF + lexical habitat indicators"
            res = run_v4(train_texts, Y_train, dev_texts)
            if res is None:
                continue
            config = {"classifier": "LGBMClassifier(binary, 400 trees, lr=0.05, balanced)",
                      "features": "word TF-IDF + char_wb TF-IDF + lexical indicators",
                      "max_chars": MAX_CHARS, "route": route,
                      "provider": "local CPU lenlenovo"}
            metrics = persist_run(model_id, title, res, res["thresholds"], dev_ids, dev_gold,
                                  res["dev_scores"], dev_sources, route, config,
                                  time.time() - t0, out_root, args.category)
            finished.append((model_id, metrics))
        else:
            print(f"unknown variant '{variant}' -> skipped (supported: v1, v2, v4)")

    # Final human-readable summary across everything this invocation produced.
    print("\n" + "=" * 84)
    print(f"HABITAT DETECTOR SUMMARY (route={route}, Dev-100, official evaluator)")
    print("=" * 84)
    print(f"{'model_id':<48} | {'P':>7} | {'R':>7} | {'habitat F1':>10}")
    print("-" * 84)
    for mid, metrics in finished:
        hab = metrics["fields"]["habitat"]
        print(f"{mid:<48} | {hab['precision']:7.4f} | {hab['recall']:7.4f} | {hab['f1']:10.4f}")
    print("=" * 84)
    print("references: classifier 0.703 | Minh DS 0.790 | Minh Qwen 0.808 | our DS pipeline 0.811")


if __name__ == "__main__":
    main()
