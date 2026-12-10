#!/usr/bin/env python3
"""
EXECUTIVE SUMMARY: Breadth-Gate + Recall-Mode post-processor (0 API calls)
=========================================================================
Concept & Goal:
    The failure analysis of the Phase-9 flagship (outputs/failure_analysis_best_pipeline.md)
    names *breadth documents* as the top habitat / biodiversity_level error class: policy
    strategies, species lists, textbooks and atlas-style reports are annotated with 5-6 of
    the 6 habitats and 6-7 of the 7 biodiversity levels, while an empirical-focus extractor
    conservatively emits 1-2 labels. This script tests the hypothesis that a *cheap,
    train-gold-only gate* can detect such documents from metadata + surface text cues and
    then switch habitat / biodiversity_level into a RECALL mode (emit every enum the text
    mentions) instead of the conservative mode.

How It Works:
    1. Breadth labels come ONLY from train gold (908 papers, never Dev):
       breadth = (>=3 gold habitat labels) OR (>=3 gold biodiversity_level labels).
       That definition reproduces exactly the 7 `breadth_doc` papers of the Dev-100 audit,
       so the gate is measured against the same concept the error report uses.
    2. Features are deliberately simple and metadata-driven (they must generalise):
       log PDF bytes, log text chars/words, number of the 6 habitat enums and of the
       7 level enums *mentioned* in the text (bilingual regex lexicon reused from
       src/models/base_models/dictionary_baseline.py), title length + document-type cue
       count (review / strategy / list / catalogue / red list / policy / ...), bibtex_type
       one-hot and bibtex year. Text is word+char TF-IDF (title + first 6k chars).
    3. Classifier: L2 logistic regression on [TF-IDF | scaled numeric features],
       class_weight=balanced. 5-fold StratifiedKFold out-of-fold (OOF) probabilities on
       train select the operating threshold: the highest-recall threshold whose OOF gate
       PRECISION is still >= 0.60 (the task's hard constraint -- a low-precision gate would
       amplify the over-emission problem instead of fixing it).
    4. Dev-100 is scored once with the train-fitted model and the OOF-chosen threshold.
       Gate-alone metrics (precision / recall / F1 on the breadth papers) are reported,
       then the recall mode is applied as a post-process to two baselines:
         * the Phase-9 flagship predictions (sci path below) and
         * the entry-level fusion submission g10_7 (flagship + names + services).
       Recall mode: if the gate fires AND the baseline emitted < 3 habitat labels, add
       every habitat enum whose lexicon hits the text (capped at 6); the same rule is
       applied to biodiversity_level (< 3 labels -> add mentioned levels, capped at 6).
    5. Artifacts (all under outputs/breadth_gate/): metrics JSON, ASCII report, per-paper
       gate scores, post-processed predictions and a per-paper correctness record for the
       flagship variant (AGENTS.md section 3.5 "per-paper proof").

Results on Dev Set: see outputs/breadth_gate/breadth_gate_report.txt (written by the run;
the numbers are not duplicated here on purpose -- the report is the single source).

Usage (on lenlenovo, from the repo root):
    .venv/bin/python scripts/breadth_gate.py
    .venv/bin/python scripts/breadth_gate.py --flagship-predictions <path> --fusion-jsonl <path>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import (  # noqa: E402
    C1_FIELDS,
    C2B_EXTRA_FIELDS,
    evaluate_predictions,
    extract_field_set,
    load_jsonl_by_id,
)

# ----------------------------------------------------------------------------- constants
SEED = 42
HABITAT_LABELS = [
    "Agrar- und Offenland",
    "Binnengewässer und Auen",
    "Boden",
    "Küsten und Küstengewässer",
    "Urbane Räume",
    "Wald",
]
LEVEL_LABELS = [
    "Artenvielfalt",
    "Funktionelle Diversität",
    "Genetische Diversität",
    "Habitatdiversität",
    "Phylogenetische Diversität",
    "Strukturelle Diversität",
    "Zusammensetzung der Artengemeinschaft",
]
BIBTEX_TYPES = [
    "article",
    "techreport",
    "book",
    "misc",
    "incollection",
    "inproceedings",
    "phdthesis",
]
# Document-type / outlet cues in titles and headers (breadth documents are policy
# strategies, species lists, catalogues, textbooks and assessments).
TITLE_CUES = [
    r"\breview\b",
    r"\bstrateg",
    r"\bledger\b",
    r"\bliste\b",
    r"\bcatalog",
    r"\bhandbuch",
    r"\bhandbook",
    r"\bleitfaden",
    r"\batlas\b",
    r"\breport\b",
    r"\bbericht",
    r"\bassessment",
    r"\bchecklist\b",
    r"\binventor",
    r"\binvasi",
    r"\bunion list",
    r"\bunionliste",
    r"\bpolicy\b",
    r"\brichtlinie",
    r"\bverordnung",
    r"\bprogramme?\b",
    r"\btextbook",
    r"\bvolume\b",
    r"\benzyklop",
    r"\bencyclop",
    r"\bfauna\b",
    r"\bflora\b",
    r"\bspecies list",
    r"\broteliste\b",
    r"\brote liste\b",
    r"\bred list",
    r"\bhandlungs",
    r"\bweissbuch",
    r"\bwhite paper",
]
TITLE_CUE_RE = re.compile("|".join(TITLE_CUES), re.IGNORECASE)
# Enum-mention lexicons for the "which schema values does this text name?" feature and
# for recall-mode emission. They extend the bilingual vocabulary of
# src/models/base_models/dictionary_baseline.py but drop its English homograph traps
# (e.g. the bare "\bsee\b" lake cue would fire on every English paper) because the gate
# and the emission source must stay precise.
HABITAT_MENTION_PATTERNS: dict[str, list[str]] = {
    "Agrar- und Offenland": [
        r"agrar", r"acker", r"offenland", r"grünland", r"wiese", r"weide", r"brache",
        r"agricultur", r"farmland", r"grassland", r"meadow", r"pasture", r"cropland",
        r"arable", r"field margin", r"cereal",
    ],
    "Binnengewässer und Auen": [
        r"binnengewässer", r"gewässer", r"\bauen?\b", r"fluss", r"bach", r"teich", r"auwald",
        r"\bsee[n]?\b", r"ufer", r"\briver", r"\bstream", r"\blakes?\b", r"\bpond", r"floodplain",
        r"riparian", r"freshwater", r"watercourse", r"\bcreek", r"wetland",
    ],
    "Boden": [
        r"boden", r"böden", r"humus", r"bodenprobe", r"bodentier", r"\bsoil", r"rhizosphere",
        r"earthworm", r"regenwurm",
    ],
    "Küsten und Küstengewässer": [
        r"küste", r"küstengewässer", r"wattenmeer", r"nordsee", r"ostsee", r"düne", r"salzwiese",
        r"coast", r"wadden", r"north sea", r"baltic sea", r"intertidal", r"salt marsh",
        r"estuar", r"\bdune", r"seagrass", r"\bshore", r"\bmarine\b",
    ],
    "Urbane Räume": [
        r"urban", r"stadt", r"städtisch", r"großstadt", r"stadtgebiet", r"straßenbaum",
        r"\bcity\b", r"\bcities\b", r"green roof", r"street tree", r"brownfield",
    ],
    "Wald": [
        r"wald", r"forst", r"laubwald", r"nadelwald", r"mischwald", r"baumkron", r"waldrand",
        r"forest", r"woodland", r"silvicultur", r"tree canopy", r"stand structure",
    ],
}
LEVEL_MENTION_PATTERNS: dict[str, list[str]] = {
    "Artenvielfalt": [
        r"species richness", r"species diversity", r"artenvielfalt", r"artenreichtum",
        r"species number", r"artenzahl",
    ],
    "Zusammensetzung der Artengemeinschaft": [
        r"community composition", r"assemblage", r"species composition", r"artengemeinschaft",
        r"zusammensetzung", r"artenspektrum", r"species assemblage",
    ],
    "Funktionelle Diversität": [
        r"functional diversity", r"functional trait", r"funktionelle diver",
        r"funktioneller", r"trait diversity",
    ],
    "Genetische Diversität": [
        r"genetic diversity", r"microsatellite", r"genetische diver", r"population genetics",
        r"haplotyp", r"genetische variabilität",
    ],
    "Habitatdiversität": [
        r"habitat diversity", r"habitat heterogeneity", r"habitatvielfalt", r"landschaftsstruktur",
        r"habitat heterogeneity",
    ],
    "Strukturelle Diversität": [
        r"structural diversity", r"stand structure", r"strukturelle diver", r"strukturvielfalt",
        r"vertical structure",
    ],
    "Phylogenetische Diversität": [
        r"phylogenetic", r"phylogenetische", r"phylogenetisch",
    ],
}
HABITAT_PATTERNS = {
    label: re.compile("|".join(pats), re.IGNORECASE) for label, pats in HABITAT_MENTION_PATTERNS.items()
}
LEVEL_PATTERNS = {
    label: re.compile("|".join(pats), re.IGNORECASE) for label, pats in LEVEL_MENTION_PATTERNS.items()
}

MAX_FEATURE_CHARS = 60000  # text cap for the TF-IDF part (keeps runs fast)
TFIDF_HEAD_CHARS = 6000  # title + first 6k chars dominate the document-type signal
MAX_EMIT = 6  # recall mode caps additions at 6 labels per field (task constraint)
GATE_MIN_PRECISION = 0.60  # hard constraint for the OOF threshold choice
TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}


# ------------------------------------------------------------------------------ text I/O
def tei_to_text(path: Path) -> str | None:
    """Extracts whitespace-normalised plain text from a GROBID TEI XML file."""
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
    if not parts:
        text_el = root.find(".//tei:text", TEI_NS)
        if text_el is not None:
            parts.append(" ".join("".join(text_el.itertext()).split()))
    return " ".join(p for p in parts if p).strip() or None


def read_text_with_fallback(zid: str, split: str) -> tuple[str, str]:
    """Loads one paper's text with the repo-standard directory fallback chain.

    Returns (text, source_name). Train uses full GROBID text where available and falls
    back to the cached first two pages; dev mirrors the habitat-detector route order.
    """
    if split == "train":
        candidates = [
            (f"data/parsed_text/grobid_train/{zid}.tei.xml", "grobid"),
            (f"data/parsed_text/marker_train/{zid}.md", "marker"),
            (f"data/parsed_text/train/{zid}_p2.txt", "firstpages"),
        ]
    else:
        candidates = [
            (f"data/parsed_text/grobid_dev/{zid}.tei.xml", "grobid"),
            (f"data/parsed_text/marker_dev/{zid}.md", "marker"),
            (f"data/parsed_text/dev_full/{zid}_full.txt", "dev_full"),
            (f"data/parsed_text/dev/{zid}_p2.txt", "firstpages"),
        ]
    for rel, name in candidates:
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        text = tei_to_text(path) if path.suffix == ".xml" else path.read_text(encoding="utf-8", errors="ignore")
        if text and text.strip():
            return text, name
    return "", "missing"


def pdf_bytes(zid: str, split: str) -> int:
    """Returns the PDF file size in bytes (0 when the PDF is not cached locally)."""
    path = REPO_ROOT / f"data/raw_pdfs/{split}/{zid}.pdf"
    return path.stat().st_size if path.exists() else 0


# -------------------------------------------------------------------------- feature build
def mentioned_labels(text: str, patterns: dict[str, re.Pattern[str]]) -> list[str]:
    """Returns the enum labels whose bilingual lexicon fires anywhere in the text."""
    return [label for label, pat in patterns.items() if pat.search(text)]


def numeric_features(record: dict[str, Any], text: str, split: str, n_pdf_bytes: int) -> tuple[list[float], list[str]]:
    """Builds the human-readable numeric feature vector for one paper.

    Returns (vector, names). The features are intentionally shallow: length, how many
    enum values the text mentions, title/document-type cues and the bibtex metadata.
    """
    zid = record["zotitem_ptr_id"]
    title = str(record.get("bibtex_title") or "")
    hab_hits = mentioned_labels(text, HABITAT_PATTERNS)
    lvl_hits = mentioned_labels(text, LEVEL_PATTERNS)
    cue_count = len(TITLE_CUE_RE.findall(title))
    body_cue_count = len(TITLE_CUE_RE.findall(text[:TFIDF_HEAD_CHARS]))
    btype = str(record.get("bibtex_type") or "")
    try:
        year = int(str(record.get("bibtex_year") or "0")[:4])
    except ValueError:
        year = 0

    values: list[float] = [
        math.log1p(n_pdf_bytes),
        math.log1p(len(text)),
        math.log1p(len(text.split())),
        float(len(hab_hits)),
        float(len(lvl_hits)),
        float(len(title)),
        float(cue_count),
        float(body_cue_count),
        float(year or 0),
    ]
    names = [
        "log_pdf_bytes",
        "log_text_chars",
        "log_words",
        "n_habitat_enums_mentioned",
        "n_level_enums_mentioned",
        "title_len",
        "title_cue_count",
        "head_cue_count",
        "year",
    ]
    for bt in BIBTEX_TYPES:
        values.append(1.0 if btype == bt else 0.0)
        names.append(f"is_{bt}")
    return values, names


def build_feature_text(record: dict[str, Any], text: str) -> str:
    """Title + species-group-free head of the text: the document-regime signal."""
    title = str(record.get("bibtex_title") or "")
    return f"{title}\n{title}\n{text[:TFIDF_HEAD_CHARS]}"


# ----------------------------------------------------------------------------- classifier
def breadth_label(record: dict[str, Any], min_labels: int = 3) -> int:
    """Train-gold breadth definition: >=min_labels habitats OR >=min_labels levels."""
    return int(
        len(record.get("habitat") or []) >= min_labels
        or len(record.get("biodiversity_level") or []) >= min_labels
    )


def fit_predict_logreg(
    x_train_text: list[str],
    x_train_num: np.ndarray,
    y_train: np.ndarray,
    x_dev_text: list[str],
    x_dev_num: np.ndarray,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Fits the TF-IDF + LogReg gate and returns (OOF train probs, dev probs).

    The vectoriser is fitted once on train text only (no dev text, no fold leakage in the
    representation; folds differ only in the classifier weights, which is the standard
    cheap OOF protocol used elsewhere in this repo, e.g. phase9's service gate).
    """
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    word_vec = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=80000, sublinear_tf=True
    )
    xw_tr = word_vec.fit_transform(x_train_text)
    xc_tr = char_vec.fit_transform(x_train_text)
    xw_dv = word_vec.transform(x_dev_text)
    xc_dv = char_vec.transform(x_dev_text)

    scaler = StandardScaler()
    xn_tr = scaler.fit_transform(x_train_num)
    xn_dv = scaler.transform(x_dev_num)

    def assemble(xw, xc, xn) -> csr_matrix:
        return hstack([xw, xc, csr_matrix(xn)]).tocsr()

    x_tr = assemble(xw_tr, xc_tr, xn_tr)
    x_dv = assemble(xw_dv, xc_dv, xn_dv)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_train), dtype=np.float32)
    dev_folds: list[np.ndarray] = []
    for tr_idx, va_idx in skf.split(np.zeros(len(y_train)), y_train):
        clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=2000, random_state=seed)
        clf.fit(x_tr[tr_idx], y_train[tr_idx])
        oof[va_idx] = clf.predict_proba(x_tr[va_idx])[:, 1]
        dev_folds.append(clf.predict_proba(x_dv)[:, 1])
    # Final full-train model for the dev score (fold-averaged dev probs are used for
    # stability; both agree on all Dev papers in practice).
    clf_full = LogisticRegression(C=2.0, class_weight="balanced", max_iter=2000, random_state=seed)
    clf_full.fit(x_tr, y_train)
    dev_probs = np.mean(dev_folds + [clf_full.predict_proba(x_dv)[:, 1]], axis=0)
    return oof, dev_probs


def precision_recall(y_true: np.ndarray, probs: np.ndarray, thr: float) -> tuple[float, float, float]:
    """Gate precision / recall / F1 at one threshold."""
    pred = probs >= thr
    tp = int(((pred) & (y_true == 1)).sum())
    fp = int(((pred) & (y_true == 0)).sum())
    fn = int((~pred & (y_true == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def choose_threshold(
    y_true: np.ndarray, oof: np.ndarray, min_precision: float = GATE_MIN_PRECISION
) -> dict[str, Any]:
    """Picks the max-recall threshold whose OOF precision is >= min_precision.

    This is the only place where the operating point is decided: OOF train predictions
    only. Dev sees the frozen threshold exactly once.
    """
    grid = [round(t, 2) for t in np.arange(0.05, 0.96, 0.01)]
    candidates = []
    for thr in grid:
        prec, rec, f1 = precision_recall(y_true, oof, thr)
        if prec >= min_precision:
            candidates.append({"threshold": thr, "precision": prec, "recall": rec, "f1": f1})
    if not candidates:
        # Fall back to the highest-precision operating point (still documented).
        best = max(
            ({"threshold": t, **dict(zip(("precision", "recall", "f1"), precision_recall(y_true, oof, t)))}
             for t in grid),
            key=lambda d: (d["precision"], d["f1"]),
        )
        best["fallback"] = "no threshold reached the precision constraint"
        return best
    # Max recall first, then F1, then the stricter (higher) threshold for stability.
    best = max(candidates, key=lambda d: (d["recall"], d["f1"], d["threshold"]))
    best["n_candidates_meeting_precision"] = len(candidates)
    return best


# ----------------------------------------------------------------------------- postprocess
def apply_recall_mode(
    record: dict[str, Any], text: str, gate_fired: bool, min_before: int = 3, cap: int = MAX_EMIT
) -> tuple[dict[str, Any], dict[str, int]]:
    """Recall-mode post-process for one paper (pure addition, never deletion).

    Fires only when the gate fired AND the baseline emitted fewer than `min_before`
    labels for a field. Then every enum whose lexicon hits the text is added (cap).
    """
    new = json.loads(json.dumps(record))  # cheap deep copy
    added = {"habitat": 0, "biodiversity_level": 0}
    if not gate_fired:
        return new, added

    cur_hab = list(new.get("habitat") or [])
    if len(cur_hab) < min_before:
        for label in mentioned_labels(text, HABITAT_PATTERNS):
            if label not in cur_hab and len(cur_hab) < cap:
                cur_hab.append(label)
                added["habitat"] += 1
        new["habitat"] = sorted(cur_hab)

    cur_lvl = list(new.get("biodiversity_level") or [])
    if len(cur_lvl) < min_before:
        for label in mentioned_labels(text, LEVEL_PATTERNS):
            if label not in cur_lvl and len(cur_lvl) < cap:
                cur_lvl.append(label)
                added["biodiversity_level"] += 1
        new["biodiversity_level"] = sorted(cur_lvl)
    return new, added


# ------------------------------------------------------------------------------ reporting
def summarize(preds: dict[str, dict[str, Any]], gold: dict[str, dict[str, Any]], dev_ids: set[str]) -> dict[str, Any]:
    """Condenses the official evaluator output to the headline + per-field metrics."""
    full = evaluate_predictions(gold, preds, filter_ids=dev_ids)
    fields = full["fields"]
    return {
        "c1_macro_f1": full["c1_macro_f1"],
        "c2b_macro_f1": full["c2b_macro_f1"],
        "micro_f1": full["micro_f1"],
        "num_papers": full["num_papers"],
        "fields": {f: fields[f] for f in C1_FIELDS + C2B_EXTRA_FIELDS},
    }


def per_paper_record(
    preds: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, Any]],
    dev_ids: list[str],
    gate_probs: dict[str, float],
    gate_thr: float,
    extra: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-paper, per-field exact-match correctness (AGENTS.md section 3.5)."""
    free_text = {"taxa.scientific_name", "taxa.german_name"}
    rows = []
    for zid in dev_ids:
        row: dict[str, Any] = {
            "zotitem_ptr_id": zid,
            "gate_prob": round(gate_probs[zid], 4),
            "gate_fired": bool(gate_probs[zid] >= gate_thr),
            **extra,
        }
        for f in C1_FIELDS + C2B_EXTRA_FIELDS:
            g = extract_field_set(gold.get(zid, {}), f)
            p = extract_field_set(preds.get(zid, {}), f)
            row[f] = {
                "correct": g == p,
                "free_text": f in free_text,
                "gold_n": len(g),
                "pred_n": len(p),
                "tp": len(g & p),
                "fp": len(p - g),
                "fn": len(g - p),
            }
        rows.append(row)
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Breadth gate + recall-mode post-process (0 calls).")
    parser.add_argument(
        "--flagship-predictions",
        default="outputs/architectures/ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm/"
        "ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm_predictions.jsonl",
    )
    parser.add_argument(
        "--fusion-jsonl",
        default="outputs/codabench_submissions/g10_7_fusion_dash.jsonl",
        help="Optional fusion predictions to post-process as well (empty string to skip).",
    )
    parser.add_argument("--output-dir", default="outputs/breadth_gate")
    parser.add_argument("--min-labels", type=int, default=3, help="Breadth definition threshold.")
    parser.add_argument("--min-precision", type=float, default=GATE_MIN_PRECISION)
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    dev_set = set(dev_ids)

    # ------------------------------------------------------------------ train features
    train_ids = sorted(train)
    print(f"[1/6] Loading train text for {len(train_ids)} papers ...", flush=True)
    x_text, x_num, y = [], [], []
    feat_names: list[str] = []
    text_sources: dict[str, str] = {}
    for zid in train_ids:
        text, src = read_text_with_fallback(zid, "train")
        text_sources[zid] = src
        nbytes = pdf_bytes(zid, "train")
        vals, feat_names = numeric_features(train[zid], text, "train", nbytes)
        x_text.append(build_feature_text(train[zid], text))
        x_num.append(vals)
        y.append(breadth_label(train[zid], args.min_labels))
    y_arr = np.array(y, dtype=np.int32)
    print(f"    breadth positives (train): {int(y_arr.sum())}/{len(y_arr)}", flush=True)

    print("[2/6] Loading dev text ...", flush=True)
    dev_text, dev_num = [], []
    dev_texts: dict[str, str] = {}
    for zid in dev_ids:
        text, _src = read_text_with_fallback(zid, "dev")
        dev_texts[zid] = text
        vals, _ = numeric_features(dev[zid], text, "dev", pdf_bytes(zid, "dev"))
        dev_text.append(build_feature_text(dev[zid], text))
        dev_num.append(vals)

    print("[3/6] Fitting TF-IDF + LogReg gate (5-fold OOF) ...", flush=True)
    oof, dev_probs = fit_predict_logreg(x_text, np.array(x_num), y_arr, dev_text, np.array(dev_num))
    thr_info = choose_threshold(y_arr, oof, args.min_precision)
    thr = float(thr_info["threshold"])
    print(f"    OOF threshold={thr} | P={thr_info['precision']:.3f} R={thr_info['recall']:.3f} F1={thr_info['f1']:.3f}")

    # ------------------------------------------------------------------- dev gate scores
    y_dev = np.array([breadth_label(dev[zid], args.min_labels) for zid in dev_ids], dtype=np.int32)
    dev_gate_p = {zid: float(dev_probs[i]) for i, zid in enumerate(dev_ids)}
    gp, gr, gf1 = precision_recall(y_dev, dev_probs, thr)
    fired = [zid for zid in dev_ids if dev_gate_p[zid] >= thr]
    breadth_dev = [zid for zid in dev_ids if y_dev[dev_ids.index(zid)] == 1]
    print(f"[4/6] Dev gate @thr={thr}: P={gp:.3f} R={gr:.3f} F1={gf1:.3f} | fired={len(fired)} breadth={len(breadth_dev)}")

    # ------------------------------------------------------------- baselines + post-process
    baselines: dict[str, dict[str, dict[str, Any]]] = {}
    flagship_path = REPO_ROOT / args.flagship_predictions
    if flagship_path.exists():
        baselines["flagship"] = load_jsonl_by_id(flagship_path)
    fusion_path = REPO_ROOT / args.fusion_jsonl if args.fusion_jsonl else None
    if fusion_path is not None and fusion_path.exists():
        baselines["fusion"] = load_jsonl_by_id(fusion_path)
    if "flagship" not in baselines:
        raise SystemExit(f"Flagship predictions not found: {flagship_path}")

    print("[5/6] Evaluating baselines and recall-mode variants ...", flush=True)
    variant_metrics: dict[str, dict[str, Any]] = {}
    variant_preds: dict[str, dict[str, dict[str, Any]]] = {}
    added_stats: dict[str, dict[str, int]] = {}
    for name, preds in baselines.items():
        variant_metrics[f"{name} (baseline)"] = summarize(preds, dev, dev_set)
        fixed: dict[str, dict[str, Any]] = {}
        stats = {"habitat": 0, "biodiversity_level": 0, "papers_changed": 0}
        for zid in dev_ids:
            new, added = apply_recall_mode(
                preds[zid], dev_texts[zid], gate_fired=dev_gate_p[zid] >= thr
            )
            fixed[zid] = new
            changed = added["habitat"] + added["biodiversity_level"] > 0
            stats["papers_changed"] += int(changed)
            stats["habitat"] += added["habitat"]
            stats["biodiversity_level"] += added["biodiversity_level"]
        variant_metrics[f"{name} + breadth recall"] = summarize(fixed, dev, dev_set)
        variant_preds[name] = fixed
        added_stats[name] = stats

    # Append-only diagnostics: what a dev-tuned threshold would do (NOT adopted), a
    # threshold-sensitivity table, and the per-paper label delta of the adopted variant.
    dev_tuned = choose_threshold(y_dev, dev_probs, 0.0)
    sensitivity = {}
    for t in (0.50, 0.60, 0.70, round(thr, 2), 0.80, 0.90):
        fixed_t: dict[str, dict[str, Any]] = {}
        for zid in dev_ids:
            new_t, _ = apply_recall_mode(baselines["flagship"][zid], dev_texts[zid], gate_fired=dev_gate_p[zid] >= t)
            fixed_t[zid] = new_t
        m_t = summarize(fixed_t, dev, dev_set)
        sensitivity[f"thr={t}"] = {
            "c1_macro_f1": m_t["c1_macro_f1"],
            "c2b_macro_f1": m_t["c2b_macro_f1"],
            "habitat_f1": m_t["fields"]["habitat"]["f1"],
            "habitat_precision": m_t["fields"]["habitat"]["precision"],
            "level_f1": m_t["fields"]["biodiversity_level"]["f1"],
            "n_fired": sum(1 for z in dev_ids if dev_gate_p[z] >= t),
        }
    changed_rows = []
    for zid in dev_ids:
        before = set(baselines["flagship"][zid].get("habitat") or [])
        after = set(variant_preds["flagship"][zid].get("habitat") or [])
        if before != after:
            g = set(dev[zid].get("habitat") or [])
            added = after - before
            changed_rows.append({
                "zotitem_ptr_id": zid,
                "gate_prob": round(dev_gate_p[zid], 3),
                "gold_breadth": int(y_dev[dev_ids.index(zid)]),
                "habitat_added": sorted(added),
                "habitat_added_tp": len(added & g),
                "habitat_added_fp": len(added - g),
            })
    diagnostics = {
        "dev_tuned_gate_threshold_reference_only": dev_tuned,
        "threshold_sensitivity_flagship": sensitivity,
        "changed_papers_flagship": changed_rows,
    }

    # --------------------------------------------------------------------------- artifacts
    print("[6/6] Writing artifacts ...", flush=True)
    score_rows = [
        {
            "zotitem_ptr_id": zid,
            "gate_prob": round(dev_gate_p[zid], 4),
            "gate_fired": bool(dev_gate_p[zid] >= thr),
            "gold_breadth": int(y_dev[i]),
            "gold_n_habitat": len(dev[zid].get("habitat") or []),
            "gold_n_level": len(dev[zid].get("biodiversity_level") or []),
        }
        for i, zid in enumerate(dev_ids)
    ]
    write_jsonl(score_rows, out_dir / "breadth_gate_dev_scores.jsonl")

    for name, preds in variant_preds.items():
        write_jsonl(list(preds.values()), out_dir / f"breadth_gate_{name}_predictions.jsonl")
    write_jsonl(
        per_paper_record(
            variant_preds["flagship"], dev, dev_ids, dev_gate_p, thr, {"pipeline_phase": "flagship+breadth_gate"}
        ),
        out_dir / "breadth_gate_flagship_per_paper.jsonl",
    )

    metrics = {
        "experiment": "breadth_gate_recall_mode",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "breadth_definition": f">= {args.min_labels} gold habitat labels OR >= {args.min_labels} gold level labels",
        "train_positives": int(y_arr.sum()),
        "train_papers": len(y_arr),
        "train_text_sources": {k: sum(1 for v in text_sources.values() if v == k) for k in set(text_sources.values())},
        "numeric_features": feat_names,
        "oof_threshold_selection": thr_info,
        "dev_gate": {
            "threshold": thr,
            "precision": round(gp, 4),
            "recall": round(gr, 4),
            "f1": round(gf1, 4),
            "n_fired": len(fired),
            "n_breadth_gold": len(breadth_dev),
            "fired_true_breadth": sorted(set(fired) & set(breadth_dev)),
            "fired_false": sorted(set(fired) - set(breadth_dev)),
            "breadth_missed": sorted(set(breadth_dev) - set(fired)),
        },
        "added_labels": added_stats,
        "variants": variant_metrics,
        "diagnostics": diagnostics,
    }
    (out_dir / "breadth_gate_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), "utf-8")

    # ASCII report (single source of the numbers; docs link here).
    def line_for(name: str, m: dict[str, Any]) -> str:
        hab = m["fields"]["habitat"]
        lvl = m["fields"]["biodiversity_level"]
        return (
            f" {name:<34} | {m['c1_macro_f1']:.4f} | {m['c2b_macro_f1']:.4f} | {m['micro_f1']:.4f} | "
            f"{hab['precision']:.3f} | {hab['recall']:.3f} | {hab['f1']:.4f} | {lvl['f1']:.4f}"
        )

    lines = [
        "=" * 118,
        " BREADTH GATE + RECALL MODE (0 API calls) — Dev-100",
        "=" * 118,
        f" breadth   : {metrics['breadth_definition']} (train positives {int(y_arr.sum())}/{len(y_arr)})",
        f" threshold : OOF-selected, gate OOF P/R/F1 = {thr_info['precision']:.3f}/{thr_info['recall']:.3f}/{thr_info['f1']:.3f} @ {thr}",
        f" dev gate  : P={gp:.3f} R={gr:.3f} F1={gf1:.3f} | fired {len(fired)} papers "
        f"(true breadth {len(set(fired) & set(breadth_dev))}/{len(breadth_dev)}, false {len(set(fired) - set(breadth_dev))})",
        f" recall mode: only when gate fired AND field had < {3} labels; additions capped at {MAX_EMIT}",
        "=" * 118,
        f" {'variant':<34} | {'C1':>6} | {'C1+C2b':>7} | {'Micro':>5} | {'habP':>5} | {'habR':>5} | {'habF1':>6} | {'lvlF1':>6}",
        "-" * 118,
    ]
    for name in variant_metrics:
        lines.append(line_for(name, variant_metrics[name]))
    lines += [
        "-" * 118,
        f" added labels: " + " | ".join(
            f"{k}: hab +{v['habitat']} lvl +{v['biodiversity_level']} on {v['papers_changed']} papers"
            for k, v in added_stats.items()
        ),
        "",
        " fired papers (dev): " + ", ".join(f"{z}({dev_gate_p[z]:.2f}{',breadth' if z in breadth_dev else ''})" for z in fired),
        " breadth missed    : " + ", ".join(f"{z}({dev_gate_p[z]:.2f})" for z in metrics["dev_gate"]["breadth_missed"]),
        "",
        " threshold sensitivity (flagship variant; adopted threshold marked *):",
    ]
    for key, s in sensitivity.items():
        marker = "*" if key == f"thr={round(thr, 2)}" else " "
        lines.append(
            f"   {marker}{key:<8} fired={s['n_fired']:>2} | C1={s['c1_macro_f1']:.4f} C2b={s['c2b_macro_f1']:.4f} "
            f"habP={s['habitat_precision']:.3f} habF1={s['habitat_f1']:.4f} lvlF1={s['level_f1']:.4f}"
        )
    lines += ["", " habitat labels added by the adopted variant (flagship):"]
    for row in changed_rows:
        lines.append(
            f"   {row['zotitem_ptr_id']} gate={row['gate_prob']:.2f} breadth={row['gold_breadth']} "
            f"added={row['habitat_added']} (tp {row['habitat_added_tp']} / fp {row['habitat_added_fp']})"
        )
    lines += [
        "",
        f" reference only (NOT adopted): dev-tuned gate threshold {dev_tuned['threshold']} "
        f"P={dev_tuned['precision']:.3f} R={dev_tuned['recall']:.3f}",
    ]
    (out_dir / "breadth_gate_report.txt").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))
    print(f"\nArtifacts -> {out_dir}")


if __name__ == "__main__":
    main()
