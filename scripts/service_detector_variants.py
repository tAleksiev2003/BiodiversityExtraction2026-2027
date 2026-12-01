#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Trained ecosystem_service detectors S1/S2/S3/S4 (zero API calls)
========================================================================================
- Concept & Goal:
    Improve the ecosystem_service field (subtask C2b) with cheap locally TRAINED
    detectors, no LLM/API calls. Reference points on Dev-100: our stack1 LLM recipe
    reaches category F1 0.533 / term F1 0.400, Minh's DeepSeek 0.522 / 0.400, while
    our own DeepSeek service recipe collapsed to 0.316 / 0.186 through mass
    over-emission (services on 29 papers vs 8 gold). The core hypothesis: the field
    is dominated by an EMISSION-POLICY problem (only 199/908 train papers and only
    8/100 dev papers have any service entry), so paper-level emission must be
    threshold-gated on calibrated probabilities instead of argmax-per-paper.
    Data reality that shapes everything: service.category has exactly 3 values
    (Kulturelle Leistungen, Regulierungs- und Erhaltungsleistungen,
    Versorgungsleistungen); service.term has 59 CICES term strings observed in train
    but almost no term reaches >=5-paper support, so full term classification is
    impossible and we evaluate only frequent terms (>=10 train papers primary,
    >=5 secondary). Because 1 dev paper = +/-0.125 F1, the PRIMARY honest signal
    channel is 5-fold OUT-OF-FOLD evaluation on the 908 train papers; Dev-100 is
    reported only as a secondary, noise-dominated check.
- How It Works:
    * Texts: route "grobid" (default) = GROBID route texts the LLM pipeline sees
      (data/parsed_text/grobid_train -> marker_train -> first-pages per-paper
      fallback; dev: grobid_dev -> marker_dev -> dev_full -> dev). Route
      "firstpages" trains on cached first-pages only. Loading mirrors
      scripts/supervised_baseline.py so route deltas stay one-factor.
    * S1 (paper-level Category-OvR): char_wb 3-5 TF-IDF (50k features, sublinear)
      over the whole paper text (16k char cap); one balanced logistic regression
      per category value. Fixes over-emission by emitting a category ONLY when its
      OOF-tuned probability threshold fires (grid 0.05..0.95, per category, chosen
      on out-of-fold predictions). A second bank of OvR heads detects the frequent
      terms (support >= --term-min-support) with per-term OOF thresholds.
    * S2 (window-level Category + union): the same texts are cut into 400-char
      windows (stride 200, within an 8k char cap). A window-level balanced logistic
      regression per category (distant supervision: window inherits its paper's
      labels) scores every window; the paper score is the MAX window probability
      (union semantics, the recall machine for single-mention papers). Paper-level
      OOF thresholds per category, same protocol as S1.
    * S3 (CICES gazetteer matcher, no ML): a hand-curated lexicon maps each observed
      CICES term code to its distinguishing German word stems ("bestäub", "erosion",
      "biosanier", "saatgut", ...) plus a few English equivalents (the corpus is
      bilingual). Case-insensitive substring counting over the uncapped paper text
      gives a hit count per term; a term fires when hits >= a global minimum h*,
      selected as the candidate with the best MEAN held-out macro-F1 across the 5
      folds (same OOF discipline as S1/S2). Categories are derived from the emitted
      terms via the train term->category vocabulary.
    * S4 (e5 embedding variant, optional): multilingual-e5-small paper embeddings
      (8k char cap, "passage: " prefix) + balanced logistic regression per category.
      Split execution: --s4-embed runs on the gruenau GPU (saves a .npz), training
      and OOF evaluation then run anywhere via --s4 --s4-embeddings <npz>.
    * Evaluation discipline: folds are STRATIFIED 5-fold (seed 42) on the
      has-any-service indicator, paper-level (S2 windows never leak across folds).
      Thresholds are chosen ONLY on out-of-fold train predictions; Dev-100 is
      touched exactly once per variant for the reported score. Terms below the
      support cutoff are never emitted (honest restriction to the evaluable set).
    * Dev artifact: every variant writes a full 9-field predictions.jsonl for the
      100 valid dev papers (habitat/level/eco/taxa left empty by construction;
      service entries carry category + term + empty details). --export-best
      copies a chosen variant's predictions to outputs/service_detectors/.
- Results on Dev Set:
    Primary channel = 5-fold OOF on the 908 train papers (frequent terms = >=10
    train-paper support, 17 terms); Dev-100 only secondary (8 service papers =>
    1 paper = +/-0.125 F1). Final table (route: grobid, restored after the
    grobid_fill job extended coverage 711 -> 862 route texts):
        S1 paper-level:  OOF category macro-F1 0.5168 (micro 0.5281; 206 pred vs
            199 gold papers) — OOF term macro-F1 0.3784 (micro 0.3776).
            Dev: category 0.2353 / term 0.1951, 19 papers with services.
        S2 windows:      OOF category 0.5168 (250 pred papers), no term heads.
            Dev: category 0.2353, 19 papers.
        S3 gazetteer:    OOF category 0.3035 / term 0.1864 at h*=6 (566 pred
            papers — word-presence is not service-of-study). Dev: 0.0714 / 0.0312.
        S4 e5 LogReg:    OOF category 0.4918 (255 pred papers). Dev: 0.1875.
    Firstpages route S1 reproduces the level (OOF 0.5165 / 0.3725); S2 windows
    peaks at 0.5228 category but has no terms and over-emits (309 papers).
    Verdict: S1 (grobid) is the best COMPLETE service detector — category OOF at
    stack1's Dev level (0.5168 vs 0.533, different channels, stack1 has no OOF),
    term OOF 0.378 vs stack1 Dev 0.400 on a much harder restricted term set, and
    paper emission essentially calibrated (206 vs 199 OOF; the old DS recipe
    emitted 29 dev papers vs 8 gold). Keep S1 as the milestone-2 fusion candidate
    generator; discard S2/S4 as standalone (no terms, below S1) and keep S3 only
    as an explainable candidate source (Regulierungs recall 0.79 at h*=6).
    Caveats: single-seed deterministic runs (liblinear + fixed folds); dev numbers
    are noise-dominated; term heads are restricted to the >=10-support set, so
    dev/gold terms outside it can never be emitted (all 6 distinct dev terms are
    inside it). Authoritative numbers: outputs/service_detectors/COMPARISON.md.
- Usage (on lenlenovo, from repo root):
    .venv/bin/python scripts/service_detector_variants.py                    # S1-S3, grobid route
    .venv/bin/python scripts/service_detector_variants.py --route firstpages # route ablation
    .venv/bin/python scripts/service_detector_variants.py --variants s3 --term-min-support 5
    (gruenau GPU, embeddings only):  ... --variants s4 --s4-embed
    (lenlenovo, train from embeddings): ... --variants s4 --s4-embeddings <path.npz>
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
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
N_FOLDS = 5
SERVICE_CATEGORIES = [
    "Kulturelle Leistungen",
    "Regulierungs- und Erhaltungsleistungen",
    "Versorgungsleistungen",
]
# Paper-level text cap for S1 (mirrors scripts/supervised_baseline.py); windows (S2)
# and e5 embeddings (S4) use the shorter 8k cap; S3 gazetteer matches on the full text.
MAX_CHARS_PAPER = 16000
MAX_CHARS_WINDOWS = 8000
MAX_CHARS_EMBED = 8000
WINDOW_SIZE = 400
WINDOW_STRIDE = 200
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
# Candidate min-hit counts for the S3 gazetteer (OOF selection).
HITS_GRID = [1, 2, 3, 4, 5, 6, 8]
TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}

# Text sources per route; per paper the first directory that has the paper wins
# (identical fallback semantics as supervised_baseline.py / habitat_detector_variants.py).
ROUTE_DIRS = {
    "grobid": {
        "train": [
            ("data/parsed_text/grobid_train", (".txt", ".tei.xml")),
            ("data/parsed_text/marker_train", (".md",)),
            ("data/parsed_text/train", ("_p2.txt", ".txt")),
        ],
        "dev": [
            ("data/parsed_text/grobid_dev", (".tei.xml",)),
            ("data/parsed_text/marker_dev", (".md",)),
            ("data/parsed_text/dev_full", ("_full.txt", ".txt")),
            ("data/parsed_text/dev", ("_p2.txt",)),
        ],
    },
    "firstpages": {
        "train": [
            ("data/parsed_text/train", ("_p2.txt", ".txt")),
            ("data/parsed_text/marker_train", (".md",)),
        ],
        "dev": [
            ("data/parsed_text/marker_dev", (".md",)),
            ("data/parsed_text/dev_full", ("_full.txt", ".txt")),
            ("data/parsed_text/dev", ("_p2.txt",)),
        ],
    },
}

# ---------------------------------------------------------------------------
# S3 CICES gazetteer: distinguishing German word stems per term code (lowercase,
# substring-matched, so inflections like Bestaeubung/bestaubt/bestauben all match
# "bestäub"). A few high-value English equivalents are included because the corpus
# mixes German and English papers. Codes are the leading numeric part of the schema
# term strings (e.g. "2.2.2.1 Bestäubung ..." -> "2.2.2.1"). Stems are chosen to be
# as term-specific as possible; where a whole CICES family shares one anchor word
# (e.g. "aquakultur", "wildtier") the family members share the stem — a known,
# documented ambiguity that the min-hit threshold only partially resolves.
# "X.X.X.X Andere" terms have no lexical anchor and can never fire (noted in output).
TERM_STEMS: dict[str, list[str]] = {
    # --- provisioning from cultivated terrestrial plants (1.1.1.x) ---
    "1.1.1.1": ["landpflanzen", "acker", "getreide", "feldfrücht", "crop"],
    "1.1.1.2": ["faser", "holz", "baumwolle", "textil", "timber", "fibre", "fiber"],
    "1.1.1.3": ["energiepflanz", "biogas", "biomasse", "biodiesel", "biokraftstoff", "energieholz", "energiegewinnung"],
    # --- provisioning from aquaculture (1.1.2.x / 1.1.4.x share the anchor) ---
    "1.1.2.1": ["aquakultur"],
    "1.1.2.2": ["aquakultur"],
    "1.1.2.3": ["aquakultur", "algenenergie"],
    "1.1.4.1": ["aquakultur"],
    "1.1.4.2": ["aquakultur"],
    "1.1.4.3": ["aquakultur"],
    # --- provisioning from kept animals ---
    "1.1.3.1": ["nutztier", "vieh", "livestock", "weide", "tierhaltung"],
    "1.1.3.2": ["wolle", "leder", "häut"],
    "1.1.3.3": ["biogas", "nutztier"],
    # --- provisioning from wild plants / animals ---
    "1.1.5.1": ["wildpflanz", "wildsamml", "wildfrücht", "pilzesammel", "wild plant"],
    "1.1.5.2": ["wildpflanz", "bambus", "kork", "rattan"],
    "1.1.5.3": ["wildpflanz", "biomasse"],
    "1.1.6.1": ["wildtier", "wildfleisch", "bushmeat", "jagd", "fischerei", "fischfang", "wildbestand", "beutetier"],
    "1.1.6.2": ["wildtier"],
    "1.1.6.3": ["wildtier"],
    # --- genetic material / breeding ---
    "1.2.1.1": ["saatgut", "samen", "sporen", "pflanzgut", "seed collection"],
    "1.2.1.2": ["zücht", "zuchtstamm", "sortenzücht", "breeding"],
    # --- "Andere" buckets: no lexical anchor by construction ---
    "1.3.X.X": [],
    "2.1.X.X": [],
    "2.3.X.X": [],
    "3.3.X.X": [],
    "4.2.X.X": [],
    # --- regulation & maintenance: biophysical processes (2.1.x) ---
    "2.1.1.1": ["biosanier", "bioremediat", "phytoremediat", "mykoremediat", "schadstoffabbau", "bodenreinig"],
    "2.1.1.2": ["sequestrier", "sequestr", "biofiltr", "filtration", "akkumul", "schadstoffaufnahme", "wasserfilter", "filter"],
    "2.1.2.1": ["geruch", "geruchsbelästig", "odour", "odor"],
    "2.1.2.2": ["lärm", "lärmminde", "läirmschutz", "noise"],
    "2.1.2.3": ["sichtschutz", "sichtbarkei", "visual screening"],
    # --- regulation: flows (2.2.1.x) ---
    "2.2.1.1": ["erosion"],
    "2.2.1.2": ["lawine", "avalanche", "rutsch", "massenbeweg", "murgang", "steinschlag", "landslide", "hangsicher"],
    "2.2.1.3": ["hochwasser", "flood", "wasserrückhalt", "wasserkreislauf", "wasserdurchläss", "regenwasser", "niederschlagswasser", "abfluss", "küstenschutz", "stormwater"],
    "2.2.1.4": ["windschutz", "windbreak", "windbrems", "windredukt"],
    # --- regulation: biological processes (2.2.2.x - 2.2.3.x) ---
    "2.2.2.1": ["bestäub", "bestaeub", "pollinat", "pollen"],
    "2.2.2.2": ["saatgutausbreit", "samenausbreit", "seed dispersal", "diaspor"],
    "2.2.2.3": ["genpool", "aufwuchspopulation", "populationserhalt", "lebensraumverbund", "biotopverbund", "habitat connectivity"],
    "2.2.3.1": ["schädlingsbekämpf", "schädlingsregul", "pestizid", "pest control", "biological control", "biologische bekämpf", "invasiven"],
    "2.2.3.2": ["krankheitsbekämpf", "krankheitsregul", "krankheitserreger", "vektor", "disease"],
    # --- regulation: soil and water quality (2.2.4.x - 2.2.5.x) ---
    "2.2.4.1": ["verwitter", "weathering"],
    "2.2.4.2": ["zersetz", "decompos", "detritus", "detritiv", "kompost", "humus", "mineralisierung", "bodenbildung", "nährstoffkreislau"],
    "2.2.5.1": ["wasserqualität", "gewässerqualität", "eutrophier", "wasserreinig", "wasserklär", "water quality"],
    "2.2.5.2": ["meerwasserqualität", "salzwasserqualität", "seawater quality"],
    # --- regulation: atmosphere / climate (2.2.6.x) ---
    "2.2.6.1": ["kohlenstoffdioxid", "co2", "kohlenstoffsenke", "kohlenstoffspeicher", "treibhausgas", "carbon sequestr", "kohlenstoffsequester", "greenhouse gas", "klimaregulier", "klimaregulation"],
    "2.2.6.2": ["temperatur", "feucht", "kühl", "transpiration", "evapotranspir", "abkühl", "schatten", "urban heat", "mikroklima", "microclimat", "ventilation"],
    # --- cultural: interaction (3.1.x) ---
    "3.1.1.1": ["erholung", "tourismus", "recreation", "freizeit", "besucher", "naturerlebnis", "tourist"],
    "3.1.1.2": ["beobacht", "vogelbeobachtung", "watching", "spaziergang", "wandern", "hiking", "ausflug", "contemplat", "entspann"],
    "3.1.2.1": ["wissenschaftliche untersuchung", "forschungsobjekt", "ökologischem wissen", "traditional ecological knowledge", "studienobjekt"],
    "3.1.2.2": ["bildung", "ausbildung", "educat", "umweltbildung", "unterricht", "schulgarten", "lehrpfad"],
    "3.1.2.3": ["kulturerbe", "kulturelle bedeut", "traditionelles wissen", "kulturelle identität", "heritage"],
    "3.1.2.4": ["ästhetisch", "aesthetic", "landschaftsbild", "schönheit", "visuelle"],
    # --- cultural: symbolic / existence (3.2.x) ---
    "3.2.1.1": ["symbolische"],
    "3.2.1.2": ["heilig", "religiös", "sacred", "spirituell"],
    "3.2.1.3": ["unterhaltung", "darstellung", "entertainment"],
    "3.2.2.1": ["existenzwert", "existence value"],
    "3.2.2.2": ["optionswert", "vermächtniswert", "bequest", "option value"],
    # --- provisioning: water (4.2.x) ---
    "4.2.1.1": ["trinkwasser", "drinking water", "oberflächenwasser"],
    "4.2.1.2": ["brauchwasser", "nutzwasser", "oberflächenwasser"],
    "4.2.1.3": ["wasserkraft", "hydroelectr", "hydroelec", "wasserkraftwerk"],
    "4.2.1.4": ["wasserkraft", "gezeitenkraft", "tidal"],
    "4.2.2.1": ["grundwasser", "trinkwasser", "drinking water"],
    "4.2.2.2": ["grundwasser"],
    "4.2.2.3": ["grundwasser", "wasserkraft"],
}


# ------------------------------------------------------------------------ text loading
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


def read_paper_text(directory: Path, zid: str, suffixes: tuple[str, ...]) -> str | None:
    """Loads one paper's text from a directory (first matching suffix wins)."""
    for suffix in suffixes:
        path = directory / f"{zid}{suffix}"
        if not path.exists():
            continue
        if suffix == ".tei.xml":
            text = tei_to_text(path)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        if text and text.strip():
            return text
    return None


def load_split_texts(
    dirs_spec: list[tuple[str, tuple[str, ...]]], ids: list[str]
) -> tuple[list[str], dict[str, str]]:
    """
    Loads FULL (uncapped) texts for all ids with per-paper directory fallback.
    Returns (texts in id order, source directory name per id). Callers apply their
    own caps (paper-level / windows / embeddings / gazetteer).
    """
    texts: list[str] = []
    sources: dict[str, str] = {}
    for zid in ids:
        found = None
        for dir_spec, suffixes in dirs_spec:
            hit = read_paper_text(REPO_ROOT / dir_spec, zid, suffixes)
            if hit is not None:
                found = (hit, Path(dir_spec).name)
                break
        if found is None:
            texts.append("")
            sources[zid] = "missing"
        else:
            texts.append(found[0])
            sources[zid] = found[1]
    return texts, sources


def make_windows(text: str, size: int = WINDOW_SIZE, stride: int = WINDOW_STRIDE) -> list[str]:
    """Splits a (pre-capped) text into overlapping character windows."""
    if not text.strip():
        return []
    if len(text) <= size:
        return [text]
    return [text[i: i + size] for i in range(0, len(text) - size + 1, stride)]


# ------------------------------------------------------------------------ gold labels
def term_code(term: str) -> str:
    """'2.2.2.1 Bestäubung (...)' -> '2.2.2.1' (the leading CICES code)."""
    return term.split(" ", 1)[0]


def service_sets(rec: dict) -> tuple[set[str], set[str]]:
    """(categories, terms) present in one gold record's ecosystem_service entries."""
    cats: set[str] = set()
    terms: set[str] = set()
    for entry in rec.get("ecosystem_service") or []:
        if not isinstance(entry, dict):
            continue
        cat = str(entry.get("category") or "").strip()
        term = str(entry.get("term") or "").strip()
        if cat:
            cats.add(cat)
        if term:
            terms.add(term)
    return cats, terms


def build_labels(gold: dict[str, dict], ids: list[str], term_min_support: int):
    """
    Builds the paper x label matrices and vocabularies:
      Y_cat     (n x 3)   binary paper/category membership
      Y_term    (n x T)   binary membership for terms with >= term_min_support papers
      term_vocab list of the frequent term strings (sorted by support, then string)
      term2cat  observed term -> category (each term belongs to exactly one category)
      prefix2cat CICES section digit -> category (train-derived, asserted consistent)
    """
    n = len(ids)
    cat_idx = {c: i for i, c in enumerate(SERVICE_CATEGORIES)}
    support = Counter()
    term_cats: dict[str, Counter] = defaultdict(Counter)
    Y_cat = np.zeros((n, len(SERVICE_CATEGORIES)), dtype=np.float32)
    for row, zid in enumerate(ids):
        cats, terms = service_sets(gold.get(zid, {}))
        for c in cats:
            if c in cat_idx:
                Y_cat[row, cat_idx[c]] = 1.0
        for t in terms:
            support[t] += 1
        for entry in gold.get(zid, {}).get("ecosystem_service") or []:
            if isinstance(entry, dict) and entry.get("term") and entry.get("category"):
                term_cats[str(entry["term"]).strip()][str(entry["category"]).strip()] += 1

    term_vocab = sorted(
        (t for t, c in support.items() if c >= term_min_support),
        key=lambda t: (-support[t], t),
    )
    Y_term = np.zeros((n, len(term_vocab)), dtype=np.float32)
    term_pos = {t: i for i, t in enumerate(term_vocab)}
    for row, zid in enumerate(ids):
        for t in service_sets(gold.get(zid, {}))[1]:
            if t in term_pos:
                Y_term[row, term_pos[t]] = 1.0

    term2cat = {t: c.most_common(1)[0][0] for t, c in term_cats.items()}
    prefix_counter: dict[str, Counter] = defaultdict(Counter)
    for t, c in term_cats.items():
        for cat, cnt in c.items():
            prefix_counter[term_code(t).split(".")[0]][cat] += cnt
    prefix2cat = {p: c.most_common(1)[0][0] for p, c in prefix_counter.items()}
    return Y_cat, Y_term, term_vocab, term2cat, prefix2cat, support


# ------------------------------------------------------------------------- evaluation
def stratified_folds(has_pos: np.ndarray, k: int = N_FOLDS, seed: int = SEED):
    """
    Deterministic paper-level k-fold, stratified on `has_pos` (any-service paper or
    not). Returns [(train_idx, val_idx)] x k. Pure numpy so the identical split can
    be reproduced on any machine without sklearn.
    """
    rng = np.random.RandomState(seed)
    pos = np.where(has_pos)[0]
    neg = np.where(~has_pos)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    pos_folds = np.array_split(pos, k)
    neg_folds = np.array_split(neg, k)
    splits = []
    for i in range(k):
        val = np.sort(np.concatenate([pos_folds[i], neg_folds[i]]))
        mask = np.ones(len(has_pos), dtype=bool)
        mask[val] = False
        splits.append((np.where(mask)[0], val))
    return splits


def binary_prf(pred: np.ndarray, gold: np.ndarray) -> dict:
    """P/R/F1 (+ counts) for one binary label vector pair."""
    pred_b, gold_b = pred > 0, gold > 0
    tp = int(np.sum(pred_b & gold_b))
    fp = int(np.sum(pred_b & ~gold_b))
    fn = int(np.sum(~pred_b & gold_b))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn}


def best_threshold(scores: np.ndarray, gold: np.ndarray, grid=THRESHOLD_GRID) -> float:
    """Threshold maximizing F1 for one label over a score vector (vectorized sweep)."""
    y = gold > 0
    best_f1, best_t = -1.0, 0.5
    for t in grid:
        pred = scores >= t
        tp = float(np.sum(pred & y))
        fp = float(np.sum(pred & ~y))
        fn = float(np.sum(~pred & y))
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def per_label_metrics(scores: np.ndarray, gold: np.ndarray, labels: list[str],
                      thresholds: list[float] | None = None) -> dict:
    """
    Per-label P/R/F1 from a score matrix under per-label thresholds (chosen here on
    OOF scores when thresholds=None). Adds macro-F1 (the leaderboard-style headline)
    and micro P/R/F1 over the pooled label decisions.
    """
    if thresholds is None:
        thresholds = [best_threshold(scores[:, j], gold[:, j]) for j in range(scores.shape[1])]
    out: dict = {}
    tp_all = fp_all = fn_all = 0
    f1s = []
    for j, label in enumerate(labels):
        pred = scores[:, j] >= thresholds[j]
        m = binary_prf(pred, gold[:, j])
        m["threshold"] = round(float(thresholds[j]), 2)
        out[label] = m
        f1s.append(m["f1"])
        tp_all += m["tp"]
        fp_all += m["fp"]
        fn_all += m["fn"]
    micro_p = tp_all / (tp_all + fp_all) if tp_all + fp_all else 0.0
    micro_r = tp_all / (tp_all + fn_all) if tp_all + fn_all else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if micro_p + micro_r else 0.0
    out["macro_f1"] = round(float(np.mean(f1s)), 4) if f1s else 0.0
    out["micro"] = {"precision": round(micro_p, 4), "recall": round(micro_r, 4),
                    "f1": round(micro_f1, 4)}
    return out


def binary_matrix_metrics(pred_mat: np.ndarray, gold_mat: np.ndarray,
                          labels: list[str]) -> dict:
    """Per-label P/R/F1 + macro/micro from already-binarized prediction matrices."""
    out: dict = {}
    tp_all = fp_all = fn_all = 0
    f1s = []
    for j, label in enumerate(labels):
        m = binary_prf(pred_mat[:, j], gold_mat[:, j])
        out[label] = m
        f1s.append(m["f1"])
        tp_all += m["tp"]
        fp_all += m["fp"]
        fn_all += m["fn"]
    micro_p = tp_all / (tp_all + fp_all) if tp_all + fp_all else 0.0
    micro_r = tp_all / (tp_all + fn_all) if tp_all + fn_all else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if micro_p + micro_r else 0.0
    out["macro_f1"] = round(float(np.mean(f1s)), 4) if f1s else 0.0
    out["micro"] = {"precision": round(micro_p, 4), "recall": round(micro_r, 4),
                    "f1": round(micro_f1, 4)}
    return out


def emission_volumes(pred_mat: np.ndarray, gold_mat: np.ndarray) -> dict:
    """Paper/entry emission volumes: the over-emission diagnostic this experiment targets."""
    pred_papers = int(np.sum(pred_mat.sum(axis=1) > 0))
    gold_papers = int(np.sum(gold_mat.sum(axis=1) > 0))
    return {
        "pred_entries": int(pred_mat.sum()),
        "gold_entries": int(gold_mat.sum()),
        "pred_papers": pred_papers,
        "gold_papers": gold_papers,
    }


# --------------------------------------------------------------------- model variants
def fit_tfidf():
    """char_wb 3-5 TF-IDF, 50k features, sublinear (identical to supervised_baseline)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(max_features=50000, analyzer="char_wb", ngram_range=(3, 5),
                           sublinear_tf=True)


def fit_head(X, y: np.ndarray):
    """
    One balanced logistic regression head (liblinear, deterministic). Returns None
    when the training slice contains a single class (degenerate fold) so the
    corresponding score column stays at 0.0 (never fires) downstream.
    """
    if len(np.unique(y)) < 2:
        return None
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=2000, solver="liblinear", class_weight="balanced",
                             random_state=SEED)
    clf.fit(X, y)
    return clf


def score_heads(X, heads, dims: int) -> np.ndarray:
    """Probability column matrix for a list of fitted binary heads."""
    out = np.zeros((X.shape[0], dims), dtype=np.float32)
    for j, clf in enumerate(heads):
        if clf is not None and len(np.unique(clf.classes_)) == 2:
            out[:, j] = clf.predict_proba(X)[:, 1]
        # head trained on a single class: column stays 0.0 (never fires)
    return out


def run_s1(train_idx: np.ndarray, val_idx: np.ndarray, docs: list[str],
           Y_cat: np.ndarray, Y_term: np.ndarray):
    """
    S1 paper-level OvR for ONE fold: fit vectorizer + heads on train papers, produce
    probability matrices for the val papers. Returns (cat_probs, term_probs) rows
    aligned to val_idx.
    """
    train_docs = [docs[i] for i in train_idx]
    val_docs = [docs[i] for i in val_idx]
    vec = fit_tfidf()
    Xtr = vec.fit_transform(train_docs)
    Xva = vec.transform(val_docs)
    cat_heads = [fit_head(Xtr, Y_cat[train_idx, j]) for j in range(Y_cat.shape[1])]
    term_heads = [fit_head(Xtr, Y_term[train_idx, j]) for j in range(Y_term.shape[1])]
    cat_probs = score_heads(Xva, cat_heads, Y_cat.shape[1])
    term_probs = score_heads(Xva, term_heads, Y_term.shape[1])
    return cat_probs, term_probs


def run_s2_fold(train_idx: np.ndarray, val_idx: np.ndarray, windows: list[list[str]],
                Y_cat: np.ndarray):
    """
    S2 window-level category model for ONE fold: windows inherit their paper's
    category labels (distant supervision); the paper score is the MAX window
    probability. Windows come from the 8k-capped text, so a paper's windows never
    appear in another fold.
    """
    train_texts, train_y = [], []
    for i in train_idx:
        ws = windows[i]
        train_texts.extend(ws)
        train_y.append(np.tile(Y_cat[i], (len(ws), 1)))
    Ytr = np.vstack(train_y) if train_y else np.zeros((0, Y_cat.shape[1]), dtype=np.float32)
    vec = fit_tfidf()
    Xtr = vec.fit_transform(train_texts)
    Xva_per_paper = [vec.transform(windows[i]) if windows[i] else None for i in val_idx]
    cat_heads = [fit_head(Xtr, Ytr[:, j]) for j in range(Y_cat.shape[1])]
    out = np.zeros((len(val_idx), Y_cat.shape[1]), dtype=np.float32)
    for row, Xp in enumerate(Xva_per_paper):
        if Xp is None:
            continue  # empty text: paper score stays 0 (never fires)
        for j, clf in enumerate(cat_heads):
            if clf is not None and len(np.unique(clf.classes_)) == 2:
                out[row, j] = clf.predict_proba(Xp)[:, 1].max()
    return out


def gazetteer_hit_matrix(full_docs: list[str], term_vocab: list[str]) -> np.ndarray:
    """(n x T) case-insensitive substring hit counts for every term with lexicon stems."""
    mat = np.zeros((len(full_docs), len(term_vocab)), dtype=np.float32)
    lowered = [d.lower() for d in full_docs]
    for j, term in enumerate(term_vocab):
        stems = TERM_STEMS.get(term_code(term), [])
        if not stems:
            continue  # "Andere" buckets: no lexical anchor
        for i, text in enumerate(lowered):
            if not text:
                continue
            hits = 0
            for stem in stems:
                hits += text.count(stem)
            mat[i, j] = hits
    return mat


def run_s3(hit_matrix: np.ndarray, Y_term: np.ndarray,
           term_vocab: list[str], splits):
    """
    S3 gazetteer with an OOF-selected min-hit threshold: every candidate h in
    HITS_GRID is evaluated on the held-out fold of each of the 5 folds and the h
    with the best MEAN held-out frequent-term macro-F1 wins (h*). Selection therefore
    never touches a paper's own fold decision and stays comparable to the S1/S2
    threshold protocol. No learned model is involved. Returns a result dict with the
    OOF metrics at h* and the full per-h sweep for transparency.
    """
    def macro_at(h: int, idx: np.ndarray) -> float:
        pred = (hit_matrix[idx] >= float(h)).astype(np.float32)
        return binary_matrix_metrics(pred, Y_term[idx], term_vocab)["macro_f1"]

    mean_f1: dict[int, float] = {}
    fold_f1_by_h: dict[int, list[float]] = {}
    for h in HITS_GRID:
        f1s = [macro_at(h, val_idx) for _, val_idx in splits]
        mean_f1[h] = float(np.mean(f1s))
        fold_f1_by_h[h] = [round(f, 4) for f in f1s]
    h_star = int(max(mean_f1, key=mean_f1.get))

    pred_term = (hit_matrix >= float(h_star)).astype(np.float32)
    term_metrics = binary_matrix_metrics(pred_term, Y_term, term_vocab)
    # categories derived from emitted terms via the CICES section prefix
    return {
        "h_star": h_star,
        "oof_mean_term_macro_f1_per_h": {str(h): round(v, 4) for h, v in mean_f1.items()},
        "term_metrics": term_metrics,
        "pred_term_oof": pred_term,
        "fold_f1s_at_star": fold_f1_by_h[h_star],
    }


def derive_categories_from_terms(pred_term_mat: np.ndarray, term_vocab: list[str],
                                 prefix2cat: dict[str, str]) -> np.ndarray:
    """(n x 3) binary category matrix derived from emitted terms' CICES prefixes."""
    out = np.zeros((pred_term_mat.shape[0], len(SERVICE_CATEGORIES)), dtype=np.float32)
    cat_idx = {c: i for i, c in enumerate(SERVICE_CATEGORIES)}
    for row in range(pred_term_mat.shape[0]):
        cats = set()
        for j, term in enumerate(term_vocab):
            if pred_term_mat[row, j] > 0:
                prefix = term_code(term).split(".")[0]
                cat = prefix2cat.get(prefix)
                if cat and cat in cat_idx:
                    cats.add(cat)
        for c in cats:
            out[row, cat_idx[c]] = 1.0
    return out


# ------------------------------------------------------- full-corpus OOF orchestrators
def oof_s1(docs: list[str], Y_cat: np.ndarray, Y_term: np.ndarray, splits):
    """Runs S1 over all folds; returns OOF (cat_probs, term_probs) for every paper."""
    oof_cat = np.zeros_like(Y_cat)
    oof_term = np.zeros_like(Y_term)
    for train_idx, val_idx in splits:
        cat_probs, term_probs = run_s1(train_idx, val_idx, docs, Y_cat, Y_term)
        oof_cat[val_idx] = cat_probs
        oof_term[val_idx] = term_probs
    return oof_cat, oof_term


def oof_s2(windows: list[list[str]], Y_cat: np.ndarray, splits):
    oof_cat = np.zeros_like(Y_cat)
    for train_idx, val_idx in splits:
        oof_cat[val_idx] = run_s2_fold(train_idx, val_idx, windows, Y_cat)
    return oof_cat


# --------------------------------------------------------------- dev-side prediction
def dev_scores_s1(train_docs: list[str], Y_cat_train, Y_term_train,
                  dev_docs: list[str]):
    """Fits S1 on ALL train papers and scores the dev papers."""
    vec = fit_tfidf()
    Xtr = vec.fit_transform(train_docs)
    Xde = vec.transform(dev_docs)
    cat_heads = [fit_head(Xtr, Y_cat_train[:, j]) for j in range(Y_cat_train.shape[1])]
    term_heads = [fit_head(Xtr, Y_term_train[:, j]) for j in range(Y_term_train.shape[1])]
    return score_heads(Xde, cat_heads, Y_cat_train.shape[1]), \
        score_heads(Xde, term_heads, Y_term_train.shape[1])


def dev_scores_s2(train_windows: list[list[str]], Y_cat_train,
                  dev_windows: list[list[str]]):
    """Fits S2 on ALL train papers and scores dev papers by max window probability."""
    train_texts, train_y = [], []
    for ws, y in zip(train_windows, Y_cat_train):
        train_texts.extend(ws)
        train_y.append(np.tile(y, (len(ws), 1)))
    Ytr = np.vstack(train_y)
    vec = fit_tfidf()
    Xtr = vec.fit_transform(train_texts)
    heads = [fit_head(Xtr, Ytr[:, j]) for j in range(Ytr.shape[1])]
    out = np.zeros((len(dev_windows), Ytr.shape[1]), dtype=np.float32)
    for row, ws in enumerate(dev_windows):
        if not ws:
            continue
        Xp = vec.transform(ws)
        for j, clf in enumerate(heads):
            if clf is not None and len(np.unique(clf.classes_)) == 2:
                out[row, j] = clf.predict_proba(Xp)[:, 1].max()
    return out


# ------------------------------------------------------------------- record building
def build_service_entries(pred_cats: set[str], pred_terms: list[str],
                          term2cat: dict[str, str]) -> list[dict]:
    """
    Builds ecosystem_service entries: one entry per emitted term (category from the
    train term vocabulary) plus category-only entries for predicted categories with
    no emitted term (term=null), matching the gold entry schema.
    """
    entries: list[dict] = []
    used_cats: set[str] = set()
    for term in pred_terms:
        cat = term2cat.get(term)
        if cat is None:
            continue
        used_cats.add(cat)
        entries.append({"category": cat, "term": term, "details": ""})
    for cat in sorted(pred_cats):
        if cat not in used_cats:
            entries.append({"category": cat, "term": None, "details": ""})
    return entries


def build_pred_records(ids: list[str], entries_per_id: dict[str, list[dict]]) -> dict[str, dict]:
    """Full 9-field records (service filled, other fields empty by construction)."""
    records: dict[str, dict] = {}
    for zid in ids:
        records[zid] = {
            "zotitem_ptr_id": zid,
            "habitat": [],
            "biodiversity_level": [],
            "ecosystem_type": [],
            "taxa": [],
            "ecosystem_service": entries_per_id.get(zid, []),
        }
    return records


def write_per_paper(out_dir: Path, model_id: str, dev_ids: list[str],
                    dev_gold: dict[str, dict], pred_records: dict[str, dict],
                    sources: dict[str, str], text_budget: str) -> None:
    """Per-paper service correctness record (AGENTS.md section 3.5, service fields)."""
    with open(out_dir / f"{model_id}_per_paper.jsonl", "w", encoding="utf-8") as fh:
        for zid in dev_ids:
            gold_rec = dev_gold.get(zid, {})
            pred_rec = pred_records.get(zid, {})
            g_cats, g_terms = service_sets(gold_rec)
            p_cats, p_terms = service_sets(pred_rec)
            row = {
                "zotitem_ptr_id": zid,
                "correct": {
                    "ecosystem_service.category": bool(g_cats) and g_cats == p_cats,
                    "ecosystem_service.term": bool(g_terms) and g_terms == p_terms,
                },
                "gold_service": {"categories": sorted(g_cats), "terms": sorted(g_terms)},
                "pred_service": {"categories": sorted(p_cats), "terms": sorted(p_terms)},
                "modeled_fields": ["ecosystem_service.category", "ecosystem_service.term"],
                "pipeline": {
                    "phase": "service_detector_variants",
                    "text_source": sources.get(zid, "missing"),
                    "text_budget": text_budget,
                },
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def format_oof_report(title: str, cat_metrics: dict, term_metrics: dict | None,
                      term_vocab: list[str], vol_cat: dict, vol_term: dict | None,
                      extra_lines: list[str] | None = None) -> str:
    """Human-readable ASCII report for the OOF channel (the primary signal)."""
    def thr(m: dict) -> str:
        # threshold-free matchers (S3 binary matrices) have no threshold entry
        return f"{m['threshold']:>6.2f}" if "threshold" in m else f"{'-':>6}"

    lines = ["=" * 78, f" OOF (5-fold, train-908) — {title}", "=" * 78]
    lines.append(f"{'category label':<42}{'P':>7}{'R':>7}{'F1':>7}{'TP':>5}{'FP':>5}{'FN':>5}{'thr':>6}")
    for label in SERVICE_CATEGORIES:
        m = cat_metrics[label]
        lines.append(f"{label:<42}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}"
                     f"{m['tp']:>5d}{m['fp']:>5d}{m['fn']:>5d}{thr(m)}")
    lines.append(f"{'>> CATEGORY MACRO-F1 (OOF)':<42}{'':>21}{cat_metrics['macro_f1']:>7.3f}")
    lines.append(f"{'>> CATEGORY MICRO-F1 (OOF)':<42}{'':>21}{cat_metrics['micro']['f1']:>7.3f}")
    lines.append(f"  volumes: {json.dumps(vol_cat)}")
    if term_metrics is not None:
        lines.append("-" * 78)
        lines.append(f"{'frequent term (code)':<42}{'P':>7}{'R':>7}{'F1':>7}{'TP':>5}{'FP':>5}{'FN':>5}{'thr':>6}")
        for term in term_vocab:
            m = term_metrics[term]
            lines.append(f"{term_code(term):<42}{m['precision']:>7.3f}{m['recall']:>7.3f}"
                         f"{m['f1']:>7.3f}{m['tp']:>5d}{m['fp']:>5d}{m['fn']:>5d}{thr(m)}")
        lines.append(f"{'>> TERM MACRO-F1 (OOF, frequent set)':<42}{'':>21}{term_metrics['macro_f1']:>7.3f}")
        lines.append(f"{'>> TERM MICRO-F1 (OOF, frequent set)':<42}{'':>21}{term_metrics['micro']['f1']:>7.3f}")
        lines.append(f"  volumes: {json.dumps(vol_term)}")
    if extra_lines:
        lines.extend(extra_lines)
    lines.append("=" * 78)
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------- S4 (e5)
def _e5_encode(texts: list[str], tokenizer, model, batch_size: int = 64) -> np.ndarray:
    """
    Encodes texts with multilingual-e5-small using the reference e5 recipe: "passage: "
    prefix, mean pooling over the attention mask, L2 normalization. This replicates
    sentence-transformers' default pooling for e5 without needing that package
    (plain transformers is what the gruenau venv ships).
    """
    import torch
    import torch.nn.functional as F

    prefixed = [f"passage: {t}" if t.strip() else "passage: (empty)" for t in texts]
    out = np.zeros((len(prefixed), model.config.hidden_size), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(prefixed), batch_size):
            batch = prefixed[start: start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=512,
                            return_tensors="pt").to(model.device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = F.normalize(pooled, p=2, dim=1)
            out[start: start + len(batch)] = pooled.cpu().numpy().astype(np.float32)
    return out


def s4_embed_mode(args) -> None:
    """
    Gruenau-GPU step: embed train + dev texts with multilingual-e5-small and save a
    self-contained .npz (ids + embeddings). Labels are NOT saved here (always
    re-derived from gold on the training side to avoid stale-label bugs).
    """
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(f"--s4-embed requires transformers on this machine: {exc}")
    import torch

    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    train_ids = sorted(train_gold.keys())
    dev_ids = [l.strip() for l in
               (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    dirs = ROUTE_DIRS[args.route]
    print(f"[s4-embed] loading texts (route={args.route}) ...", flush=True)
    train_texts, train_sources = load_split_texts(dirs["train"], train_ids)
    dev_texts, dev_sources = load_split_texts(dirs["dev"], dev_ids)
    capped_train = [t[:MAX_CHARS_EMBED] for t in train_texts]
    capped_dev = [t[:MAX_CHARS_EMBED] for t in dev_texts]
    print(f"[s4-embed] train={len(capped_train)} dev={len(capped_dev)} "
          f"(missing: train={sum(1 for s in train_sources.values() if s == 'missing')}, "
          f"dev={sum(1 for s in dev_sources.values() if s == 'missing')})", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = "intfloat/multilingual-e5-small"
    print(f"[s4-embed] loading {name} on {device} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device)
    print("[s4-embed] embedding train ...", flush=True)
    emb_train = _e5_encode(capped_train, tokenizer, model)
    print("[s4-embed] embedding dev ...", flush=True)
    emb_dev = _e5_encode(capped_dev, tokenizer, model)
    out_path = Path(args.out_dir) / f"s4_e5_embeddings_{args.route}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, train_ids=np.array(train_ids), dev_ids=np.array(dev_ids),
                        train_emb=emb_train, dev_emb=emb_dev)
    (out_path.parent / (out_path.stem + ".meta.json")).write_text(json.dumps({
        "model": "intfloat/multilingual-e5-small", "prefix": "passage: ",
        "pooling": "attention-mask mean pooling + L2 normalize",
        "route": args.route, "max_chars": MAX_CHARS_EMBED,
        "n_train": len(train_ids), "n_dev": len(dev_ids),
    }, indent=2), encoding="utf-8")
    print(f"[s4-embed] saved {out_path}", flush=True)


# ------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trained ecosystem_service detectors S1/S2/S3/S4 (no API calls).")
    parser.add_argument("--route", choices=sorted(ROUTE_DIRS), default="grobid",
                        help="train/dev text route (default: grobid route texts)")
    parser.add_argument("--variants", default="s1,s2,s3",
                        help="comma list from {s1,s2,s3,s4}")
    parser.add_argument("--term-min-support", type=int, default=10,
                        help="min train-paper support for a term to be modeled/emitted")
    parser.add_argument("--out-dir", default="outputs/service_detectors",
                        help="log/comparison directory (relative to repo root)")
    parser.add_argument("--s4-embed", action="store_true",
                        help="S4 GPU step: embed texts to .npz (run on gruenau)")
    parser.add_argument("--s4-embeddings", default=None,
                        help="S4 training step: .npz produced by --s4-embed")
    parser.add_argument("--export-best", default=None, metavar="MODEL_ID",
                        help="copy <MODEL_ID>_predictions.jsonl to <out-dir>/best_predictions.jsonl")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- artifact export mode: nothing else runs
    if args.export_best:
        src = REPO_ROOT / "outputs/service_detectors" / args.export_best / f"{args.export_best}_predictions.jsonl"
        dst = out_dir / "best_predictions.jsonl"
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[export-best] copied {src} -> {dst}")
        return

    t_start = time.time()
    variants = [v.strip().lower() for v in args.variants.split(",") if v.strip()]

    # ---- S4 GPU embedding step and exit
    if "s4" in variants and args.s4_embed:
        s4_embed_mode(args)
        return

    # ---- gold + texts
    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in
               (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    train_ids = sorted(train_gold.keys())
    print(f"[data] train={len(train_ids)} dev100={len(dev_ids)} route={args.route} "
          f"term_min_support={args.term_min_support}", flush=True)

    dirs = ROUTE_DIRS[args.route]
    print("[data] loading train texts (full, uncapped) ...", flush=True)
    train_full, train_sources = load_split_texts(dirs["train"], train_ids)
    print("[data] loading dev texts ...", flush=True)
    dev_full, dev_sources = load_split_texts(dirs["dev"], dev_ids)
    missing_train = sum(1 for s in train_sources.values() if s == "missing")
    source_counts = Counter(train_sources.values())
    print(f"[data] train text coverage: {len(train_ids) - missing_train}/{len(train_ids)} "
          f"({dict(source_counts)})", flush=True)

    # route-text budgets: paper-level 16k, windows 8k, gazetteer uncapped
    docs_paper = [t[:MAX_CHARS_PAPER] for t in train_full]
    dev_docs_paper = [t[:MAX_CHARS_PAPER] for t in dev_full]
    windows_train = [make_windows(t[:MAX_CHARS_WINDOWS]) for t in train_full]
    windows_dev = [make_windows(t[:MAX_CHARS_WINDOWS]) for t in dev_full]

    Y_cat, Y_term, term_vocab, term2cat, prefix2cat, support = build_labels(
        train_gold, train_ids, args.term_min_support)
    has_service = Y_cat.sum(axis=1) > 0
    print(f"[labels] papers with services: {int(has_service.sum())}/{len(train_ids)}; "
          f"frequent terms (>={args.term_min_support}): {len(term_vocab)}; "
          f"prefix->cat: {prefix2cat}", flush=True)
    lexicon_missing = [term for term in term_vocab
                       if not TERM_STEMS.get(term_code(term))]
    print(f"[labels] frequent terms WITHOUT gazetteer stems: {lexicon_missing}", flush=True)

    splits = stratified_folds(has_service, N_FOLDS, SEED)
    fold_sizes = [(len(a), len(b)) for a, b in splits]
    print(f"[folds] stratified 5-fold on has-service (seed {SEED}): {fold_sizes}", flush=True)

    gold_dev_records = {zid: dev_gold.get(zid, {}) for zid in dev_ids}
    gold_dev_mat_cat = np.zeros((len(dev_ids), len(SERVICE_CATEGORIES)), dtype=np.float32)
    cat_idx = {c: i for i, c in enumerate(SERVICE_CATEGORIES)}
    for row, zid in enumerate(dev_ids):
        for c in service_sets(dev_gold.get(zid, {}))[0]:
            if c in cat_idx:
                gold_dev_mat_cat[row, cat_idx[c]] = 1.0
    gold_dev_mat_term = np.zeros((len(dev_ids), len(term_vocab)), dtype=np.float32)
    term_pos = {t: i for i, t in enumerate(term_vocab)}
    for row, zid in enumerate(dev_ids):
        for t in service_sets(dev_gold.get(zid, {}))[1]:
            if t in term_pos:
                gold_dev_mat_term[row, term_pos[t]] = 1.0

    summary_rows: list[dict] = []

    # ================================================================= S1
    if "s1" in variants:
        t0 = time.time()
        model_id = f"s1_cat_ovr_{args.route}"
        title = f"S1 paper-level Category-OvR ({args.route} route)"
        print(f"\n[s1] {title}: 5-fold OOF ...", flush=True)
        oof_cat, oof_term = oof_s1(docs_paper, Y_cat, Y_term, splits)
        cat_thresholds = [best_threshold(oof_cat[:, j], Y_cat[:, j]) for j in range(Y_cat.shape[1])]
        cat_metrics = per_label_metrics(oof_cat, Y_cat, SERVICE_CATEGORIES, cat_thresholds)
        term_thresholds = [best_threshold(oof_term[:, j], Y_term[:, j]) for j in range(oof_term.shape[1])]
        term_metrics = per_label_metrics(oof_term, Y_term, term_vocab, term_thresholds)
        vol_cat = emission_volumes(oof_cat >= np.array(cat_thresholds), Y_cat)
        vol_term = emission_volumes(oof_term >= np.array(term_thresholds), Y_term)
        print(format_oof_report(title, cat_metrics, term_metrics, term_vocab, vol_cat, vol_term))

        print("[s1] scoring dev_100 ...", flush=True)
        dev_cat, dev_term = dev_scores_s1(docs_paper, Y_cat, Y_term, dev_docs_paper)
        persist_variant(
            model_id=model_id, title=title, out_dir=out_dir, route=args.route,
            train_sources=train_sources, dev_sources=dev_sources, dev_ids=dev_ids,
            dev_gold=dev_gold, gold_dev_records=gold_dev_records,
            gold_dev_mat_cat=gold_dev_mat_cat, gold_dev_mat_term=gold_dev_mat_term,
            dev_cat_scores=dev_cat, dev_term_scores=dev_term,
            cat_thresholds=cat_thresholds, term_thresholds=term_thresholds,
            term_vocab=term_vocab, term2cat=term2cat,
            oof_payload={"oof_category_metrics": cat_metrics, "oof_term_metrics": term_metrics,
                         "oof_volumes": {"category": vol_cat, "term": vol_term}},
            runtime=time.time() - t0, config={
                "variant": "S1 paper-level char_wb TF-IDF (3-5, 50k, sublinear) + balanced LogReg OvR",
                "max_chars_paper": MAX_CHARS_PAPER, "term_min_support": args.term_min_support,
                "n_folds": N_FOLDS, "seed": SEED, "train_text_coverage": dict(source_counts),
            }, summary_rows=summary_rows)

    # ================================================================= S2
    if "s2" in variants:
        t0 = time.time()
        model_id = f"s2_windows_{args.route}"
        title = f"S2 window-level Category + union ({args.route} route)"
        print(f"\n[s2] {title}: 5-fold OOF ...", flush=True)
        oof_cat = oof_s2(windows_train, Y_cat, splits)
        cat_thresholds = [best_threshold(oof_cat[:, j], Y_cat[:, j]) for j in range(Y_cat.shape[1])]
        cat_metrics = per_label_metrics(oof_cat, Y_cat, SERVICE_CATEGORIES, cat_thresholds)
        vol_cat = emission_volumes(oof_cat >= np.array(cat_thresholds), Y_cat)
        print(format_oof_report(title, cat_metrics, None, [], vol_cat, None))

        print("[s2] scoring dev_100 ...", flush=True)
        dev_cat = dev_scores_s2(windows_train, Y_cat, windows_dev)
        zero_term = np.zeros((len(dev_ids), len(term_vocab)), dtype=np.float32)
        persist_variant(
            model_id=model_id, title=title, out_dir=out_dir, route=args.route,
            train_sources=train_sources, dev_sources=dev_sources, dev_ids=dev_ids,
            dev_gold=dev_gold, gold_dev_records=gold_dev_records,
            gold_dev_mat_cat=gold_dev_mat_cat, gold_dev_mat_term=gold_dev_mat_term,
            dev_cat_scores=dev_cat, dev_term_scores=zero_term,
            cat_thresholds=cat_thresholds, term_thresholds=[1.1] * len(term_vocab),
            term_vocab=term_vocab, term2cat=term2cat,
            oof_payload={"oof_category_metrics": cat_metrics, "oof_volumes": {"category": vol_cat}},
            runtime=time.time() - t0, config={
                "variant": "S2 400-char windows (stride 200, 8k cap), window LogReg, paper=MAX prob",
                "window_size": WINDOW_SIZE, "window_stride": WINDOW_STRIDE,
                "max_chars_windows": MAX_CHARS_WINDOWS, "term_min_support": args.term_min_support,
                "n_folds": N_FOLDS, "seed": SEED, "train_text_coverage": dict(source_counts),
            }, summary_rows=summary_rows)

    # ================================================================= S3
    if "s3" in variants:
        t0 = time.time()
        model_id = f"s3_gazetteer_{args.route}"
        title = f"S3 CICES gazetteer matcher ({args.route} route)"
        print(f"\n[s3] {title}: hit counts + OOF min-hit threshold sweep ...", flush=True)
        hits = gazetteer_hit_matrix(train_full, term_vocab)
        s3 = run_s3(hits, Y_term, term_vocab, splits)
        pred_term_oof = s3["pred_term_oof"]
        pred_cat_oof = derive_categories_from_terms(pred_term_oof, term_vocab, prefix2cat)
        term_metrics = s3["term_metrics"]
        cat_metrics = binary_matrix_metrics(pred_cat_oof, Y_cat, SERVICE_CATEGORIES)
        vol_term = emission_volumes(pred_term_oof, Y_term)
        vol_cat = emission_volumes(pred_cat_oof, Y_cat)
        print(format_oof_report(
            title, cat_metrics, term_metrics, term_vocab, vol_cat, vol_term,
            extra_lines=[
                f"  selected min-hit count h* = {s3['h_star']} "
                f"(OOF mean term macro-F1 per h: {s3['oof_mean_term_macro_f1_per_h']})",
                f"  per-fold term macro-F1 at h*: {s3['fold_f1s_at_star']}",
            ]))

        print("[s3] scoring dev_100 ...", flush=True)
        dev_hits = gazetteer_hit_matrix(dev_full, term_vocab)
        dev_pred_term = (dev_hits >= float(s3["h_star"])).astype(np.float32)
        dev_pred_cat = derive_categories_from_terms(dev_pred_term, term_vocab, prefix2cat)
        zero_term_scores = np.full(dev_pred_term.shape, -1.0, dtype=np.float32)  # below any threshold
        persist_variant(
            model_id=model_id, title=title, out_dir=out_dir, route=args.route,
            train_sources=train_sources, dev_sources=dev_sources, dev_ids=dev_ids,
            dev_gold=dev_gold, gold_dev_records=gold_dev_records,
            gold_dev_mat_cat=gold_dev_mat_cat, gold_dev_mat_term=gold_dev_mat_term,
            dev_cat_scores=dev_pred_cat, dev_term_scores=zero_term_scores,
            cat_thresholds=[0.5] * len(SERVICE_CATEGORIES),
            term_thresholds=[0.0] * len(term_vocab),
            term_vocab=term_vocab, term2cat=term2cat,
            dev_binary_term=dev_pred_term,
            oof_payload={"oof_category_metrics": cat_metrics, "oof_term_metrics": term_metrics,
                         "oof_volumes": {"category": vol_cat, "term": vol_term},
                         "min_hit_selection": s3["oof_mean_term_macro_f1_per_h"], "h_star": s3["h_star"],
                         "fold_term_macro_f1_at_star": s3["fold_f1s_at_star"],
                         "frequent_terms_without_stems": lexicon_missing},
            runtime=time.time() - t0, config={
                "variant": "S3 hand-curated CICES stem gazetteer, substring counts, OOF-selected min-hit threshold",
                "term_min_support": args.term_min_support, "n_folds": N_FOLDS, "seed": SEED,
                "hits_grid": HITS_GRID, "train_text_coverage": dict(source_counts),
            }, summary_rows=summary_rows)

    # ================================================================= S4
    if "s4" in variants:
        if not args.s4_embeddings:
            print("\n[s4] skipped: pass --s4-embeddings <npz> (produced by --s4-embed on gruenau)")
        else:
            t0 = time.time()
            model_id = f"s4_e5_logreg_{args.route}"
            title = f"S4 e5 paper-embedding LogReg ({args.route} route)"
            print(f"\n[s4] {title}: loading {args.s4_embeddings} ...", flush=True)
            payload = np.load(REPO_ROOT / args.s4_embeddings, allow_pickle=False)
            emb_ids = [str(x) for x in payload["train_ids"]]
            emb = payload["train_emb"]
            assert emb_ids == train_ids, "embedding npz train ids do not match gold train ids"
            oof_cat = np.zeros_like(Y_cat)
            for train_idx, val_idx in splits:
                heads = [fit_head(emb[train_idx], Y_cat[train_idx, j]) for j in range(Y_cat.shape[1])]
                oof_cat[val_idx] = score_heads(emb[val_idx], heads, Y_cat.shape[1])
            cat_thresholds = [best_threshold(oof_cat[:, j], Y_cat[:, j]) for j in range(Y_cat.shape[1])]
            cat_metrics = per_label_metrics(oof_cat, Y_cat, SERVICE_CATEGORIES, cat_thresholds)
            vol_cat = emission_volumes(oof_cat >= np.array(cat_thresholds), Y_cat)
            print(format_oof_report(title, cat_metrics, None, [], vol_cat, None))

            dev_ids_emb = [str(x) for x in payload["dev_ids"]]
            assert dev_ids_emb == dev_ids, "embedding npz dev ids do not match dev_100_ids.txt"
            dev_emb = payload["dev_emb"]
            heads = [fit_head(emb, Y_cat[:, j]) for j in range(Y_cat.shape[1])]
            dev_cat = score_heads(dev_emb, heads, Y_cat.shape[1])
            zero_term = np.zeros((len(dev_ids), len(term_vocab)), dtype=np.float32)
            persist_variant(
                model_id=model_id, title=title, out_dir=out_dir, route=args.route,
                train_sources=train_sources, dev_sources=dev_sources, dev_ids=dev_ids,
                dev_gold=dev_gold, gold_dev_records=gold_dev_records,
                gold_dev_mat_cat=gold_dev_mat_cat, gold_dev_mat_term=gold_dev_mat_term,
                dev_cat_scores=dev_cat, dev_term_scores=zero_term,
                cat_thresholds=cat_thresholds, term_thresholds=[1.1] * len(term_vocab),
                term_vocab=term_vocab, term2cat=term2cat,
                oof_payload={"oof_category_metrics": cat_metrics, "oof_volumes": {"category": vol_cat}},
                runtime=time.time() - t0, config={
                    "variant": "S4 multilingual-e5-small paper embeddings (8k cap, passage prefix) + balanced LogReg",
                    "embeddings_npz": args.s4_embeddings, "max_chars_embed": MAX_CHARS_EMBED,
                    "term_min_support": args.term_min_support, "n_folds": N_FOLDS, "seed": SEED,
                }, summary_rows=summary_rows)

    # ============================================================ summary / comparison
    elapsed = time.time() - t_start
    write_comparison(out_dir, summary_rows, args)
    print(f"\n[done] all variants finished in {elapsed:.1f}s; comparison at "
          f"{out_dir / 'COMPARISON.md'}", flush=True)


def persist_variant(model_id: str, title: str, out_dir: Path, route: str,
                    train_sources: dict, dev_sources: dict, dev_ids: list[str],
                    dev_gold: dict, gold_dev_records: dict, gold_dev_mat_cat: np.ndarray,
                    gold_dev_mat_term: np.ndarray, dev_cat_scores: np.ndarray,
                    dev_term_scores: np.ndarray, cat_thresholds: list[float],
                    term_thresholds: list[float], term_vocab: list[str],
                    term2cat: dict[str, str], oof_payload: dict, runtime: float,
                    config: dict, summary_rows: list[dict],
                    dev_binary_term: np.ndarray | None = None) -> None:
    """
    Shared persistence for all variants: builds dev records from thresholded scores,
    evaluates on dev_100 (secondary, noisy channel), writes the standard run
    artifacts (save_reproducible_run) + per-paper record + OOF metrics JSON, prints
    the dev report, and appends a summary row for COMPARISON.md.
    """
    # --- dev emission from (binary matrix | score matrix) + thresholds
    if dev_binary_term is not None:
        dev_pred_term_mat = dev_binary_term
    else:
        dev_pred_term_mat = (dev_term_scores >= np.array(term_thresholds)).astype(np.float32)
    dev_pred_cat_mat = (dev_cat_scores >= np.array(cat_thresholds)).astype(np.float32)

    entries_per_id: dict[str, list[dict]] = {}
    for row, zid in enumerate(dev_ids):
        pred_cats = {SERVICE_CATEGORIES[j] for j in range(len(SERVICE_CATEGORIES))
                     if dev_pred_cat_mat[row, j] > 0}
        pred_terms = [term_vocab[j] for j in range(len(term_vocab))
                      if dev_pred_term_mat[row, j] > 0]
        entries_per_id[zid] = build_service_entries(pred_cats, pred_terms, term2cat)
    pred_records = build_pred_records(dev_ids, entries_per_id)

    # --- dev evaluation via the official evaluator (secondary, noise-dominated)
    metrics = evaluate_predictions(gold_dev_records, pred_records, filter_ids=set(dev_ids))
    vol_dev = {
        "pred_papers_with_service": int(sum(
            1 for zid in dev_ids if pred_records[zid]["ecosystem_service"])),
        "gold_papers_with_service": int(sum(
            1 for zid in dev_ids if dev_gold.get(zid, {}).get("ecosystem_service"))),
        "pred_category_papers": int((dev_pred_cat_mat.sum(axis=1) > 0).sum()),
        "gold_category_papers": int((gold_dev_mat_cat.sum(axis=1) > 0).sum()),
    }

    # --- per-paper correctness record (AGENTS.md 3.5)
    try:
        run_dir = save_reproducible_run(
            model_id=model_id, model_title=title, category="service_detectors",
            predictions=pred_records, metrics=metrics, runtime_seconds=runtime,
            seed=SEED, config=config,
            extra_artifacts={f"{model_id}_oof_metrics.json": oof_payload},
        )
    except Exception as exc:
        # save_reproducible_run writes ALL per-run artifacts BEFORE the final central
        # leaderboard refresh; the refresh can crash on FOREIGN malformed run_info.json
        # files in other output folders (observed: habitat V3 runs with a custom format).
        # Our own artifacts are complete at that point, so tolerate and continue.
        run_dir = REPO_ROOT / "outputs/service_detectors" / model_id
        expected = [f"{model_id}_run_info.json", f"{model_id}_metrics.json",
                    f"{model_id}_report.txt", f"{model_id}_predictions.jsonl",
                    f"{model_id}_submission.zip", f"{model_id}_oof_metrics.json"]
        missing = [f for f in expected if not (run_dir / f).exists()]
        if missing:
            raise RuntimeError(f"save_reproducible_run incomplete for {model_id}: "
                               f"missing {missing}") from exc
        print(f"[warn] central leaderboard update skipped ({type(exc).__name__}: {exc}); "
              f"artifacts for {model_id} are complete in {run_dir}")
    run_dir = Path(run_dir)
    write_per_paper(run_dir, model_id, dev_ids, dev_gold, pred_records,
                    dev_sources, f"paper={MAX_CHARS_PAPER}c")
    (run_dir / f"{model_id}_oof_report.txt").write_text(
        format_oof_report(title, oof_payload.get("oof_category_metrics", {}),
                          oof_payload.get("oof_term_metrics"), term_vocab,
                          oof_payload.get("oof_volumes", {}).get("category", {}),
                          oof_payload.get("oof_volumes", {}).get("term"),
                          extra_lines=None), encoding="utf-8")

    # --- console report (dev channel, with the standing noise caveat)
    cat_field = metrics["fields"]["ecosystem_service.category"]
    term_field = metrics["fields"]["ecosystem_service.term"]
    print(f"\n[dev-100: NOISE CAVEAT: only 8/100 papers have services; "
          f"1 paper = +/-0.125 F1 — OOF above is the primary verdict]")
    print(f"  dev ecosystem_service.category F1={cat_field['f1']} "
          f"(P {cat_field['precision']} / R {cat_field['recall']}, tp {cat_field['tp']} fp {cat_field['fp']} fn {cat_field['fn']})")
    print(f"  dev ecosystem_service.term     F1={term_field['f1']} "
          f"(P {term_field['precision']} / R {term_field['recall']}, tp {term_field['tp']} fp {term_field['fp']} fn {term_field['fn']})")
    print(f"  dev volumes: {json.dumps(vol_dev)}")

    summary_rows.append({
        "model_id": model_id,
        "title": title,
        "oof_cat_macro_f1": oof_payload.get("oof_category_metrics", {}).get("macro_f1"),
        "oof_cat_micro_f1": oof_payload.get("oof_category_metrics", {}).get("micro", {}).get("f1"),
        "oof_cat_pred_papers": oof_payload.get("oof_volumes", {}).get("category", {}).get("pred_papers"),
        "oof_term_macro_f1": oof_payload.get("oof_term_metrics", {}).get("macro_f1"),
        "oof_term_micro_f1": oof_payload.get("oof_term_metrics", {}).get("micro", {}).get("f1"),
        "dev_cat_f1": cat_field["f1"],
        "dev_term_f1": term_field["f1"],
        "dev_pred_papers": vol_dev["pred_papers_with_service"],
        "runtime_s": round(runtime, 1),
        "run_dir": str(run_dir),
    })


def write_comparison(out_dir: Path, rows: list[dict], args) -> None:
    """
    Writes COMPARISON.md: the OOF-first table + dev numbers with the noise caveat.
    Rows from previous invocations (e.g. a single-variant rerun) are preserved:
    existing table rows whose model_id is not re-reported here stay in place.
    """
    comp_path = out_dir / "COMPARISON.md"
    kept_rows: list[dict] = []
    if comp_path.exists():
        for line in comp_path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^\| \[.*\]\(([^/)]+)/\) ", line)
            if match and match.group(1) not in {r["model_id"] for r in rows}:
                kept_rows.append({"_raw_line": line})
    lines = [
        "# ecosystem_service detector variants — comparison",
        "",
        f"Text route per row title · term support cutoff: `>= {args.term_min_support}` train papers · "
        f"folds: 5-fold stratified (seed 42) on has-any-service · thresholds from OOF only.",
        "",
        "**Primary signal = 5-fold OOF on the 908 train papers.** Dev-100 columns are "
        "secondary and noise-dominated: only 8/100 dev papers have services, so one "
        "paper moves dev F1 by +/-0.125.",
        "",
        "Reference points (LLM pipelines, Dev-100): stack1 category 0.533 / term 0.400; "
        "Minh DS 0.522 / 0.400; our DS service recipe 0.316 / 0.186 (29-paper over-emission).",
        "",
        "| variant | OOF cat macro-F1 | OOF cat micro | OOF cat papers (pred vs 199) | "
        "OOF term macro (frequent) | OOF term micro | dev cat F1 | dev term F1 | dev papers (pred vs 8) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in kept_rows:
        lines.append(r["_raw_line"])
    for r in rows:
        lines.append(
            f"| [{r['title']}]({r['model_id']}/) "
            f"| {r['oof_cat_macro_f1']} | {r['oof_cat_micro_f1']} | {r['oof_cat_pred_papers']} "
            f"| {r['oof_term_macro_f1']} | {r['oof_term_micro_f1']} "
            f"| {r['dev_cat_f1']} | {r['dev_term_f1']} | {r['dev_pred_papers']} |")
    lines += [
        "",
        "Per-variant OOF details: `<model_id>/<model_id>_oof_metrics.json` and "
        "`<model_id>/<model_id>_oof_report.txt`; per-paper correctness in "
        "`<model_id>/<model_id>_per_paper.jsonl`; dev records in "
        "`<model_id>/<model_id>_predictions.jsonl`.",
    ]
    comp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[comparison] wrote {comp_path}")


if __name__ == "__main__":
    main()
