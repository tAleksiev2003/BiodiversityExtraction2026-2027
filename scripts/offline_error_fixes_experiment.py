#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Zero-API Offline Error-Driven Fixes Benchmark (A2b, A3, A4)
========================================================================================
- Purpose:
    Reproducibly benchmarks three strictly train-derived, zero-API-call post-processing
    interventions derived from our Dev-100 error analysis on BOTH active best pipelines:
      - Qwen-Best (HU `hu-reasoning` stack1+haball, C1 = 0.6163)
      - DS-biknn  (SAIA `deepseek-v4.1-flash-1017` biknn, C1 = 0.6102)

- Interventions (strict OFAT + combined check, zero Dev threshold tuning):
    1. A2b — Unambiguous Train Taxon -> species_group Map:
       Extracts scientific_name and german_name -> species_group mappings that appear
       in >= 2 training papers with 100% single-group purity, correcting systematic
       species_group misclassifications (e.g., mosses/algae -> Andere Pflanzen,
       fungi/bacteria -> Andere).
    2. A3 — Train-OOF Calibrated biodiversity_level Paper-Level Abstention Gate:
       Fits a 5-fold stratified OOF binary classifier (char_wb 3-5 TF-IDF + bibtex_type
       LogisticRegression) on the 908 train papers to estimate P(has_level | doc),
       selects threshold strictly on Train-OOF (highest threshold with OOF recall >= 0.92),
       and drops biodiversity_level on Dev papers below that threshold.
    3. A4 — Trained Mini-Transformer Habitat Union (`hab_v3d` & `hab_v3d_ptuned`):
       Fuses the zero-API fine-tuned multilingual-e5-base habitat detector
       (`outputs/habitat_detectors/hab_v3d_e5_base_wu_5ep/`) into each LLM's habitat
       predictions via deduplicated union.
    4. Combinations: A2b + A4 (default & ptuned) and A2b + A3 + A4.

- Outputs:
    - outputs/offline_error_fixes/offline_error_fixes.md
    - outputs/offline_error_fixes/offline_error_fixes.json
========================================================================================
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id, save_reproducible_run
from src.models.architectures.llm_rag_sections import apply_eco_type_land_rule

SEED = 42
N_BOOT = 1000

BASELINES = {
    "qwen_best": (
        "Qwen-Best (stack1+haball)",
        REPO_ROOT
        / "outputs/architectures"
        / "llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball"
        / "llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_predictions.jsonl",
    ),
    "ds_biknn": (
        "DS-biknn (SAIA)",
        REPO_ROOT
        / "outputs/architectures"
        / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn"
        / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_predictions.jsonl",
    ),
}

HAB_V3D_PATH = (
    REPO_ROOT
    / "outputs/habitat_detectors/hab_v3d_e5_base_wu_5ep/hab_v3d_e5_base_wu_5ep_predictions.jsonl"
)
HAB_V3D_PTUNED_PATH = (
    REPO_ROOT
    / "outputs/habitat_detectors/hab_v3d_e5_base_wu_5ep/hab_v3d_e5_base_wu_5ep_ptuned_predictions.jsonl"
)


def _load_doc_text(zid: str, rec: dict[str, Any], split: str) -> str:
    """Loads best available cached text for a train or dev paper."""
    if split == "train":
        candidates = [
            REPO_ROOT / "data/parsed_text/train" / f"{zid}.txt",
        ]
    else:
        candidates = [
            REPO_ROOT / "data/parsed_text/dev_full" / f"{zid}.txt",
            REPO_ROOT / "data/parsed_text/dev" / f"{zid}_p2.txt",
            REPO_ROOT / "data/parsed_text/dev" / f"{zid}.txt",
            REPO_ROOT / "data/parsed_text/marker_dev" / f"{zid}.md",
        ]
    for path in candidates:
        if path.exists():
            txt = path.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                return txt[:16000]
    return f"{rec.get('bibtex_title') or ''} {rec.get('bibtex_abstractNote') or ''}".strip()


def build_unambiguous_taxon_group_maps(
    train_records: dict[str, dict[str, Any]],
    min_papers: int = 2,
) -> tuple[dict[str, str], dict[str, str]]:
    """Extracts 100%-pure train scientific_name/german_name -> species_group maps (>=min_papers)."""
    sci_counts: dict[str, Counter[str]] = defaultdict(Counter)
    ger_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in train_records.values():
        seen_sci: set[tuple[str, str]] = set()
        seen_ger: set[tuple[str, str]] = set()
        for tax in rec.get("taxa") or []:
            if not isinstance(tax, dict):
                continue
            sg = str(tax.get("species_group") or "").strip()
            if not sg:
                continue
            sci = str(tax.get("scientific_name") or "").strip()
            ger = str(tax.get("german_name") or "").strip()
            if sci and sci != "-" and (sci, sg) not in seen_sci:
                seen_sci.add((sci, sg))
                sci_counts[sci][sg] += 1
            if ger and ger != "-" and (ger, sg) not in seen_ger:
                seen_ger.add((ger, sg))
                ger_counts[ger][sg] += 1

    sci_map = {
        k: next(iter(cnt))
        for k, cnt in sci_counts.items()
        if len(cnt) == 1 and next(iter(cnt.values())) >= min_papers
    }
    ger_map = {
        k: next(iter(cnt))
        for k, cnt in ger_counts.items()
        if len(cnt) == 1 and next(iter(cnt.values())) >= min_papers
    }
    return sci_map, ger_map


def apply_taxon_group_map(
    preds: dict[str, dict[str, Any]],
    sci_map: dict[str, str],
    ger_map: dict[str, str],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    """Applies unambiguous train taxon -> species_group map and logs every modification."""
    out = copy.deepcopy(preds)
    changes: list[dict[str, str]] = []
    for zid, pred in sorted(out.items()):
        new_taxa = []
        seen_keys: set[tuple[Any, Any, Any, bool]] = set()
        for tax in pred.get("taxa") or []:
            if not isinstance(tax, dict):
                continue
            sg = tax.get("species_group")
            sci = str(tax.get("scientific_name") or "").strip()
            ger = str(tax.get("german_name") or "").strip()
            mapped = None
            source = None
            if sci and sci in sci_map:
                mapped = sci_map[sci]
                source = f"sci:{sci}"
            elif ger and ger in ger_map:
                mapped = ger_map[ger]
                source = f"ger:{ger}"
            new_tax = dict(tax)
            if mapped and mapped != sg:
                changes.append(
                    {
                        "zot_id": zid,
                        "source": source or "",
                        "old_group": str(sg),
                        "new_group": mapped,
                    }
                )
                new_tax["species_group"] = mapped
            key = (
                new_tax.get("species_group"),
                new_tax.get("scientific_name"),
                new_tax.get("german_name"),
                bool(new_tax.get("collective_term", False)),
            )
            if key not in seen_keys:
                seen_keys.add(key)
                new_taxa.append(new_tax)
        pred["taxa"] = new_taxa
    return out, changes


def fit_level_abstention_gate(
    train_records: dict[str, dict[str, Any]],
    dev_records: dict[str, dict[str, Any]],
    dev_ids: list[str],
    target_oof_recall: float = 0.92,
) -> tuple[dict[str, float], float, dict[str, float]]:
    """Trains a 5-fold OOF binary P(has_level | doc) classifier; picks threshold on Train-OOF only."""
    train_ids = sorted(train_records.keys())
    y_train = np.array([1 if train_records[z].get("biodiversity_level") else 0 for z in train_ids])
    train_texts = [_load_doc_text(z, train_records[z], "train") for z in train_ids]
    dev_texts = [_load_doc_text(z, dev_records[z], "dev") for z in dev_ids]

    btypes = sorted({str(r.get("bibtex_type") or "unknown") for r in train_records.values()})
    btype_idx = {b: i for i, b in enumerate(btypes)}

    def _btype_mat(recs: dict[str, dict[str, Any]], ids: list[str]) -> csr_matrix:
        mat = np.zeros((len(ids), len(btypes)), dtype=np.float32)
        for row, zid in enumerate(ids):
            b = str(recs[zid].get("bibtex_type") or "unknown")
            if b in btype_idx:
                mat[row, btype_idx[b]] = 1.0
        return csr_matrix(mat)

    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=20000, sublinear_tf=True
    )
    X_tr = hstack([vec.fit_transform(train_texts), _btype_mat(train_records, train_ids)]).tocsr()
    X_dev = hstack([vec.transform(dev_texts), _btype_mat(dev_records, dev_ids)]).tocsr()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = np.zeros(len(train_ids), dtype=np.float64)
    for tr_i, va_i in skf.split(X_tr, y_train):
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
        clf.fit(X_tr[tr_i], y_train[tr_i])
        oof_probs[va_i] = clf.predict_proba(X_tr[va_i])[:, 1]

    best_thr = 0.0
    best_stats = {"oof_recall": 1.0, "oof_tnr": 0.0}
    for thr in np.linspace(0.05, 0.85, 81):
        pred_pos = oof_probs >= thr
        tp = int(np.sum(pred_pos & (y_train == 1)))
        fn = int(np.sum((~pred_pos) & (y_train == 1)))
        tn = int(np.sum((~pred_pos) & (y_train == 0)))
        fp = int(np.sum(pred_pos & (y_train == 0)))
        recall = tp / max(1, tp + fn)
        tnr = tn / max(1, tn + fp)
        if recall >= target_oof_recall and tnr >= best_stats["oof_tnr"]:
            best_thr = float(round(thr, 4))
            best_stats = {"oof_recall": round(recall, 4), "oof_tnr": round(tnr, 4)}

    full_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
    full_clf.fit(X_tr, y_train)
    dev_probs = full_clf.predict_proba(X_dev)[:, 1]
    return {zid: float(p) for zid, p in zip(dev_ids, dev_probs)}, best_thr, best_stats


def apply_level_gate(
    preds: dict[str, dict[str, Any]],
    dev_probs: dict[str, float],
    threshold: float,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Drops biodiversity_level on papers whose OOF-calibrated probability falls below threshold."""
    out = copy.deepcopy(preds)
    dropped_papers = 0
    for zid, pred in out.items():
        if pred.get("biodiversity_level") and dev_probs.get(zid, 1.0) < threshold:
            pred["biodiversity_level"] = []
            dropped_papers += 1
    return out, dropped_papers


def apply_habitat_union(
    preds: dict[str, dict[str, Any]],
    hab_detector_preds: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], int]:
    """Unions habitat labels from a trained habitat detector into LLM predictions."""
    out = copy.deepcopy(preds)
    added_labels = 0
    for zid, pred in out.items():
        base_h = list(pred.get("habitat") or [])
        det_h = list((hab_detector_preds.get(zid) or {}).get("habitat") or [])
        for h in det_h:
            if h not in base_h:
                base_h.append(h)
                added_labels += 1
        pred["habitat"] = base_h
    return out, added_labels


def paired_bootstrap_c1_delta(
    gold: dict[str, dict[str, Any]],
    base_preds: dict[str, dict[str, Any]],
    cand_preds: dict[str, dict[str, Any]],
    dev_ids: list[str],
    n_boot: int = N_BOOT,
) -> tuple[float, float, float]:
    """Computes paired bootstrap 95% CI on corpus C1 Macro-F1 delta (cand - base)."""
    rng = np.random.default_rng(SEED)
    n = len(dev_ids)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample_idx = rng.integers(0, n, size=n)
        g_sub: dict[str, dict[str, Any]] = {}
        b_sub: dict[str, dict[str, Any]] = {}
        c_sub: dict[str, dict[str, Any]] = {}
        sub_ids: set[str] = set()
        for k, idx in enumerate(sample_idx):
            zid = dev_ids[int(idx)]
            syn_id = f"{zid}__{k}"
            sub_ids.add(syn_id)
            g_sub[syn_id] = gold[zid]
            b_sub[syn_id] = base_preds[zid]
            c_sub[syn_id] = cand_preds[zid]
        mb = evaluate_predictions(g_sub, b_sub, filter_ids=sub_ids)
        mc = evaluate_predictions(g_sub, c_sub, filter_ids=sub_ids)
        deltas[b] = mc["c1_macro_f1"] - mb["c1_macro_f1"]
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    win_rate = float(np.mean(deltas > 0))
    return float(lo), float(hi), win_rate


def _extract_summary(metrics: dict[str, Any]) -> dict[str, float]:
    pf = metrics["fields"]
    return {
        "c1": round(metrics["c1_macro_f1"], 4),
        "c1_c2b": round(metrics["c2b_macro_f1"], 4),
        "micro": round(metrics["micro_f1"], 4),
        "habitat": round(pf["habitat"]["f1"], 4),
        "level": round(pf["biodiversity_level"]["f1"], 4),
        "eco_cat": round(pf["ecosystem_type.category"]["f1"], 4),
        "eco_term": round(pf["ecosystem_type.term"]["f1"], 4),
        "sp_group": round(pf["taxa.species_group"]["f1"], 4),
        "sci_name": round(pf["taxa.scientific_name"]["f1"], 4),
        "ger_name": round(pf["taxa.german_name"]["f1"], 4),
        "srv_cat": round(pf["ecosystem_service.category"]["f1"], 4),
        "srv_term": round(pf["ecosystem_service.term"]["f1"], 4),
    }


def apply_ectl_all(preds: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], int]:
    """Applies the train-derived land-only ecosystem_type rule across all predictions."""
    out = copy.deepcopy(preds)
    dropped = sum(apply_eco_type_land_rule(p) for p in out.values())
    return out, dropped


def derive_sparse_level_doctypes(
    train_records: dict[str, dict[str, Any]],
    min_count: int = 10,
    min_empty_rate: float = 0.80,
) -> set[str]:
    """Selects bibtex_types whose biodiversity_level is >=min_empty_rate empty on Train-908."""
    by_bt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in train_records.values():
        bt = str(rec.get("bibtex_type") or "unknown").strip().lower()
        by_bt[bt].append(rec)
    sparse: set[str] = set()
    for bt, recs in by_bt.items():
        if len(recs) >= min_count:
            empty_rate = sum(1 for r in recs if not r.get("biodiversity_level")) / len(recs)
            if empty_rate >= min_empty_rate:
                sparse.add(bt)
    return sparse


def apply_doctype_level_abstention(
    preds: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    sparse_doctypes: set[str],
) -> tuple[dict[str, dict[str, Any]], int]:
    """Drops biodiversity_level on train-derived sparse-level bibtex_types (>=80% empty on train)."""
    out = copy.deepcopy(preds)
    dropped_papers = 0
    for zid, pred in out.items():
        bt = str((records.get(zid) or {}).get("bibtex_type") or "").strip().lower()
        if bt in sparse_doctypes and pred.get("biodiversity_level"):
            pred["biodiversity_level"] = []
            dropped_papers += 1
    return out, dropped_papers


def _merge_two_provider_preds(
    ds_preds: dict[str, dict[str, Any]],
    qw_preds: dict[str, dict[str, Any]],
    dev_ids: list[str],
    mode: str,
) -> dict[str, dict[str, Any]]:
    """Builds strictly mechanistic 2-provider combinations (DS + Qwen, zero Dev tuning)."""
    merged: dict[str, dict[str, Any]] = {}
    for zid in dev_ids:
        d = ds_preds[zid]
        q = qw_preds[zid]
        if mode == "ds_plus_qwen_services":
            rec = copy.deepcopy(d)
            rec["ecosystem_service"] = copy.deepcopy(q.get("ecosystem_service") or [])
        elif mode == "field_specialty":
            # Provider specialization (a priori from independent provider recipes):
            # DS leads habitat & taxa; Qwen leads ecosystem_type (ectl) & ecosystem_service (svcg+svs).
            rec = copy.deepcopy(d)
            rec["ecosystem_type"] = copy.deepcopy(q.get("ecosystem_type") or [])
            rec["ecosystem_service"] = copy.deepcopy(q.get("ecosystem_service") or [])
        elif mode == "intersection":
            hab = [h for h in (d.get("habitat") or []) if h in set(q.get("habitat") or [])]
            if not hab:
                hab = list(d.get("habitat") or [])
            lvl = [v for v in (d.get("biodiversity_level") or []) if v in set(q.get("biodiversity_level") or [])]
            q_eco = {(e.get("category"), e.get("term")) for e in (q.get("ecosystem_type") or [])}
            eco = [e for e in (d.get("ecosystem_type") or []) if (e.get("category"), e.get("term")) in q_eco]
            q_srv = {(e.get("category"), e.get("term")) for e in (q.get("ecosystem_service") or [])}
            srv = [e for e in (d.get("ecosystem_service") or []) if (e.get("category"), e.get("term")) in q_srv]
            q_groups = {t.get("species_group") for t in (q.get("taxa") or []) if t.get("species_group")}
            taxa = [t for t in (d.get("taxa") or []) if t.get("species_group") in q_groups]
            rec = {
                "zotitem_ptr_id": zid,
                "habitat": hab,
                "biodiversity_level": lvl,
                "ecosystem_type": eco,
                "taxa": taxa,
                "ecosystem_service": srv,
            }
        elif mode == "union":
            hab = list(dict.fromkeys(list(d.get("habitat") or []) + list(q.get("habitat") or [])))
            lvl = list(dict.fromkeys(list(d.get("biodiversity_level") or []) + list(q.get("biodiversity_level") or [])))
            eco_seen: set[tuple[Any, Any]] = set()
            eco = []
            for e in list(d.get("ecosystem_type") or []) + list(q.get("ecosystem_type") or []):
                k = (e.get("category"), e.get("term"))
                if k not in eco_seen:
                    eco_seen.add(k)
                    eco.append(copy.deepcopy(e))
            srv_seen: set[tuple[Any, Any]] = set()
            srv = []
            for e in list(d.get("ecosystem_service") or []) + list(q.get("ecosystem_service") or []):
                k = (e.get("category"), e.get("term"))
                if k not in srv_seen:
                    srv_seen.add(k)
                    srv.append(copy.deepcopy(e))
            t_seen: set[tuple[Any, Any, Any, bool]] = set()
            taxa = []
            for t in list(d.get("taxa") or []) + list(q.get("taxa") or []):
                k = (t.get("species_group"), t.get("scientific_name"), t.get("german_name"), bool(t.get("collective_term", False)))
                if k not in t_seen:
                    t_seen.add(k)
                    taxa.append(copy.deepcopy(t))
            rec = {
                "zotitem_ptr_id": zid,
                "habitat": hab,
                "biodiversity_level": lvl,
                "ecosystem_type": eco,
                "taxa": taxa,
                "ecosystem_service": srv,
            }
        elif mode == "ds_best_plus_2of2_eco_qwen_srv":
            rec = copy.deepcopy(d)
            q_eco = {(e.get("category"), e.get("term")) for e in (q.get("ecosystem_type") or [])}
            rec["ecosystem_type"] = [e for e in (d.get("ecosystem_type") or []) if (e.get("category"), e.get("term")) in q_eco]
            rec["ecosystem_service"] = copy.deepcopy(q.get("ecosystem_service") or [])
        else:
            raise ValueError(f"Unknown merge mode: {mode}")
        rec["zotitem_ptr_id"] = zid
        merged[zid] = rec
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-API offline error-driven fixes & 2-provider hybrid benchmark")
    parser.add_argument("--save-winners", action="store_true", help="Save verified zero-API winners via save_reproducible_run()")
    args = parser.parse_args()
    t0 = time.time()

    train_records = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev_records = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [
        l.strip()
        for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    dev_id_set = set(dev_ids)

    sci_map, ger_map = build_unambiguous_taxon_group_maps(train_records, min_papers=2)
    sparse_lvl_doctypes = derive_sparse_level_doctypes(train_records, min_count=10, min_empty_rate=0.80)
    dev_level_probs, level_thr, level_oof_stats = fit_level_abstention_gate(
        train_records, dev_records, dev_ids, target_oof_recall=0.92
    )
    hab_v3d_preds = load_jsonl_by_id(HAB_V3D_PATH)
    hab_v3d_ptuned_preds = load_jsonl_by_id(HAB_V3D_PTUNED_PATH)

    results: dict[str, Any] = {
        "metadata": {
            "seed": SEED,
            "n_boot": N_BOOT,
            "a2b_sci_map_size": len(sci_map),
            "a2b_ger_map_size": len(ger_map),
            "r2d_sparse_level_doctypes": sorted(sparse_lvl_doctypes),
            "a3_level_threshold": level_thr,
            "a3_oof_stats": level_oof_stats,
        },
        "models": {},
        "two_provider_hybrids": {},
    }

    md_lines = [
        "# Zero-API Offline Error-Driven Fixes & 2-Provider Hybrid Benchmark (ectl, A2b, A3, A4, R2d)",
        "",
        "- **ectl (`--eco-type-land-rule`):** Train-derived convention dropping `Äcker und Ackerbrachen` / term-less `ecosystem_type` on land-only papers (already active in Qwen-Best; newly evaluated as zero-API post-processing on DS-biknn).",
        f"- **A2b (Unambiguous Train Taxon -> `species_group` Map):** `sci_map={len(sci_map)}`, `ger_map={len(ger_map)}` (100% pure across >= 2 train papers, zero Dev fitting).",
        f"- **R2d (Train-908 >=80%-Empty DocType Level Gate):** `bibtex_type in {sorted(sparse_lvl_doctypes)}` -> `biodiversity_level=[]` (Train-908 empty rates: book 89.7%, misc 87.5%, incollection 81.8%; zero Dev fitting).",
        f"- **A3 (Train-OOF `biodiversity_level` Gate):** `char_wb` (3-5) TF-IDF + `bibtex_type` balanced LogReg; OOF threshold `tau={level_thr:.2f}` (Train-OOF Recall={level_oof_stats['oof_recall']:.4f}, TNR={level_oof_stats['oof_tnr']:.4f}).",
        "- **A4 (`hab_v3d` Habitat Union):** Zero-API `multilingual-e5-base` habitat detector (`hab_v3d_e5_base_wu_5ep`, default & ptuned).",
        f"- **Bootstrap:** {N_BOOT} paired resamples over Dev-100 (`seed={SEED}`).",
        "",
    ]

    best_post_by_slug: dict[str, dict[str, dict[str, Any]]] = {}

    for slug, (label, pred_path) in BASELINES.items():
        base_preds = load_jsonl_by_id(pred_path)
        base_metrics = evaluate_predictions(dev_records, base_preds, filter_ids=dev_id_set)
        base_sum = _extract_summary(base_metrics)

        p_ectl, ectl_dropped = apply_ectl_all(base_preds)
        p_a2b, a2b_changes = apply_taxon_group_map(base_preds, sci_map, ger_map)
        p_r2d, r2d_dropped = apply_doctype_level_abstention(base_preds, dev_records, sparse_lvl_doctypes)
        p_a3, a3_dropped = apply_level_gate(base_preds, dev_level_probs, level_thr)
        p_a4_def, a4_def_added = apply_habitat_union(base_preds, hab_v3d_preds)
        p_a4_pt, a4_pt_added = apply_habitat_union(base_preds, hab_v3d_ptuned_preds)
        p_a2b_a4_def, _ = apply_habitat_union(p_a2b, hab_v3d_preds)
        p_a2b_a4_pt, _ = apply_habitat_union(p_a2b, hab_v3d_ptuned_preds)
        p_ectl_a2b, _ = apply_taxon_group_map(p_ectl, sci_map, ger_map)
        p_ectl_a2b_a4_pt, _ = apply_habitat_union(p_ectl_a2b, hab_v3d_ptuned_preds)
        p_ectl_a2b_a4_pt_r2d, r2d_combo_dropped = apply_doctype_level_abstention(
            p_ectl_a2b_a4_pt, dev_records, sparse_lvl_doctypes
        )
        p_all, _ = apply_level_gate(p_a2b_a4_def, dev_level_probs, level_thr)

        best_post_by_slug[slug] = p_ectl_a2b_a4_pt_r2d

        variants = [
            ("baseline", "Baseline", base_preds, "—"),
            ("ectl_only", "ectl: Eco-Type Land Rule", p_ectl, f"{ectl_dropped} eco dropped"),
            ("a2b_tgm", "A2b: Taxon->Group Map", p_a2b, f"{len(a2b_changes)} taxa fixed"),
            ("r2d_dt_lvl", "R2d: DocType>=80% Level Gate", p_r2d, f"{r2d_dropped} papers emptied"),
            ("a3_lvl_gate", "A3: Level Gate (OOF)", p_a3, f"{a3_dropped} papers emptied"),
            ("a4_hab_v3d", "A4: +hab_v3d Union", p_a4_def, f"+{a4_def_added} habitat labels"),
            ("a4_hab_v3d_pt", "A4: +hab_v3d_ptuned Union", p_a4_pt, f"+{a4_pt_added} habitat labels"),
            ("combo_a2b_a4", "Combo: A2b + A4 (hab_v3d)", p_a2b_a4_def, f"{len(a2b_changes)} taxa + {a4_def_added} hab"),
            ("combo_a2b_a4_pt", "Combo: A2b + A4 (ptuned)", p_a2b_a4_pt, f"{len(a2b_changes)} taxa + {a4_pt_added} hab"),
            ("combo_ectl_a2b_a4_pt", "Combo: ectl + A2b + A4 (ptuned)", p_ectl_a2b_a4_pt, f"{ectl_dropped} eco, {len(a2b_changes)} taxa, +{a4_pt_added} hab"),
            ("combo_ectl_a2b_a4_pt_r2d", "Combo: ectl + A2b + A4pt + R2d", p_ectl_a2b_a4_pt_r2d, f"{ectl_dropped} eco, {len(a2b_changes)} taxa, +{a4_pt_added} hab, {r2d_combo_dropped} lvl"),
            ("combo_a2b_a3_a4", "Combo: A2b + A3 + A4", p_all, f"{len(a2b_changes)} taxa, {a3_dropped} lvl, +{a4_def_added} hab"),
        ]

        model_out: dict[str, Any] = {"label": label, "a2b_changes": a2b_changes, "variants": {}}
        md_lines.append(f"## {label}")
        md_lines.append("")
        md_lines.append("| Variant | Edits | C1 | Δ C1 (95% Boot CI) | Win% | C1+C2b | Micro | Hab | Level | eco_cat | eco_term | sp_group |")
        md_lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")

        for v_key, v_name, v_preds, note in variants:
            m = evaluate_predictions(dev_records, v_preds, filter_ids=dev_id_set)
            s = _extract_summary(m)
            delta = round(s["c1"] - base_sum["c1"], 4)
            if v_key == "baseline":
                ci_str = "—"
                lo, hi, win = 0.0, 0.0, 0.0
            else:
                lo, hi, win = paired_bootstrap_c1_delta(dev_records, base_preds, v_preds, dev_ids)
                ci_str = f"{delta:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            model_out["variants"][v_key] = {
                "name": v_name,
                "note": note,
                "summary": s,
                "delta_c1": delta,
                "boot_ci_95": [round(lo, 4), round(hi, 4)],
                "boot_win_rate": round(win, 4),
            }
            win_s = "—" if v_key == "baseline" else f"{win * 100:.1f}%"
            md_lines.append(
                f"| {v_name} | {note} | **{s['c1']:.4f}** | {ci_str} | {win_s} | {s['c1_c2b']:.4f} | {s['micro']:.4f} | {s['habitat']:.4f} | {s['level']:.4f} | {s['eco_cat']:.4f} | {s['eco_term']:.4f} | {s['sp_group']:.4f} |"
            )

        md_lines.append("")
        if a2b_changes:
            md_lines.append(f"### A2b Audit Log ({label}, {len(a2b_changes)} edits)")
            md_lines.append("")
            for ch in a2b_changes:
                md_lines.append(f"- `{ch['zot_id']}` ({ch['source']}): `{ch['old_group']}` -> `{ch['new_group']}`")
            md_lines.append("")

        results["models"][slug] = model_out

    # 2-Provider Hybrid & Consensus section (strictly our own DS + Qwen post-processed bests)
    ds_best = best_post_by_slug["ds_biknn"]
    qw_best = best_post_by_slug["qwen_best"]
    ds_best_sum = _extract_summary(evaluate_predictions(dev_records, ds_best, filter_ids=dev_id_set))

    hybrids = [
        ("ds_best_ref", "Ref: DS-biknn + ectl + A2b + A4pt + R2d", ds_best),
        ("ds_plus_qwen_services", "Hybrid A: DS-Best+R2d + Qwen Services (C2b polish)", _merge_two_provider_preds(ds_best, qw_best, dev_ids, "ds_plus_qwen_services")),
        ("field_specialty", "Hybrid B: A-Priori Specialty (DS hab/lvl/taxa + Qwen eco/srv)", _merge_two_provider_preds(ds_best, qw_best, dev_ids, "field_specialty")),
        ("ds_best_plus_2of2_eco_qwen_srv", "Hybrid C: DS-Best+R2d + 2/2 eco_type + Qwen Services", _merge_two_provider_preds(ds_best, qw_best, dev_ids, "ds_best_plus_2of2_eco_qwen_srv")),
        ("intersection", "Consensus: 2-of-2 Intersection (DS hab fallback)", _merge_two_provider_preds(ds_best, qw_best, dev_ids, "intersection")),
        ("union", "Consensus: 1-of-2 Union (DS ∪ Qwen)", _merge_two_provider_preds(ds_best, qw_best, dev_ids, "union")),
    ]

    md_lines.append("## Own 2-Provider Hybrids (DS-Best + Qwen-Best, 0 extra API calls)")
    md_lines.append("")
    md_lines.append("| Hybrid | C1 | Δ C1 vs DS-Best (95% Boot CI) | Win% | C1+C2b | Micro | Hab | Level | eco_cat | eco_term | sp_group | srv_cat | srv_term |")
    md_lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    hybrid_preds_map: dict[str, dict[str, dict[str, Any]]] = {}
    for h_key, h_name, h_preds in hybrids:
        hybrid_preds_map[h_key] = h_preds
        m = evaluate_predictions(dev_records, h_preds, filter_ids=dev_id_set)
        s = _extract_summary(m)
        delta = round(s["c1"] - ds_best_sum["c1"], 4)
        if h_key == "ds_best_ref":
            ci_str, win_s = "—", "—"
            lo, hi, win = 0.0, 0.0, 0.0
        else:
            lo, hi, win = paired_bootstrap_c1_delta(dev_records, ds_best, h_preds, dev_ids)
            ci_str = f"{delta:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            win_s = f"{win * 100:.1f}%"
        results["two_provider_hybrids"][h_key] = {
            "name": h_name,
            "summary": s,
            "delta_c1_vs_ds_best": delta,
            "boot_ci_95": [round(lo, 4), round(hi, 4)],
            "boot_win_rate": round(win, 4),
        }
        md_lines.append(
            f"| {h_name} | **{s['c1']:.4f}** | {ci_str} | {win_s} | **{s['c1_c2b']:.4f}** | **{s['micro']:.4f}** | {s['habitat']:.4f} | {s['level']:.4f} | {s['eco_cat']:.4f} | {s['eco_term']:.4f} | {s['sp_group']:.4f} | {s['srv_cat']:.4f} | {s['srv_term']:.4f} |"
        )
    md_lines.append("")

    if args.save_winners:
        runtime = time.time() - t0
        to_save = [
            (
                "architectures",
                "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_ectl_tgm_habv3dpt_r2d",
                "Architecture 3 (DS-biknn + ectl + A2b + hab_v3d_ptuned + R2d DocType Level Gate): deepseek-v4.1-flash-1017",
                ds_best,
                {"provider": "saia", "model": "deepseek-v4.1-flash-1017", "base_run": "biknn", "post_rules": ["ectl", "taxon_group_map_ge2", "hab_v3d_ptuned_union", "r2d_sparse_level_doctypes"]},
            ),
            (
                "architectures",
                "llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_tgm_habv3dpt_r2d",
                "Architecture 3 (Qwen-Best + A2b + hab_v3d_ptuned + R2d DocType Level Gate): hu-reasoning",
                qw_best,
                {"provider": "hu", "model": "hu-reasoning", "base_run": "stack1_haball", "post_rules": ["taxon_group_map_ge2", "hab_v3d_ptuned_union", "r2d_sparse_level_doctypes"]},
            ),
            (
                "ensembles",
                "hybrid_own_ds_qwen_ectl_tgm_habv3dpt_r2d_srv",
                "Own 2-Provider Hybrid (DS-Best+R2d + Qwen calibrated services): deepseek-v4.1-flash-1017 + hu-reasoning",
                hybrid_preds_map["ds_plus_qwen_services"],
                {"providers": ["saia/deepseek-v4.1-flash-1017", "hu/hu-reasoning"], "merge_mode": "ds_plus_qwen_services", "post_rules": ["ectl", "taxon_group_map_ge2", "hab_v3d_ptuned_union", "r2d_sparse_level_doctypes"]},
            ),
        ]
        # Also save field_specialty if it beats ds_best on C1
        fs_c1 = results["two_provider_hybrids"]["field_specialty"]["summary"]["c1"]
        if fs_c1 > ds_best_sum["c1"]:
            to_save.append(
                (
                    "ensembles",
                    "hybrid_own_ds_qwen_field_specialty_ectl_tgm_habv3dpt_r2d",
                    "Own 2-Provider Field-Specialty Hybrid (DS hab/lvl/taxa + Qwen eco/srv + R2d): deepseek-v4.1-flash-1017 + hu-reasoning",
                    hybrid_preds_map["field_specialty"],
                    {"providers": ["saia/deepseek-v4.1-flash-1017", "hu/hu-reasoning"], "merge_mode": "field_specialty", "post_rules": ["ectl", "taxon_group_map_ge2", "hab_v3d_ptuned_union", "r2d_sparse_level_doctypes"]},
                )
            )
        for cat, mid, title, preds_obj, cfg in to_save:
            m = evaluate_predictions(dev_records, preds_obj, filter_ids=dev_id_set)
            try:
                save_reproducible_run(
                    model_id=mid,
                    model_title=title,
                    category=cat,
                    predictions=preds_obj,
                    metrics=m,
                    runtime_seconds=runtime,
                    seed=SEED,
                    config=cfg,
                )
            except Exception as exc:
                print(f"[warn] leaderboard refresh skipped for {mid}: {exc}")
            print(f"Saved reproducible run: outputs/{cat}/{mid}/ (C1={m['c1_macro_f1']:.4f}, C2b={m['c2b_macro_f1']:.4f}, Micro={m['micro_f1']:.4f})")

    out_dir = REPO_ROOT / "outputs/offline_error_fixes"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "offline_error_fixes.md"
    json_path = out_dir / "offline_error_fixes.json"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    print(f"\nSaved: {md_path} and {json_path}")


if __name__ == "__main__":
    main()
