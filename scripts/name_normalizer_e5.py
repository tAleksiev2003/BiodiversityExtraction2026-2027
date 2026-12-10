#!/usr/bin/env python3
"""
EXECUTIVE SUMMARY
=================
Concept & Goal:
    Embedding-guided taxa name normalizer (N5) for Subtask C2b
    (`taxa.scientific_name`, `taxa.german_name`). The difflib-based N2
    normalizer (scripts/name_normalizer_experiment.py) recovered only +0.010
    german F1 because it misses SEMANTIC near-misses: "Sprotte" vs gold
    "Europäische Sprotte" scores difflib 0.54, far below its 0.85 bar. This
    script replaces string distance with multilingual-e5-small embedding
    cosine similarity: every predicted name WITHOUT an exact glossary hit is
    mapped to its nearest glossary neighbor, and replaced only when
    cosine >= 0.90 (a-priori threshold, fixed by the experiment spec, never
    tuned on Dev). Zero LLM/API calls, fully offline post-processing.

How It Works:
    1. `embed` subcommand (intended: Gruenau GPU; actual run: lenlenovo CPU
       fallback — see Results): extracts all unique surface forms per field
       from (a) the Train-908 glossary built from `data/gold/train.jsonl`
       (sci + german, exactly like the difflib experiment) and (b) the
       DeepSeek-biknn predictions (`taxa.german_name`, `taxa.scientific_name`);
       embeds each list with `intfloat/multilingual-e5-small` using the
       official "query: " prefix on BOTH sides (symmetric similarity task),
       mean pooling over the attention mask, L2 normalization (cosine = dot).
       All embeddings are written to one NPZ in `outputs/name_normalizer_e5/`.
    2. `apply` subcommand (CPU, seconds): for each unique predicted name,
       skip if its normalized form is already a glossary entry (never touch
       canonical forms — "never-invent" stays); otherwise find the nearest
       glossary neighbor by cosine within the SAME field (german->german,
       sci->sci). Replace only if cos >= 0.90 and the maximum is unique
       (exact ties are treated as ambiguous and skipped). The replacement is
       always an existing glossary surface form, so we never invent names.
    3. Rescore with the official evaluator
       (`src.evaluation.evaluator.evaluate_predictions`, filtered to the 100
       valid Dev papers) and report sci/ger F1 for baseline vs N5, plus a
       full change ledger (each change classified against the same paper's
       gold set: fp_to_tp_won / tp_to_fp_lost / neutral) and the complete
       name->neighbor mapping table for auditability. A threshold sweep
       (0.85-0.95) is saved under `diagnostic_threshold_sweep` with an
       explicit dev-optimistic warning — it is NOT used for the verdict.

Results on Dev Set:
    Run note: Gruenau9 SSH was unreachable at run time (from both the Mac and
    lenlenovo), so the embedding pass ran as the documented CPU fallback on
    lenlenovo — the model (118M) is in lenlenovo's HF cache and embedding
    ~2,200 short names took 31.7s. `--device cuda` reruns the identical pass
    on Gruenau when reachable.

    Official evaluator (DeepSeek-biknn stack, 100 Dev papers):
      original            sci 0.3553 / ger 0.3350  (baselines reproduced exactly)
      e5 @ 0.90 (both)    sci 0.3496 (-0.0057) / ger 0.3719 (+0.0369)
      e5 @ 0.90 (ger only) sci 0.3553 (+0.0000) / ger 0.3719 (+0.0369)
    Changes at 0.90: 61 applied, 17 fp->tp won, 10 tp->fp lost, 0 deduped.
    Genuine wins include exactly the semantic near-misses difflib missed:
    'Sprotte' -> 'Europäische Sprotte' (cos 0.923, difflib 0.54), 'Seehund' ->
    'Seehunde', 'Invertebrata' -> 'Invertebraten', 'Phaeophycota' ->
    'Phaeophyceae', 'Crassostrea gigas' -> 'Magallana (Crassostrea) gigas'.
    The 10 losses are names whose gold form is NOT in the Train glossary
    ('Kahles Ferkelkraut', 'Feldmaus' -> plural 'Feldmäuse') or within-genus
    species swaps ('Galium tricornutum' -> 'Galium uliginosum', cos 0.915).
    Diagnostic sweep (dev-optimistic, NOT for adoption): thr 0.88 gives ger
    +0.0318; thr 0.95 eliminates all sci damage.

    VERDICT: YES — E5 matching beats difflib-N2 decisively: ger +0.0369 vs
    N2's +0.0100 (3.7x), and the target ger > 0.355 is REACHED at the
    a-priori 0.90 threshold. Cost: sci -0.0057 when applied to both fields;
    the german-only variant keeps sci at baseline while retaining the full
    ger gain (strictly dominates on this stack). Queue as OFAT: per-field
    threshold (sci >= 0.95, ger >= 0.90) — dev-optimistic if adopted from
    this sweep, must be re-measured against its own baseline.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Make the official evaluator importable when run from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions  # noqa: E402

# ---------------------------------------------------------------------------
# Default artifact paths (canonical DeepSeek-biknn run, same as difflib N2).
# ---------------------------------------------------------------------------
DEFAULT_DS_PREDICTIONS = (
    REPO_ROOT
    / "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn"
    / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_predictions.jsonl"
)
DEFAULT_GOLD = REPO_ROOT / "data/gold/dev.jsonl"
DEFAULT_DEV_IDS = REPO_ROOT / "data/gold/dev_100_ids.txt"
DEFAULT_TRAIN = REPO_ROOT / "data/gold/train.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs/name_normalizer_e5"
DEFAULT_MODEL = "intfloat/multilingual-e5-small"

# A-priori cosine threshold fixed by the experiment spec (NOT tuned on Dev).
COSINE_THRESHOLD = 0.90
# Diagnostic sweep values (dev-optimistic, never used for the verdict).
DIAGNOSTIC_THRESHOLDS = [0.85, 0.88, 0.92, 0.95]
# Exact-tie tolerance for "unique maximum" check on cosine similarities.
TIE_EPS = 1e-9
# Values shorter than this (e.g. "-" placeholders) are never normalized.
MIN_VALUE_LENGTH = 2

TARGET_FIELD_PATHS = ("taxa.scientific_name", "taxa.german_name")
E5_QUERY_PREFIX = "query: "


def normalize(value: str) -> str:
    """Lowercase and collapse all whitespace (trim included)."""
    return " ".join(value.lower().split())


# ---------------------------------------------------------------------------
# Glossary and prediction name extraction
# ---------------------------------------------------------------------------
def extract_glossary(train_path: Path) -> dict[str, list[str]]:
    """Unique canonical surface forms per field from the Train split."""
    surfaces: dict[str, set[str]] = {"scientific_name": set(), "german_name": set()}
    with open(train_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            for taxon in record.get("taxa") or []:
                if not isinstance(taxon, dict):
                    continue
                for field in surfaces:
                    raw = taxon.get(field)
                    text = str(raw).strip() if raw and str(raw).strip() else None
                    if text:
                        surfaces[field].add(text)
    return {field: sorted(vals) for field, vals in surfaces.items()}


def extract_pred_names(predictions: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Unique predicted surface forms per field across all Dev records."""
    surfaces: dict[str, set[str]] = {"scientific_name": set(), "german_name": set()}
    for record in predictions.values():
        for taxon in record.get("taxa") or []:
            if not isinstance(taxon, dict):
                continue
            for field in surfaces:
                raw = taxon.get(field)
                text = str(raw).strip() if raw and str(raw).strip() else None
                if text:
                    surfaces[field].add(text)
    return {field: sorted(vals) for field, vals in surfaces.items()}


# ---------------------------------------------------------------------------
# Embedding (subcommand `embed`)
# ---------------------------------------------------------------------------
def mean_pool(last_hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Attention-mask weighted mean pooling over token positions."""
    mask = mask[..., None].astype(np.float32)
    summed = (last_hidden * mask).sum(axis=1)
    counts = np.clip(mask.sum(axis=1), 1e-9, None)
    return summed / counts


def embed_texts(texts: list[str], device: str, batch_size: int = 64, max_length: int = 64) -> np.ndarray:
    """Embeds short name strings with multilingual-e5-small, L2-normalized.

    Uses the official "query: " prefix on BOTH sides: e5's model card calls
    for query/passage prefixes for asymmetric retrieval, and for symmetric
    similarity tasks the query prefix on both inputs is the recommended
    convention.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    model = AutoModel.from_pretrained(DEFAULT_MODEL)
    model.to(device).eval()

    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = [E5_QUERY_PREFIX + t for t in texts[start : start + batch_size]]
            encoded = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            hidden = model(**encoded).last_hidden_state
            pooled = mean_pool(
                hidden.cpu().numpy(), encoded["attention_mask"].cpu().numpy()
            )
            # L2 normalization -> cosine similarity equals the dot product.
            norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
            out[start : start + len(batch)] = (pooled / norms).astype(np.float32)
    return out


def run_embed(args: argparse.Namespace) -> None:
    """Embeds glossary and prediction names, writes the embeddings NPZ."""
    started = time.time()
    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[embed] device={device} model={DEFAULT_MODEL}")

    glossary = extract_glossary(args.train)
    predictions = {}
    with open(args.ds_predictions, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                predictions[obj["zotitem_ptr_id"]] = obj
    pred_names = extract_pred_names(predictions)

    arrays: dict[str, Any] = {"model": np.array(DEFAULT_MODEL), "device": np.array(device)}
    for field in ("german_name", "scientific_name"):
        g_names = glossary[field]
        p_names = pred_names[field]
        print(f"[embed] {field}: {len(g_names)} glossary forms, {len(p_names)} pred forms")
        arrays[f"{field}__glossary_names"] = np.array(g_names, dtype=object)
        arrays[f"{field}__glossary_emb"] = embed_texts(g_names, device)
        arrays[f"{field}__pred_names"] = np.array(p_names, dtype=object)
        arrays[f"{field}__pred_emb"] = embed_texts(p_names, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "e5_embeddings.npz"
    np.savez(out_path, **arrays)
    print(f"[embed] wrote {out_path} ({round(time.time() - started, 1)}s)")


# ---------------------------------------------------------------------------
# Matching + rewriting (subcommand `apply`)
# ---------------------------------------------------------------------------
def load_embeddings(path: Path) -> dict[str, dict[str, Any]]:
    """Loads the embeddings NPZ into per-field dicts of names + matrices."""
    z = np.load(path, allow_pickle=True)
    out: dict[str, dict[str, Any]] = {}
    for field in ("german_name", "scientific_name"):
        out[field] = {
            "glossary_names": [str(x) for x in z[f"{field}__glossary_names"]],
            "glossary_emb": np.asarray(z[f"{field}__glossary_emb"], dtype=np.float32),
            "pred_names": [str(x) for x in z[f"{field}__pred_names"]],
            "pred_emb": np.asarray(z[f"{field}__pred_emb"], dtype=np.float32),
        }
    return out


def build_name_map(
    embeddings: dict[str, dict[str, Any]], threshold: float
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, dict[str, Any]]]]:
    """Nearest-neighbor decision per unique predicted name (per field).

    Returns (final_map, diagnostic_map): `final_map` uses the a-priori
    threshold; `diagnostic_map` stores the raw best-neighbor data for the
    dev-optimistic threshold sweep (never used for the verdict).
    """
    final: dict[str, dict[str, dict[str, Any]]] = {}
    diagnostic: dict[str, dict[str, dict[str, Any]]] = {}
    for field, data in embeddings.items():
        glossary_norm = {normalize(n) for n in data["glossary_names"]}
        sims = data["pred_emb"] @ data["glossary_emb"].T  # cosine (rows are L2-normalized)
        field_final: dict[str, dict[str, Any]] = {}
        field_diag: dict[str, dict[str, Any]] = {}
        for i, pred_name in enumerate(data["pred_names"]):
            row = sims[i]
            best_j = int(np.argmax(row))
            best_cos = float(row[best_j])
            best_name = data["glossary_names"][best_j]
            ties = int(np.sum(row >= best_cos - TIE_EPS))
            entry = {
                "pred_name": pred_name,
                "best_glossary_name": best_name,
                "cosine": round(best_cos, 4),
                "unique_max": ties == 1,
                "already_canonical": normalize(pred_name) in glossary_norm,
            }
            field_diag[pred_name] = entry
            if entry["already_canonical"]:
                entry["decision"] = "skipped_already_canonical"
            elif not entry["unique_max"]:
                entry["decision"] = "skipped_ambiguous_tie"
            elif best_cos >= threshold and normalize(best_name) != normalize(pred_name):
                entry["decision"] = "replaced"
            else:
                entry["decision"] = f"kept_below_threshold" if best_cos < threshold else "kept_same_string"
            field_final[pred_name] = entry
        final[field] = field_final
        diagnostic[field] = field_diag
    return final, diagnostic


def _field_sets(record: dict[str, Any]) -> dict[str, set[str]]:
    """Per-field value sets of one record (gold or prediction)."""
    out: dict[str, set[str]] = {}
    taxa = record.get("taxa")
    if taxa and isinstance(taxa, list):
        for field in ("scientific_name", "german_name"):
            out[field] = {
                str(t.get(field)).strip()
                for t in taxa
                if isinstance(t, dict) and t.get(field) and str(t.get(field)).strip()
            }
    return out


def apply_n5(
    predictions: dict[str, dict[str, Any]],
    name_map: dict[str, dict[str, dict[str, Any]]],
    gold_records: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Rewrites prediction records through the N5 map and logs every change.

    Each ledger entry records field, before/after values, and the outcome
    class against the same paper's gold set (won/lost/neutral), mirroring the
    difflib experiment so the two normalizers stay directly comparable.
    """
    rewritten: dict[str, dict[str, Any]] = {}
    ledger: list[dict[str, Any]] = []
    for zid, record in predictions.items():
        taxa = record.get("taxa")
        if not taxa or not isinstance(taxa, list):
            rewritten[zid] = record
            continue
        gold_sets = _field_sets(gold_records.get(zid, {}))
        pred_sets_before = _field_sets(record)
        new_record = copy.deepcopy(record)
        changed = False
        new_taxa = []
        for taxon in taxa:
            if not isinstance(taxon, dict):
                new_taxa.append(taxon)
                continue
            new_taxon = dict(taxon)
            for field in ("scientific_name", "german_name"):
                raw = new_taxon.get(field)
                if raw is None or not str(raw).strip():
                    continue
                before = str(raw).strip()
                entry = name_map[field].get(before)
                if entry is None or entry["decision"] != "replaced":
                    continue
                after = entry["best_glossary_name"]
                new_taxon[field] = after
                changed = True
                was_tp = before in gold_sets.get(field, set())
                now_tp = after in gold_sets.get(field, set())
                outcome = (
                    "fp_to_tp_won" if not was_tp and now_tp
                    else "tp_to_fp_lost" if was_tp and not now_tp
                    else "tp_to_tp_neutral" if was_tp and now_tp
                    else "fp_to_fp_neutral"
                )
                ledger.append(
                    {
                        "zotitem_id": zid,
                        "field": field,
                        "before": before,
                        "after": after,
                        "cosine": entry["cosine"],
                        "outcome": outcome,
                        "deduped_into_existing_pred": outcome == "fp_to_tp_won"
                        and after in pred_sets_before.get(field, set()),
                    }
                )
            new_taxa.append(new_taxon)
        if changed:
            new_record["taxa"] = new_taxa
        rewritten[zid] = new_record
    return rewritten, ledger


def evaluate_stage(
    title: str,
    predictions: dict[str, dict[str, Any]],
    gold_records: dict[str, dict[str, Any]],
    dev_ids: set[str],
) -> dict[str, Any]:
    """Official evaluator on one stage, condensed to the two name fields."""
    full = evaluate_predictions(gold_records, predictions, filter_ids=dev_ids)
    condensed: dict[str, Any] = {"stage": title}
    for path in TARGET_FIELD_PATHS:
        m = full["fields"][path]
        prefix = "sci" if path.endswith("scientific_name") else "ger"
        condensed[f"{prefix}_f1"] = m["f1"]
        condensed[f"{prefix}_precision"] = m["precision"]
        condensed[f"{prefix}_recall"] = m["recall"]
        condensed[f"{prefix}_tp"] = m["tp"]
        condensed[f"{prefix}_fp"] = m["fp"]
        condensed[f"{prefix}_fn"] = m["fn"]
    return condensed


def rewrite_with_threshold(
    predictions: dict[str, dict[str, Any]],
    diagnostic_map: dict[str, dict[str, dict[str, Any]]],
    gold_records: dict[str, dict[str, Any]],
    threshold: float,
    dev_ids: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Applies the map at an arbitrary threshold (diagnostic sweep helper)."""
    swept_map = {
        field: {
            name: {
                **entry,
                "decision": (
                    "skipped_already_canonical" if entry["already_canonical"]
                    else "skipped_ambiguous_tie" if not entry["unique_max"]
                    else "replaced" if entry["cosine"] >= threshold
                    and normalize(entry["best_glossary_name"]) != normalize(name)
                    else "kept"
                ),
            }
            for name, entry in per_field.items()
        }
        for field, per_field in diagnostic_map.items()
    }
    rewritten, ledger = apply_n5(predictions, swept_map, gold_records)
    return evaluate_stage(f"threshold_{threshold:.2f}", rewritten, gold_records, dev_ids), ledger


def run_apply(args: argparse.Namespace) -> None:
    """Applies the embedding-guided normalization and rescores everything."""
    started = time.time()
    embeddings = load_embeddings(args.embeddings)
    name_map, diagnostic_map = build_name_map(embeddings, COSINE_THRESHOLD)

    predictions = {}
    with open(args.ds_predictions, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                predictions[obj["zotitem_ptr_id"]] = obj

    dev_ids = {l.strip() for l in args.dev_ids.read_text(encoding="utf-8").splitlines() if l.strip()}
    gold_records = {}
    with open(args.gold, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                if obj["zotitem_ptr_id"] in dev_ids:
                    gold_records[obj["zotitem_ptr_id"]] = obj
    print(f"[apply] gold records for {len(gold_records)} of {len(dev_ids)} dev papers")

    # Stage metrics: original baseline + N5 at the a-priori 0.90 threshold.
    metrics: dict[str, Any] = {}
    metrics["original"] = evaluate_stage("original", predictions, gold_records, dev_ids)
    n5_preds, ledger = apply_n5(predictions, name_map, gold_records)
    metrics["e5_090"] = evaluate_stage("e5 (cosine >= 0.90)", n5_preds, gold_records, dev_ids)

    # German-only variant: N5 changes on german_name, scientific_name untouched.
    # Kept because several sci swaps cross GENUS boundaries at cos 0.90-0.93
    # (e.g. 'Galium tricornutum' -> 'Galium uliginosum'). Observational variant,
    # clearly labeled — the spec verdict stays with the both-fields stage.
    ger_only_map = {
        "german_name": name_map["german_name"],
        "scientific_name": {
            name: {**entry, "decision": "kept"} for name, entry in name_map["scientific_name"].items()
        },
    }
    ger_only_preds, _ = apply_n5(predictions, ger_only_map, gold_records)
    metrics["e5_090_german_only"] = evaluate_stage(
        "e5 @ 0.90 (german only)", ger_only_preds, gold_records, dev_ids
    )

    # Diagnostic sweep — explicitly dev-optimistic, never used for the verdict.
    sweep: dict[str, Any] = {}
    for t in DIAGNOSTIC_THRESHOLDS:
        sweep[f"{t:.2f}"], _ = rewrite_with_threshold(
            predictions, diagnostic_map, gold_records, t, dev_ids
        )

    # ---------------- ASCII report -------------------------------------------
    base = metrics["original"]
    n5 = metrics["e5_090"]
    n_changes = len(ledger)
    won = sum(1 for e in ledger if e["outcome"] == "fp_to_tp_won")
    lost = sum(1 for e in ledger if e["outcome"] == "tp_to_fp_lost")
    deduped = sum(1 for e in ledger if e.get("deduped_into_existing_pred"))
    lines = [
        "=" * 96,
        " E5 EMBEDDING-GUIDED NAME NORMALIZER (N5) — DeepSeek-biknn stack",
        "=" * 96,
        f" Model: {DEFAULT_MODEL} | a-priori cosine threshold {COSINE_THRESHOLD}",
        f" Baselines: sci 0.3553 / ger 0.3350 (DS) | difflib-N2 reference: ger +0.0100",
        "",
        f" {'Stage':<22} | {'sci F1':>7} | {'d sci':>7} | {'ger F1':>7} | {'d ger':>7} | "
        f"{'ger P':>7} | {'ger R':>7}",
        "-" * 96,
    ]
    for stage_key, title in (
        ("original", "original"),
        ("e5_090", "e5 @ 0.90 (both)"),
        ("e5_090_german_only", "e5 @ 0.90 (ger only)"),
    ):
        m = metrics[stage_key]
        lines.append(
            f" {title:<22} | {m['sci_f1']:>7.4f} | {m['sci_f1'] - base['sci_f1']:>+7.4f} "
            f"| {m['ger_f1']:>7.4f} | {m['ger_f1'] - base['ger_f1']:>+7.4f} "
            f"| {m['ger_precision']:>7.4f} | {m['ger_recall']:>7.4f}"
        )
    lines.append("-" * 96)
    lines.append(f" Changes at 0.90: {n_changes} applied | won {won} | lost {lost} | deduped {deduped}")
    lines.append(" Change ledger:")
    for e in ledger:
        lines.append(
            f"   [{e['field']}] {e['before']!r} -> {e['after']!r} cos {e['cosine']:.3f} "
            f"outcome={e['outcome']} paper={e['zotitem_id']}"
        )
    lines.append("-" * 96)
    lines.append(" DIAGNOSTIC threshold sweep (dev-optimistic, NOT used for the verdict):")
    for t, m in sweep.items():
        lines.append(
            f"   thr {t}: sci {m['sci_f1']:.4f} ({m['sci_f1'] - base['sci_f1']:+.4f}) | "
            f"ger {m['ger_f1']:.4f} ({m['ger_f1'] - base['ger_f1']:+.4f})"
        )

    beats_n2 = n5["ger_f1"] > 0.3450
    target_reached = n5["ger_f1"] > 0.355
    ger_only = metrics["e5_090_german_only"]
    verdict = (
        f"VERDICT: N5 ger F1 {n5['ger_f1']:.4f} ({n5['ger_f1'] - base['ger_f1']:+.4f} vs DS baseline "
        f"{base['ger_f1']:.4f}; sci {n5['sci_f1']:.4f} ({n5['sci_f1'] - base['sci_f1']:+.4f})) -> "
        f"{'BEATS' if beats_n2 else 'DOES NOT BEAT'} difflib-N2 (+0.0100) and target ger > 0.355 "
        f"{'REACHED' if target_reached else 'NOT REACHED'}; "
        f"{won - lost} net TP wins ({won} won / {lost} lost / {deduped} deduped) across {n_changes} changes. "
        f"Observation: german-only application keeps sci at baseline "
        f"({ger_only['sci_f1']:.4f}) while keeping the full ger gain ({ger_only['ger_f1']:.4f}) — "
        f"the sci cost comes from within-genus species swaps at cos 0.90-0.93; queue a per-field "
        f"threshold OFAT (dev-optimistic if chosen from this sweep)."
    )
    lines.append(verdict)
    report = "\n".join(lines) + "\n"
    print(report)

    # ---------------- Persist artifacts ---------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment": "name_normalizer_e5",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": DEFAULT_MODEL,
        "cosine_threshold_apriori": COSINE_THRESHOLD,
        "inputs": {
            "ds_predictions": str(args.ds_predictions),
            "embeddings": str(args.embeddings),
            "train": str(args.train),
            "gold": str(args.gold),
            "dev_ids": str(args.dev_ids),
        },
        "glossary_sizes": {
            field: len(embeddings[field]["glossary_names"]) for field in ("german_name", "scientific_name")
        },
        "pred_name_sizes": {
            field: len(embeddings[field]["pred_names"]) for field in ("german_name", "scientific_name")
        },
        "metrics": metrics,
        "diagnostic_threshold_sweep": {
            "warning": "DEV-OPTIMISTIC diagnostic only; the a-priori 0.90 threshold decides the verdict.",
            "sweep": sweep,
        },
        "ledger": ledger,
        "verdict": verdict,
        "runtime_seconds": round(time.time() - started, 2),
    }
    (args.output_dir / "name_normalizer_e5_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "name_normalizer_e5_report.txt").write_text(report, encoding="utf-8")
    # Full audit table: every unique pred name with its nearest neighbor + decision.
    (args.output_dir / "name_map.json").write_text(
        json.dumps(name_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Rewritten predictions (e5 @ 0.90) for reuse in pipeline experiments.
    with open(args.output_dir / "n5_predictions.jsonl", "w", encoding="utf-8") as fh:
        for zid in sorted(n5_preds.keys()):
            fh.write(json.dumps(n5_preds[zid], ensure_ascii=False) + "\n")
    with open(args.output_dir / "n5_german_only_predictions.jsonl", "w", encoding="utf-8") as fh:
        for zid in sorted(ger_only_preds.keys()):
            fh.write(json.dumps(ger_only_preds[zid], ensure_ascii=False) + "\n")
    print(f"[apply] artifacts written to {args.output_dir} ({round(time.time() - started, 1)}s)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="E5 embedding-guided taxa name normalizer (offline post-processing)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_embed = sub.add_parser("embed", help="Embed glossary + prediction names (GPU or CPU).")
    p_embed.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    p_embed.add_argument("--ds-predictions", type=Path, default=DEFAULT_DS_PREDICTIONS)
    p_embed.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p_embed.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    p_apply = sub.add_parser("apply", help="Apply cosine matching + rescore (CPU, seconds).")
    p_apply.add_argument("--embeddings", type=Path, default=DEFAULT_OUTPUT_DIR / "e5_embeddings.npz")
    p_apply.add_argument("--ds-predictions", type=Path, default=DEFAULT_DS_PREDICTIONS)
    p_apply.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    p_apply.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    p_apply.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS)
    p_apply.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    args = parser.parse_args()
    if args.command == "embed":
        run_embed(args)
    else:
        run_apply(args)


if __name__ == "__main__":
    main()
