#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Inverted Neuro-Symbolic Binary Verifier over C1 e5-base Encoders
========================================================================================
- Concept & Goal:
    Tests the "inverted roles" hypothesis for weak LLMs (e.g., Llama-3.1-8B, which
    scores only 0.3671 C1 as a free 9-field generator):
      1. Our 4 fine-tuned 278M `multilingual-e5-base` C1 encoders (0 API calls,
         C1 = 0.6204 standalone) score every allowed C1 label per paper.
      2. High-confidence positives (`p >= thr + margin`) are kept directly;
         high-confidence negatives (`p < thr - margin`) are rejected directly.
      3. ONLY uncertain borderline candidates (`thr - margin <= p < thr + margin`)
         are handed to the weak LLM in ONE compact binary YES/NO verification call
         per paper (0 calls if a paper has no borderline candidates!).

- Why This Helps Weak LLMs:
    Reduces cognitive load from 120-class multi-field structured JSON generation to
    a small numbered list of binary YES/NO checks backed by short text quotes.
    Any parse error or missing ID safely falls back to the encoder's own OOF
    threshold decision (`p >= thr`), guaranteeing bounded downside.

- Usage (on lenlenovo):
    .venv/bin/python -u scripts/weak_llm_verifier_pipeline.py \
        --provider saia --model meta-llama-3.1-8b-instruct --rpm 20 --margin 0.15
========================================================================================
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id, print_report, save_reproducible_run
from src.models.architectures.llm_rag_sections import (
    apply_eco_type_land_rule,
    build_sparse_level_doctypes,
    extract_auto_routed_sections,
)
from src.models.architectures.llm_sections_pipeline import RobustOpenAICompatClient
from src.models.architectures.llm_zeroshot_guidelines import extract_json_block

SEED = 42
HABITAT_LABELS = [
    "Agrar- und Offenland",
    "Binnengewässer und Auen",
    "Boden",
    "Küsten und Küstengewässer",
    "Urbane Räume",
    "Wald",
]

SYSTEM_PROMPT = (
    "You are a precise biodiversity literature verifier. Given a document excerpt and a "
    "short numbered list of candidate labels proposed by a classifier, decide YES (true) "
    "or NO (false) for each candidate: true ONLY if THIS document mainly studies or examines "
    "that candidate (ignore passing background mentions or citations). Return ONE JSON object only."
)


def _load_encoder_bundle(dev_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Loads dev probability matrices and Train-OOF thresholds for all 4 C1 encoders."""
    hab_dir = REPO_ROOT / "outputs/habitat_detectors/hab_v3d_e5_base_wu_5ep"
    hab_npz = np.load(hab_dir / "hab_v3d_e5_base_wu_5ep_dev_scores.npz", allow_pickle=True)
    hab_meta = json.loads((hab_dir / "hab_v3d_e5_base_wu_5ep_metrics.json").read_text(encoding="utf-8"))
    hab_thr = np.array([float(hab_meta["thresholds"][l]) for l in HABITAT_LABELS], dtype=np.float32)

    bundle: dict[str, dict[str, Any]] = {
        "habitat": {
            "scores": hab_npz["dev_scores"].astype(np.float32),
            "labels": list(HABITAT_LABELS),
            "thresholds": hab_thr,
            "term_to_cat": {},
        }
    }

    enc_specs = [
        ("biodiversity_level", "c1_biodiversity_level_e5_base_firstpages_5ep", 0.0),
        ("ecosystem_type", "c1_ecosystem_type_e5_base_grobid_5ep", 0.05),
        ("species_group", "c1_species_group_e5_base_grobid_5ep", 0.05),
    ]
    for field, mid, shift in enc_specs:
        d = REPO_ROOT / "outputs/c1_encoders" / mid
        npz = np.load(d / f"{mid}_dev_scores.npz", allow_pickle=True)
        run_info = json.loads((d / f"{mid}_run_info.json").read_text(encoding="utf-8"))
        # Verify dev_ids alignment
        saved_ids = list(npz["dev_ids"])
        if saved_ids != dev_ids:
            id_to_row = {z: i for i, z in enumerate(saved_ids)}
            scores = np.stack([npz["dev_scores"][id_to_row[z]] for z in dev_ids], axis=0).astype(np.float32)
        else:
            scores = npz["dev_scores"].astype(np.float32)
        thrs = np.clip(npz["thresholds"].astype(np.float32) + shift, 0.05, 0.95)
        bundle[field] = {
            "scores": scores,
            "labels": [str(x) for x in npz["labels"]],
            "thresholds": thrs,
            "term_to_cat": run_info.get("term_to_cat") or {},
        }
    return bundle


def _format_candidate_display(field: str, raw_label: str) -> str:
    if field == "ecosystem_type":
        if raw_label.startswith("CAT::"):
            return f"ecosystem_type.category = {raw_label[5:]}"
        if raw_label.startswith("TERM::"):
            return f"ecosystem_type.term = {raw_label[6:]}"
    return f"{field} = {raw_label}"


def _build_record_from_decisions(
    zid: str,
    rec_meta: dict[str, Any],
    decisions: dict[tuple[str, str], bool],
    bundle: dict[str, dict[str, Any]],
    sparse_level_doctypes: set[str],
) -> dict[str, Any]:
    """Reconstructs a valid BiodiversityExtraction JSON record + applies ectl & R2d."""
    hab = [l for l in bundle["habitat"]["labels"] if decisions.get(("habitat", l), False)]
    lvl = [l for l in bundle["biodiversity_level"]["labels"] if decisions.get(("biodiversity_level", l), False)]
    bt = str(rec_meta.get("bibtex_type") or "").strip().lower()
    if bt in sparse_level_doctypes:
        lvl = []

    term_to_cat = bundle["ecosystem_type"]["term_to_cat"]
    eco_active = [l for l in bundle["ecosystem_type"]["labels"] if decisions.get(("ecosystem_type", l), False)]
    cats = {x[5:] for x in eco_active if x.startswith("CAT::")}
    terms = [x[6:] for x in eco_active if x.startswith("TERM::")]
    eco_entries: list[dict[str, Any]] = []
    used_cats: set[str] = set()
    for t in terms:
        c = term_to_cat.get(t)
        eco_entries.append({"category": c, "term": t})
        if c:
            used_cats.add(c)
    for c in sorted(cats - used_cats):
        eco_entries.append({"category": c, "term": None})

    spg = [l for l in bundle["species_group"]["labels"] if decisions.get(("species_group", l), False)]
    taxa = [
        {"species_group": sg, "scientific_name": None, "german_name": None, "collective_term": False}
        for sg in spg
    ]

    pred = {
        "zotitem_ptr_id": zid,
        "habitat": hab,
        "biodiversity_level": lvl,
        "ecosystem_type": eco_entries,
        "taxa": taxa,
        "ecosystem_service": [],
    }
    apply_eco_type_land_rule(pred)
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Weak-LLM binary verifier over C1 e5-base encoder candidates.")
    parser.add_argument("--provider", choices=["saia", "hu"], default="saia")
    parser.add_argument("--model", default="meta-llama-3.1-8b-instruct")
    parser.add_argument("--margin", type=float, default=0.15, help="Uncertainty band half-width around OOF threshold")
    parser.add_argument("--max-cands", type=int, default=12, help="Max uncertain candidates verified per paper")
    parser.add_argument("--budget-chars", type=int, default=12000)
    parser.add_argument("--rpm", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [
        l.strip()
        for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if args.limit:
        dev_ids = dev_ids[: args.limit]
    dev_set = set(dev_ids)

    sparse_bt = build_sparse_level_doctypes(train_gold, min_count=10, min_empty_rate=0.80)
    bundle = _load_encoder_bundle(
        [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    )

    model_slug = args.model.replace("/", "_").replace(":", "_")
    m_tag = f"m{int(round(args.margin * 100)):02d}"
    run_id = f"c1_enc_verifier_{args.provider}_{model_slug}_{m_tag}"
    out_dir = REPO_ROOT / "outputs/architectures" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_dir / f"{run_id}_checkpoint.jsonl"

    verified_preds: dict[str, dict[str, Any]] = {}
    if ckpt_file.exists():
        for line in ckpt_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                verified_preds[obj["zotitem_ptr_id"]] = obj

    base_preds: dict[str, dict[str, Any]] = {}
    client = None if args.dry_run else RobustOpenAICompatClient(args.provider, args.model, 0.0, args.rpm)
    pdf_dir = REPO_ROOT / "data/raw_pdfs/dev"

    total_calls = 0
    total_flipped = 0
    all_dev_ids_full = [
        l.strip()
        for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    id_to_idx = {z: i for i, z in enumerate(all_dev_ids_full)}

    print(f"=== Starting {run_id} | Papers: {len(dev_ids)} (resumed: {len(verified_preds)}) | margin={args.margin} ===", flush=True)

    for idx_i, zid in enumerate(dev_ids, 1):
        row = id_to_idx[zid]
        rec = dev_gold[zid]
        base_dec: dict[tuple[str, str], bool] = {}
        uncertain: list[tuple[float, str, str, float, float]] = []

        for field, info in bundle.items():
            scores_row = info["scores"][row]
            thrs = info["thresholds"]
            for j, lbl in enumerate(info["labels"]):
                p = float(scores_row[j])
                thr = float(thrs[j])
                base_dec[(field, lbl)] = p >= thr
                if abs(p - thr) <= args.margin:
                    uncertain.append((abs(p - thr), field, lbl, p, thr))

        base_preds[zid] = _build_record_from_decisions(zid, rec, base_dec, bundle, sparse_bt)
        if zid in verified_preds:
            continue

        uncertain.sort(key=lambda x: x[0])
        uncertain = uncertain[: args.max_cands]
        final_dec = dict(base_dec)

        if uncertain and not args.dry_run:
            sections = extract_auto_routed_sections(zid, rec, pdf_dir, "http://127.0.0.1:8070")
            budget_per_sec = max(2000, args.budget_chars // max(1, len(sections)))
            doc_text = "\n\n".join(f"### {s['section_name']}\n{s['text'][:budget_per_sec]}" for s in sections)
            title = str(rec.get("bibtex_title") or "").strip()
            btype = str(rec.get("bibtex_type") or "unknown").strip()
            cand_lines = "\n".join(
                f"{cid}. {_format_candidate_display(fld, lbl)} (encoder_p={p:.2f}, thr={thr:.2f})"
                for cid, (_, fld, lbl, p, thr) in enumerate(uncertain, 1)
            )
            user_prompt = (
                f"Document: {title} (bibtex_type: {btype})\n\n"
                f"Uncertain candidate labels to verify (answer true ONLY if THIS document mainly studies/examines it; "
                f"false if absent, background mention, or wrong biotope/group):\n{cand_lines}\n\n"
                f"Document excerpt:\n<<<\n{doc_text}\n>>>\n\n"
                'Return ONE valid JSON object only:\n'
                '{"verdicts": [{"id": 1, "keep": true}, {"id": 2, "keep": false}]}'
            )
            raw_out = client.chat(SYSTEM_PROMPT, user_prompt)
            total_calls += 1
            parsed = extract_json_block(raw_out) or {}
            verdicts = parsed.get("verdicts") if isinstance(parsed, dict) else None
            if isinstance(verdicts, list):
                by_id = {}
                for item in verdicts:
                    if isinstance(item, dict) and isinstance(item.get("id"), int) and isinstance(item.get("keep"), bool):
                        by_id[item["id"]] = item["keep"]
                for cid, (_, fld, lbl, _, _) in enumerate(uncertain, 1):
                    if cid in by_id and by_id[cid] != final_dec[(fld, lbl)]:
                        final_dec[(fld, lbl)] = by_id[cid]
                        total_flipped += 1

        pred_rec = _build_record_from_decisions(zid, rec, final_dec, bundle, sparse_bt)
        verified_preds[zid] = pred_rec
        if not args.dry_run:
            with ckpt_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(pred_rec, ensure_ascii=False) + "\n")
        print(f"[{idx_i:>3}/{len(dev_ids)}] {zid} | uncertain={len(uncertain)} | cum_flips={total_flipped}", flush=True)

    m_base = evaluate_predictions(dev_gold, base_preds, filter_ids=dev_set)
    m_ver = evaluate_predictions(dev_gold, verified_preds, filter_ids=dev_set)
    print_report("Encoder Suite Baseline (before verification)", m_base)
    print_report(f"{run_id} (after {args.model} binary verification)", m_ver)
    print(f"Total API calls: {total_calls} | Total candidate decisions flipped: {total_flipped}", flush=True)

    if not args.dry_run:
        try:
            save_reproducible_run(
                model_id=run_id,
                model_title=f"Inverted Neuro-Symbolic Verifier (C1 e5-base Suite + {args.model} binary verifier)",
                category="architectures",
                predictions=verified_preds,
                metrics=m_ver,
                runtime_seconds=time.time() - t0,
                seed=SEED,
                config={
                    "provider": args.provider,
                    "model": args.model,
                    "margin": args.margin,
                    "max_cands": args.max_cands,
                    "total_calls": total_calls,
                    "total_flipped": total_flipped,
                    "base_c1": m_base["c1_macro_f1"],
                },
            )
        except Exception as exc:
            print(f"[warn] leaderboard refresh skipped: {exc}")


if __name__ == "__main__":
    main()
