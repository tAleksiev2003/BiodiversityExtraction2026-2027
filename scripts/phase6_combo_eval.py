#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Phase-6 Comprehensive Small-Model & Multi-Call Specialist Combos
========================================================================================
- Purpose:
    Evaluates all Phase-6 weak-LLM & ultra-small trained-model combinations cleanly on
    Dev-100 (0 extra API calls), with paired bootstrap 95% CIs vs. our baselines:
      1. Zero-LLM 118M `e5-small` vs 278M `e5-base` vs 0-Call OOF Meta-Stacker (`0.6452`)
      2. Llama-3.1-8B Multi-Call Specialists + 0-Call OOF Meta-Stacker (C1 preserved,
         open-vocabulary `sci/ger` names attached onto confirmed `species_group`s!)
      3. Qwen3.6-27B Multi-Call Specialists + 0-Call OOF Meta-Stacker
      4. Qwen3.6-27B `lvlsys2+post` + 0-Call OOF Meta-Stacker (`hab` + `eco` + `sp_group`)
      5. DeepSeek 4.1 `lvlsys2+post` + 0-Call OOF Meta-Stacker (`hab` + `eco_cat`)

- Usage (on lenlenovo):
    .venv/bin/python -u scripts/phase6_combo_eval.py --save-winners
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id, save_reproducible_run
from scripts.offline_error_fixes_experiment import paired_bootstrap_c1_delta

SEED = 42


def attach_open_taxa_names_preserving_groups(
    base_taxa: list[dict[str, Any]],
    donor_taxa: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserves base species_groups exactly (0 C1 drift!) while attaching donor sci/ger names."""
    base_groups = {str(t.get("species_group")) for t in (base_taxa or []) if t.get("species_group")}
    if not base_groups:
        return []
    out: list[dict[str, Any]] = []
    covered_groups: set[str] = set()
    for dt in donor_taxa or []:
        g = str(dt.get("species_group") or "")
        if g in base_groups:
            out.append(copy.deepcopy(dt))
            covered_groups.add(g)
    # Keep any base species_group not emitted by donor so C1 species_group is 100% preserved
    for g in sorted(base_groups - covered_groups):
        out.append({"species_group": g, "scientific_name": None, "german_name": None, "collective_term": False})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all Phase-6 small-model and multi-call specialist combos.")
    parser.add_argument("--save-winners", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    dev_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_set = set(dev_ids)

    # Load key base prediction sets
    e5_base = load_jsonl_by_id(
        REPO_ROOT / "outputs/architectures/c1_zero_llm_e5_base_suite_ectl_r2d/c1_zero_llm_e5_base_suite_ectl_r2d_predictions.jsonl"
    )
    oof_meta = load_jsonl_by_id(
        REPO_ROOT / "outputs/architectures/c1_zero_llm_multismall_oof_stacker/c1_zero_llm_multismall_oof_stacker_predictions.jsonl"
    )
    qwen_lvlsys2 = load_jsonl_by_id(
        REPO_ROOT / "outputs/architectures/llm_rag_sections_hu_hu-reasoning_lvlsys2_post_ecoe5/llm_rag_sections_hu_hu-reasoning_lvlsys2_post_ecoe5_predictions.jsonl"
    )
    ds_best = load_jsonl_by_id(
        REPO_ROOT / "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_ectl_tgm_habv3dpt_r2d/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_ectl_tgm_habv3dpt_r2d_predictions.jsonl"
    )
    s1_srv = load_jsonl_by_id(REPO_ROOT / "outputs/service_detectors/best_predictions.jsonl")

    # Load multi-call specialist checkpoints
    def _load_ckpt(tag: str, field: str) -> dict[str, Any]:
        p = REPO_ROOT / "outputs/specialists" / f"multicall_{tag}" / f"{field}_ckpt.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    llama_tag = "saia_meta-llama-3.1-8b-instruct"
    qwen_tag = "hu_hu-reasoning"
    l_taxa = _load_ckpt(llama_tag, "taxa")
    l_lvl = _load_ckpt(llama_tag, "level")
    l_eco = _load_ckpt(llama_tag, "eco_term")
    l_srv = _load_ckpt(llama_tag, "service")

    q_taxa = _load_ckpt(qwen_tag, "taxa")
    q_lvl = _load_ckpt(qwen_tag, "level")
    q_eco = _load_ckpt(qwen_tag, "eco_term")
    q_srv = _load_ckpt(qwen_tag, "service")

    # Build combos
    combos: list[tuple[str, str | None, dict[str, dict[str, Any]]]] = [
        ("0-LLM: e5-base Suite (Baseline)", None, e5_base),
        ("0-LLM: OOF Meta-Stacker (e5-base+TFIDF+kNN+bibtex+Lex)", None, oof_meta),
    ]

    # Combo 1: 0-LLM OOF Meta-Stacker + S1 Services (0 LLM calls, full C1+C2b!)
    c_0llm_s1 = copy.deepcopy(oof_meta)
    for z in dev_ids:
        if z in s1_srv:
            c_0llm_s1[z]["ecosystem_service"] = s1_srv[z].get("ecosystem_service") or []
    combos.append(("0-LLM: OOF Meta-Stacker + S1 Services (0 LLM calls)", None, c_0llm_s1))

    # Combo 2: Llama-8B (1 tiny Taxa call) + 0-LLM OOF Meta-Stacker (group-preserving!) + S1
    c_llama_gp = copy.deepcopy(oof_meta)
    for z in dev_ids:
        if z in l_taxa:
            c_llama_gp[z]["taxa"] = attach_open_taxa_names_preserving_groups(c_llama_gp[z].get("taxa") or [], l_taxa[z])
        if z in s1_srv:
            c_llama_gp[z]["ecosystem_service"] = s1_srv[z].get("ecosystem_service") or []
    combos.append(("Llama-8B (1-call Taxa names) + OOF Meta-Stacker + S1", "c1_oof_meta_plus_llama8b_taxa_names", c_llama_gp))

    # Combo 3: Qwen-27B Multi-Call Specialists on OOF Meta-Stacker
    if q_taxa:
        c_q_mc_taxa = copy.deepcopy(oof_meta)
        for z in dev_ids:
            if z in q_taxa:
                c_q_mc_taxa[z]["taxa"] = q_taxa[z]
            if z in q_srv:
                c_q_mc_taxa[z]["ecosystem_service"] = q_srv[z]
        combos.append(("Qwen-27B Multi-Call (taxa+srv) + OOF Meta-Stacker", "c1_oof_meta_plus_qwen27b_multicall", c_q_mc_taxa))

        # Also check Qwen-27B level specialist on OOF Meta-Stacker if finished
        if len(q_lvl) == len(dev_ids):
            c_q_mc_all = copy.deepcopy(c_q_mc_taxa)
            for z in dev_ids:
                c_q_mc_all[z]["biodiversity_level"] = q_lvl[z]
            combos.append(("Qwen-27B Multi-Call (taxa+lvl+srv) + OOF Meta-Stacker", None, c_q_mc_all))

        if len(q_eco) == len(dev_ids):
            c_q_mc_eco = copy.deepcopy(c_q_mc_taxa)
            for z in dev_ids:
                c_q_mc_eco[z]["ecosystem_type"] = q_eco[z]
            combos.append(("Qwen-27B Multi-Call (taxa+eco+srv) + OOF Meta-Stacker", None, c_q_mc_eco))

    # Combo 4: Qwen3.6-27B 1-Call (lvlsys2+post) + OOF Meta-Stacker (hab + eco_meta)
    c_qwen_oof = copy.deepcopy(qwen_lvlsys2)
    for z in dev_ids:
        c_qwen_oof[z]["habitat"] = oof_meta[z].get("habitat") or []
        c_qwen_oof[z]["ecosystem_type"] = oof_meta[z].get("ecosystem_type") or []
    combos.append(("Qwen-27B 1-Call (lvlsys2+post) + OOF Meta (hab+eco)", "qwen27b_lvlsys2_post_oofmeta_habeco", c_qwen_oof))

    # Combo 5: Qwen3.6-27B 1-Call (lvlsys2+post) + OOF Meta (hab+eco) + Qwen Multi-Call Taxa
    if q_taxa:
        c_qwen_oof_tx = copy.deepcopy(c_qwen_oof)
        for z in dev_ids:
            if z in q_taxa:
                c_qwen_oof_tx[z]["taxa"] = q_taxa[z]
        combos.append(("Qwen-27B (lvlsys2+MC-taxa) + OOF Meta (hab+eco)", None, c_qwen_oof_tx))

    # Combo 6: DeepSeek 4.1 1-Call Best (0.6590) + OOF Meta habitat (0.812)
    c_ds_oof_hab = copy.deepcopy(ds_best)
    for z in dev_ids:
        c_ds_oof_hab[z]["habitat"] = oof_meta[z].get("habitat") or []
    combos.append(("DS-4.1 Best (0.6590) + OOF Meta habitat (0.812)", "ds41_lvlsys2_post_oofmeta_hab", c_ds_oof_hab))

    print("=== PHASE-6 SMALL-MODEL & MULTI-CALL SPECIALIST COMBO MATRIX (DEV-100) ===", flush=True)
    header = f"{'Variant':56s} | {'C1':>6s} | {'Δvs0LLM':>7s} | {'Win%':>5s} | {'C1+C2b':>6s} | {'Micro':>6s} | {'Hab':>5s} {'Lvl':>5s} {'ECat':>5s} {'ETrm':>5s} {'SpG':>5s} {'Sci':>5s} {'Ger':>5s} {'SCat':>5s}"
    print(header)
    print("-" * len(header))

    m_ref = evaluate_predictions(dev_gold, e5_base, filter_ids=dev_set)
    ref_c1 = m_ref["c1_macro_f1"]

    for name, save_id, preds in combos:
        m = evaluate_predictions(dev_gold, preds, filter_ids=dev_set)
        f = m["fields"]
        c1, c2, mi = m["c1_macro_f1"], m["c2b_macro_f1"], m["micro_f1"]
        if preds is e5_base:
            d_s, w_s = "   —   ", "  —  "
        else:
            _, _, win = paired_bootstrap_c1_delta(dev_gold, e5_base, preds, dev_ids, n_boot=500)
            d_s = f"{c1 - ref_c1:+.4f}"
            w_s = f"{win * 100:4.1f}%"
        print(
            f"{name:56s} | {c1:6.4f} | {d_s} | {w_s} | {c2:6.4f} | {mi:6.4f} | "
            f"{f['habitat']['f1']:5.3f} {f['biodiversity_level']['f1']:5.3f} "
            f"{f['ecosystem_type.category']['f1']:5.3f} {f['ecosystem_type.term']['f1']:5.3f} "
            f"{f['taxa.species_group']['f1']:5.3f} {f['taxa.scientific_name']['f1']:5.3f} "
            f"{f['taxa.german_name']['f1']:5.3f} {f['ecosystem_service.category']['f1']:5.3f}",
            flush=True,
        )
        if args.save_winners and save_id:
            out_dir = save_reproducible_run(
                model_id=save_id,
                model_title=name,
                category="architectures",
                predictions=preds,
                metrics=m,
                runtime_seconds=round(time.time() - t0, 1),
                seed=SEED,
                config={"variant": name, "phase": "phase6_combos"},
            )
            print(f"    -> saved {out_dir}", flush=True)


if __name__ == "__main__":
    main()
