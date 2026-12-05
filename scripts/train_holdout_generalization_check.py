#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Leak-Free Generalization Check on 50 Unseen Train-Holdout Papers
========================================================================================
- Purpose:
    Addresses multiple-testing / Dev-100 selection bias by evaluating our winning
    1-call improvements (`--level-systematics-v2`, `ectl`, `A2b`, `R2d`) on 50
    randomly sampled training papers (seed=42) that were NEVER inspected during
    error analysis.

- Strict Zero-Leakage Protocol:
    1. Deterministic 50-paper holdout (`seed=42`) sampled from Train-908 papers
       that have cached PDFs / GROBID texts (written to `/tmp/train_holdout_50_ids.txt`,
       never committed to the repo).
    2. LLM inference runs via `llm_rag_sections.py --split train --knn-exclude-self`
       for both `DS_base` (`biknn`) and `DS_lvlsys2` (`biknn + --level-systematics-v2`).
    3. All post-processing maps (`A2b` taxon->group map, `R2d` >=80%-empty doctypes)
       are fit STRICTLY on the remaining 858 training papers (excluding all 50 holdout
       IDs!), then applied identically to both LLM runs alongside threshold-free `ectl`.
    4. Reports paired bootstrap 95% CIs on C1 Macro-F1 deltas over the 50 holdout papers.

- Usage (on lenlenovo):
    1. Generate IDs:
       .venv/bin/python scripts/train_holdout_generalization_check.py --prepare-ids /tmp/train_holdout_50_ids.txt
    2. Run DS_base & DS_lvlsys2 with `--split train --ids-file /tmp/train_holdout_50_ids.txt --knn-exclude-self`
    3. Evaluate leak-free:
       .venv/bin/python scripts/train_holdout_generalization_check.py --evaluate --ids-file /tmp/train_holdout_50_ids.txt
========================================================================================
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id
from scripts.offline_error_fixes_experiment import (
    apply_doctype_level_abstention,
    apply_ectl_all,
    apply_taxon_group_map,
    build_unambiguous_taxon_group_maps,
    derive_sparse_level_doctypes,
    paired_bootstrap_c1_delta,
)

SEED = 42
DEFAULT_BASE_PRED = (
    REPO_ROOT
    / "outputs/architectures"
    / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_tr"
    / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_tr_predictions.jsonl"
)
DEFAULT_LVL2_PRED = (
    REPO_ROOT
    / "outputs/architectures"
    / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_tr"
    / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_tr_predictions.jsonl"
)


def prepare_holdout_ids(out_path: Path, n: int = 50) -> list[str]:
    """Deterministically samples n train papers with available PDFs (stratified by article/non-article)."""
    train = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    pdf_dir = REPO_ROOT / "data/raw_pdfs/train"
    eligible = [z for z in sorted(train.keys()) if (pdf_dir / f"{z}.pdf").exists()]
    rng = random.Random(SEED)
    articles = [z for z in eligible if str(train[z].get("bibtex_type") or "").lower() == "article"]
    non_art = [z for z in eligible if str(train[z].get("bibtex_type") or "").lower() != "article"]
    # Keep natural-ish mix with enough non-articles (~30%) to test R2d & doctype behavior
    n_non = min(len(non_art), max(10, int(round(n * 0.30))))
    n_art = min(len(articles), n - n_non)
    chosen = sorted(rng.sample(articles, n_art) + rng.sample(non_art, n_non))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    print(f"Wrote {len(chosen)} holdout IDs ({n_art} article, {n_non} non-article) to {out_path}")
    return chosen


def evaluate_holdout(ids_file: Path, base_pred_path: Path, lvl2_pred_path: Path) -> None:
    """Evaluates raw and leak-free post-processed predictions on the 50 holdout papers."""
    train = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    holdout_ids = [l.strip() for l in ids_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    holdout_set = set(holdout_ids)

    # STRICT ZERO LEAKAGE: fit A2b and R2d on the remaining 858 train papers ONLY!
    fit_train = {z: r for z, r in train.items() if z not in holdout_set}
    sci_map, ger_map = build_unambiguous_taxon_group_maps(fit_train, min_papers=2)
    sparse_bt = derive_sparse_level_doctypes(fit_train, min_count=10, min_empty_rate=0.80)
    print(f"Leak-free fit on {len(fit_train)} train papers: A2b sci={len(sci_map)} ger={len(ger_map)} | R2d={sorted(sparse_bt)}")

    base_raw = load_jsonl_by_id(base_pred_path)
    lvl2_raw = load_jsonl_by_id(lvl2_pred_path)

    def apply_cpu_post(preds: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        p, _ = apply_ectl_all(preds)
        p, _ = apply_taxon_group_map(p, sci_map, ger_map)
        p, _ = apply_doctype_level_abstention(p, train, sparse_bt)
        return p

    base_post = apply_cpu_post(base_raw)
    lvl2_post = apply_cpu_post(lvl2_raw)

    variants = [
        ("DS_base RAW", base_raw),
        ("DS_base + CPU-Post (ectl+A2b+R2d)", base_post),
        ("DS_lvlsys2 RAW", lvl2_raw),
        ("DS_lvlsys2 + CPU-Post (ectl+A2b+R2d)", lvl2_post),
    ]

    m_ref = evaluate_predictions(train, base_raw, filter_ids=holdout_set)
    ref_c1 = m_ref["c1_macro_f1"]
    lines = [
        f"# Leak-Free Generalization Check (N={len(holdout_ids)} Unseen Train-Holdout Papers)",
        "",
        f"- **Fit split:** {len(fit_train)} remaining train papers (0 holdout overlap; `--knn-exclude-self`).",
        f"- **Derived rules:** `A2b` (`sci={len(sci_map)}`, `ger={len(ger_map)}`), `R2d={sorted(sparse_bt)}`, `ectl` (threshold-free).",
        "",
        "| Variant | C1 | Δ C1 vs DS_base RAW (95% Boot CI) | Win% | C1+C2b | Micro | Hab | Level | eco_cat | eco_term | sp_group |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, preds in variants:
        m = evaluate_predictions(train, preds, filter_ids=holdout_set)
        f = m["fields"]
        c1, c2, mi = m["c1_macro_f1"], m["c2b_macro_f1"], m["micro_f1"]
        if name == "DS_base RAW":
            ci_s, win_s = "—", "—"
        else:
            lo, hi, win = paired_bootstrap_c1_delta(train, base_raw, preds, holdout_ids)
            ci_s = f"{c1 - ref_c1:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            win_s = f"{win * 100:.1f}%"
        lines.append(
            f"| {name} | **{c1:.4f}** | {ci_s} | {win_s} | {c2:.4f} | {mi:.4f} | {f['habitat']['f1']:.3f} | {f['biodiversity_level']['f1']:.3f} | {f['ecosystem_type.category']['f1']:.3f} | {f['ecosystem_type.term']['f1']:.3f} | {f['taxa.species_group']['f1']:.3f} |"
        )

    out_dir = REPO_ROOT / "outputs/generalization_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "train_holdout_50.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved report to {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free generalization check on 50 unseen train papers.")
    parser.add_argument("--prepare-ids", default=None, help="Write 50 deterministic holdout IDs to this path")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate completed holdout runs leak-free")
    parser.add_argument("--ids-file", default="/tmp/train_holdout_50_ids.txt")
    parser.add_argument("--base-preds", default=str(DEFAULT_BASE_PRED))
    parser.add_argument("--lvl2-preds", default=str(DEFAULT_LVL2_PRED))
    args = parser.parse_args()

    if args.prepare_ids:
        prepare_holdout_ids(Path(args.prepare_ids))
    if args.evaluate:
        evaluate_holdout(Path(args.ids_file), Path(args.base_preds), Path(args.lvl2_preds))


if __name__ == "__main__":
    main()
