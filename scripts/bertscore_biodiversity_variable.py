#!/usr/bin/env python3
"""
BERTScore evaluation for the unscored free-text field `biodiversity_variable`.

The shared task scores only the 9 C1/C2b fields, but the graders asked for
quality on the free-text field as well. Exact match is meaningless there
("Artenanzahl" vs gold "Artenzahl" would score 0), so we use BERTScore
(contextual-embedding token F1, multilingual model) with per-paper greedy
best-match pairing: each gold item is paired with its best-scoring prediction;
papers with gold but empty predictions contribute 0.

Run on lenlenovo from the repo root:
    .venv/bin/python scripts/bertscore_biodiversity_variable.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from bert_score import score as bert_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEV_IDS = Path("data/gold/dev_100_ids.txt")
GOLD = Path("data/gold/dev.jsonl")
MODEL = "bert-base-multilingual-cased"  # values are German with English strays

SYSTEMS = {
    "Minh DS": "/home/lennard/Home/minhanh_repro/runs/20261125-180748_full_text_dev/predictions.jsonl",
    "Minh Qwen": "/home/lennard/Home/minhanh_repro/runs/20261128-174532_full_text_dev_model_hu_reasoning/predictions.jsonl",
    "Vote-Merge": "outputs/architectures/llm_parallel_chunks/llm_parallel_chunks_predictions.jsonl",
    "Our DS (no field)": "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_predictions.jsonl",
}


def load_jsonl_by_key(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            out[o.get("zotitem_ptr_id") or o.get("id")] = o
    return out


def main() -> None:
    ids = [l.strip() for l in DEV_IDS.read_text().splitlines() if l.strip()]
    gold_raw = load_jsonl_by_key(GOLD)
    gold = {z: (gold_raw.get(z, {}).get("biodiversity_variable") or []) for z in ids}
    gold_papers = [z for z in ids if gold[z]]
    print(f"gold biodiversity_variable: {len(gold_papers)}/100 papers, "
          f"{sum(len(gold[z]) for z in gold_papers)} labels")

    results = {}
    for name, path in SYSTEMS.items():
        preds = load_jsonl_by_key(Path(path))
        cands, refs, pair_index = [], [], []  # greedy best-match pairs per (paper, gold item)
        paper_means = []
        for z in gold_papers:
            g_items = gold[z]
            p_items = [str(x) for x in (preds.get(z, {}).get("biodiversity_variable") or [])]
            if not p_items:
                paper_means.append(0.0)
                continue
            per_ref_scores = []
            for ref in g_items:
                cands.extend(p_items)
                refs.extend([ref] * len(p_items))
                pair_index.append((z, len(cands) - len(p_items), len(cands)))
                per_ref_scores.append(None)  # filled after scoring
            # store refs/cands and resolve means after one batched score call
            paper_means.append((g_items, p_items))
        if not cands:
            results[name] = {"mean_f1": 0.0, "n_papers": len(resolved_papers)}
            print(f"{name:22s} emits no biodiversity_variable -> BERTScore n/a (0.0)")
            continue
        # one big batched BERTScore call over all candidate/ref pairs
        P, R, F1 = bert_score(cands, refs, model_type=MODEL, verbose=False,
                              device="cpu", batch_size=64)
        f1 = F1.tolist()
        # resolve per-paper means using pair_index
        resolved_papers = sum(1 for pm in paper_means if not isinstance(pm, float))
        resolved = []
        idx = 0
        for pm in paper_means:
            if isinstance(pm, float):
                resolved.append(pm)
                continue
            g_items, p_items = pm
            scores = []
            for _ in g_items:
                best = max(f1[idx:idx + len(p_items)]) if p_items else 0.0
                scores.append(best)
                idx += len(p_items)
            resolved.append(sum(scores) / max(len(scores), 1))
        mean_f1 = sum(resolved) / max(len(resolved), 1)
        results[name] = {"mean_f1": round(mean_f1, 4), "n_papers": len(resolved)}
        print(f"{name:22s} mean BERTScore-F1 {mean_f1:.4f} (over {len(resolved)} gold papers)")

    out = Path("outputs/bertscore_biodiversity_variable")
    out.mkdir(parents=True, exist_ok=True)
    (out / "bertscore_bv.json").write_text(json.dumps(results, indent=2))
    print("written:", out / "bertscore_bv.json")


if __name__ == "__main__":
    main()
