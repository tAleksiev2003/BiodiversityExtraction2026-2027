#!/usr/bin/env python3
"""
BERTScore evaluation for the free-text-like field `taxa.german_name`.

`taxa.german_name` is a German free-text-ish label (e.g. "Rotwild" vs
"Rothirsch" would be 0 under exact match), so we reuse the same procedure as
`scripts/bertscore_biodiversity_variable.py`: BERTScore (contextual-embedding
token F1, multilingual model) with per-paper greedy best-match pairing — each
gold label is paired with its best-scoring prediction from the same paper;
papers with gold labels but empty predictions contribute 0.

Run on lenlenovo from the repo root:
    .venv/bin/python scripts/bertscore_german_name.py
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
    "Our DS": "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_predictions.jsonl",
    "Minh DS": "/home/lennard/Home/minhanh_repro/runs/20261125-180748_full_text_dev/predictions.jsonl",
}


def load_jsonl_by_key(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            out[o.get("zotitem_ptr_id") or o.get("id")] = o
    return out


def german_names(obj: dict) -> list:
    """Extract all non-empty german_name strings from a paper's taxa list."""
    return [str(t["german_name"]) for t in (obj.get("taxa") or []) if t.get("german_name")]


def main() -> None:
    ids = [l.strip() for l in DEV_IDS.read_text().splitlines() if l.strip()]
    gold_raw = load_jsonl_by_key(GOLD)
    gold = {z: german_names(gold_raw.get(z, {})) for z in ids}
    gold_papers = [z for z in ids if gold[z]]
    print(f"gold taxa.german_name: {len(gold_papers)}/100 papers, "
          f"{sum(len(gold[z]) for z in gold_papers)} labels")

    results = {}
    for name, path in SYSTEMS.items():
        preds = load_jsonl_by_key(Path(path))
        cands, refs = [], []  # flat (candidate, reference) pairs, built in paper order
        paper_means = []
        for z in gold_papers:
            g_items = gold[z]
            p_items = german_names(preds.get(z, {}))
            if not p_items:
                paper_means.append(0.0)
                continue
            for ref in g_items:
                cands.extend(p_items)
                refs.extend([ref] * len(p_items))
            # store refs/cands and resolve means after one batched score call
            paper_means.append((g_items, p_items))
        if not cands:
            # No predicted items at all: every gold paper contributes 0.0.
            results[name] = {"mean_f1": 0.0, "n_papers": len(gold_papers), "per_paper": {}}
            print(f"{name:22s} emits no german_name -> BERTScore n/a (0.0)")
            continue
        # one big batched BERTScore call over all candidate/ref pairs
        P, R, F1 = bert_score(cands, refs, model_type=MODEL, verbose=False,
                              device="cpu", batch_size=64)
        f1 = F1.tolist()
        # resolve per-paper means: pairs were appended per gold item, so a
        # running offset walks through the flat score list in the same order
        resolved, per_paper, idx = [], {}, 0
        for z, pm in zip(gold_papers, paper_means):
            if isinstance(pm, float):
                resolved.append(pm)
                per_paper[z] = 0.0
                continue
            g_items, p_items = pm
            scores = []
            for _ in g_items:
                best = max(f1[idx:idx + len(p_items)])
                scores.append(best)
                idx += len(p_items)
            paper_mean = sum(scores) / max(len(scores), 1)
            resolved.append(paper_mean)
            per_paper[z] = round(paper_mean, 4)
        mean_f1 = sum(resolved) / max(len(resolved), 1)
        results[name] = {"mean_f1": round(mean_f1, 4), "n_papers": len(resolved),
                         "per_paper": per_paper}
        print(f"{name:22s} mean BERTScore-F1 {mean_f1:.4f} (over {len(resolved)} gold papers)")

    out = Path("outputs/bertscore_german_name")
    out.mkdir(parents=True, exist_ok=True)
    (out / "bertscore_gn.json").write_text(json.dumps(results, indent=2))
    print("written:", out / "bertscore_gn.json")


if __name__ == "__main__":
    main()
