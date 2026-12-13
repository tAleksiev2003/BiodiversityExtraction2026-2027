#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Track B — 100% Local Zero-Shot Taxa NER (`GLiNER-multilingual` 278M)
========================================================================================
- Purpose:
    Explores how far a 100% local, zero-cloud-API 278M transformer (`urchade/gliner_multi-v2.1`)
    can extract open-vocabulary `taxa.scientific_name` & `taxa.german_name` (and infer
    `taxa.species_group` via Train-908 pure taxon->group map) across all 100 Dev PDFs.
- Compute:
    Runs locally on Apple Silicon MPS / CUDA / CPU (~1-2 min for 100 papers, 0 API calls).
- Usage:
    python3 -u scripts/local_gliner_taxa_scanner.py --max-chars 12000 --threshold 0.45
========================================================================================
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, extract_field_set, load_jsonl_by_id


def load_clean_text(zid: str, rec: dict, max_chars: int) -> str:
    hdr = f"{rec.get('bibtex_title') or ''}. {rec.get('bibtex_abstractNote') or ''}\n"
    for p in (
        REPO_ROOT / f"data/parsed_text/marker_dev/{zid}.md",
        REPO_ROOT / f"data/parsed_text/dev/{zid}_p2.txt",
        REPO_ROOT / f"data/parsed_text/dev_full/{zid}_full.txt",
    ):
        if p.exists():
            t = p.read_text(encoding="utf-8", errors="ignore").strip()
            if len(t) >= 500:
                return (hdr + t)[:max_chars]
    return hdr[:max_chars]


def build_pure_taxon_group_map(train_gold: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Builds 100%-pure Train-908 name->species_group maps (scientific & German)."""
    sci_cnt: dict[str, Counter] = defaultdict(Counter)
    ger_cnt: dict[str, Counter] = defaultdict(Counter)
    for rec in train_gold.values():
        for t in rec.get("taxa") or []:
            grp = t.get("species_group")
            if not grp:
                continue
            s = str(t.get("scientific_name") or "").strip().lower()
            g = str(t.get("german_name") or "").strip().lower()
            if s and s != "-":
                sci_cnt[s][grp] += 1
            if g:
                ger_cnt[g][grp] += 1
    sci_map = {k: c.most_common(1)[0][0] for k, c in sci_cnt.items() if len(c) == 1}
    ger_map = {k: c.most_common(1)[0][0] for k, c in ger_cnt.items() if len(c) == 1}
    return sci_map, ger_map


def is_likely_scientific(name: str) -> bool:
    """Heuristic: binomial Latin name (e.g. 'Fucus vesiculosus', 'Quercus spp.') or Latinate genus."""
    toks = name.strip().split()
    if not toks or len(toks) > 3:
        return False
    if len(toks) >= 2 and toks[0][0].isupper() and toks[1][0].islower() and toks[0].isalpha():
        return True
    if name.endswith(("idae", "aceae", "ales", "ptera", "poda", "phyta", "mycota", "spp.", "sp.")):
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="100% Local GLiNER-multilingual Taxa Scanner.")
    parser.add_argument("--model", default="urchade/gliner_multi-v2.1")
    parser.add_argument("--max-chars", type=int, default=10000)
    parser.add_argument("--chunk-chars", type=int, default=1600)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--out-jsonl", default="/tmp/gliner_dev100_taxa.jsonl")
    args = parser.parse_args()

    import torch
    from gliner import GLiNER

    t0 = time.time()
    device = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model} on device={device}...", flush=True)
    model = GLiNER.from_pretrained(args.model)
    try:
        model = model.to(device)
    except Exception:
        device = "cpu"
        model = model.to("cpu")
    print(f"Loaded in {time.time() - t0:.1f}s (device={device})", flush=True)

    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_set = set(dev_ids)
    sci_map, ger_map = build_pure_taxon_group_map(train_gold)

    labels = ["scientific species name", "common animal or plant name"]
    preds = {}
    t_inf = time.time()
    for idx, z in enumerate(dev_ids, 1):
        txt = load_clean_text(z, dev_gold[z], args.max_chars)
        chunks = [txt[i : i + args.chunk_chars] for i in range(0, len(txt), args.chunk_chars)]
        sci_hits: Counter[str] = Counter()
        ger_hits: Counter[str] = Counter()
        for ch in chunks:
            if len(ch.strip()) < 30:
                continue
            ents = model.predict_entities(ch, labels, threshold=args.threshold)
            for e in ents:
                val = " ".join(e["text"].strip().split())
                if len(val) < 3 or len(val) > 60:
                    continue
                if e["label"] == "scientific species name" or is_likely_scientific(val):
                    sci_hits[val] += 1
                else:
                    ger_hits[val] += 1

        taxa = []
        # Keep top candidates (seen >=2 times or high-salience top-5)
        for name, cnt in sci_hits.most_common(12):
            grp = sci_map.get(name.lower())
            taxa.append({"species_group": grp, "scientific_name": name, "german_name": None, "collective_term": False})
        for name, cnt in ger_hits.most_common(12):
            grp = ger_map.get(name.lower())
            taxa.append({"species_group": grp, "scientific_name": None, "german_name": name, "collective_term": False})

        preds[z] = {
            "zotitem_ptr_id": z,
            "habitat": [],
            "biodiversity_level": [],
            "biodiversity_variable": [],
            "ecosystem_type": [],
            "ecosystem_service": [],
            "taxa": taxa,
        }
        if idx % 20 == 0 or idx == len(dev_ids):
            print(f"  [{idx:3d}/{len(dev_ids)}] elapsed={time.time()-t_inf:.1f}s", flush=True)

    with open(args.out_jsonl, "w", encoding="utf-8") as fh:
        for z in dev_ids:
            fh.write(json.dumps(preds[z], ensure_ascii=False) + "\n")

    # Evaluate raw recall/precision/F1 on Dev-100!
    m = evaluate_predictions(dev_gold, preds, filter_ids=dev_set)
    print(f"\n=== GLiNER-multilingual (278M, 0 Cloud API calls) in {time.time()-t_inf:.1f}s ===")
    for f in ("taxa.species_group", "taxa.scientific_name", "taxa.german_name"):
        fl = m["fields"][f]
        print(f"  {f:24s} | F1={fl['f1']:.4f} | P={fl['precision']:.3f} | R={fl['recall']:.3f} | TP={fl['tp']:3d} FP={fl['fp']:3d} FN={fl['fn']:3d}")


if __name__ == "__main__":
    main()
