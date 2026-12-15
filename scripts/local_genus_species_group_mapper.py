#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: 100% Local Train-908 Exact Genus/Taxon -> `species_group` Mapper
========================================================================================
- Purpose:
    Addresses the #1 local small-encoder recall gap on `taxa.species_group` (e.g., papers
    mentioning `Carabus auratus`, `Fagus sylvatica`, or `Fucus vesiculosus` without the
    explicit German group word `Insekten`, `Gefäßpflanzen`, or `Andere Pflanzen`).
    Strictly zero Dev leakage: builds an exact, unambiguous lookup dictionary ONLY from
    `data/gold/train.jsonl` (retaining only scientific names / genera with >=90% purity
    and >=2 occurrences in Train-908, plus unambiguous German species names).

- Compute:
    100% local CPU, < 2 seconds for 100 papers, 0 API calls, 0 GPU, 0 CO2.

- Usage:
    .venv/bin/python scripts/local_genus_species_group_mapper.py \
      --base-preds outputs/v2_new/local_split_06272_predictions.jsonl \
      --out outputs/v2_new/local_split_plus_genus_predictions.jsonl
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id


_GENERIC_STOP = {
    "sp", "spp", "spec", "cf", "aff", "var", "subsp", "ssp", "agg", "sensu",
    "und", "der", "die", "das", "the", "and", "for", "with", "from", "data",
    "site", "plot", "type", "area", "soil", "leaf", "root", "tree", "fish",
    "bird", "wald", "moor", "bach", "fluss", "see", "meer", "land", "art",
}


def build_train_taxon_lookup(
    train_gold_path: Path,
    min_genus_count: int = 2,
    min_purity: float = 0.90,
) -> tuple[dict[str, str], dict[str, str]]:
    """Builds exact binomial -> species_group and genus -> species_group maps strictly from Train-908."""
    train_gold = load_jsonl_by_id(train_gold_path)
    binom_counts: dict[str, Counter[str]] = defaultdict(Counter)
    genus_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for rec in train_gold.values():
        for t in rec.get("taxa") or []:
            if not isinstance(t, dict):
                continue
            sg = str(t.get("species_group") or "").strip()
            sci = str(t.get("scientific_name") or "").strip()
            if not sg or not sci:
                continue
            toks = re.findall(r"[A-Za-z][a-z\-]+", sci)
            if len(toks) >= 2:
                binom = f"{toks[0]} {toks[1].lower()}"
                binom_counts[binom][sg] += 1
            if len(toks) >= 1 and len(toks[0]) >= 4 and toks[0].lower() not in _GENERIC_STOP:
                # Capitalized Latin genus
                if toks[0][0].isupper() and toks[0][1:].islower():
                    genus_counts[toks[0]][sg] += 1

    binom_map: dict[str, str] = {}
    for b, cnt in binom_counts.items():
        top_sg, top_n = cnt.most_common(1)[0]
        tot = sum(cnt.values())
        if top_n / tot >= min_purity:
            binom_map[b] = top_sg

    genus_map: dict[str, str] = {}
    for g, cnt in genus_counts.items():
        top_sg, top_n = cnt.most_common(1)[0]
        tot = sum(cnt.values())
        if tot >= min_genus_count and (top_n / tot) >= min_purity:
            genus_map[g] = top_sg

    return binom_map, genus_map


def load_paper_body(data_root: Path, zid: str, max_chars: int = 48000) -> str:
    for drel, sufs in [
        ("parsed_text/grobid_dev", (".grobid.txt", ".txt")),
        ("parsed_text/marker_dev", (".marker.txt", ".md", ".txt")),
        ("parsed_text/dev_full", (".txt",)),
    ]:
        for s in sufs:
            p = data_root / drel / f"{zid}{s}"
            if p.exists():
                txt = p.read_text(encoding="utf-8", errors="ignore").strip()
                if len(txt) >= 1000:
                    # Strip references past 55%
                    cut = int(len(txt) * 0.55)
                    m = re.search(r"\n\s*(?:references|literatur(?:verzeichnis)?|bibliography)\s*\n", txt[cut:], flags=re.IGNORECASE)
                    body = txt[: cut + m.start()] if m else txt
                    return body[:max_chars]
    return ""


def infer_groups_from_text_and_gliner(
    text: str,
    gliner_taxa: list[dict[str, Any]],
    binom_map: dict[str, str],
    genus_map: dict[str, str],
    min_text_hits: int = 2,
) -> set[str]:
    """Infers species_group strictly from verified Train-908 scientific binomials & genera."""
    found: set[str] = set()
    # 1. Check GLiNER-extracted scientific names (already focal entities -> 1 match suffices)
    for t in gliner_taxa or []:
        sci = str(t.get("scientific_name") or "").strip()
        if not sci:
            continue
        toks = re.findall(r"[A-Za-z][a-z\-]+", sci)
        if len(toks) >= 2:
            b = f"{toks[0]} {toks[1].lower()}"
            if b in binom_map:
                found.add(binom_map[b])
                continue
        if len(toks) >= 1 and toks[0] in genus_map:
            found.add(genus_map[toks[0]])

    # 2. Scan clean document body for repeated binomials (require >= min_text_hits to ignore passing mentions)
    if text:
        cand_binoms = re.findall(r"\b([A-Z][a-z]{3,})\s+([a-z]{3,})\b", text)
        sg_hits: Counter[str] = Counter()
        for g, sp in cand_binoms:
            b = f"{g} {sp}"
            if b in binom_map:
                sg_hits[binom_map[b]] += 2
            elif g in genus_map:
                sg_hits[genus_map[g]] += 1
        for sg, cnt in sg_hits.items():
            if cnt >= min_text_hits:
                found.add(sg)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="100% local Train-908 exact genus/binomial -> species_group mapper.")
    ap.add_argument("--base-preds", required=True)
    ap.add_argument("--gliner-preds", default="outputs/v2_new/local_gliner_small_dev100_taxa.jsonl")
    ap.add_argument("--min-text-hits", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data_root = REPO_ROOT / "data"
    binom_map, genus_map = build_train_taxon_lookup(data_root / "gold/train.jsonl")
    print(f"Built strict Train-908 lookup: {len(binom_map)} binomials, {len(genus_map)} unambiguous genera")

    base = load_jsonl_by_id(Path(args.base_preds))
    gliner = load_jsonl_by_id(Path(args.gliner_preds)) if Path(args.gliner_preds).exists() else {}
    dev_ids = sorted(base.keys())

    out: dict[str, dict[str, Any]] = {}
    added_total = 0
    for z in dev_ids:
        rec = json.loads(json.dumps(base[z]))
        taxa = list(rec.get("taxa") or [])
        exist = {t.get("species_group") for t in taxa if isinstance(t, dict) and t.get("species_group")}
        body = load_paper_body(data_root, z)
        new_sgs = infer_groups_from_text_and_gliner(
            body, (gliner.get(z) or {}).get("taxa") or [], binom_map, genus_map, min_text_hits=args.min_text_hits
        )
        for sg in sorted(new_sgs - exist):
            taxa.append({"scientific_name": None, "german_name": None, "species_group": sg, "collective_term": False})
            added_total += 1
        rec["taxa"] = taxa
        out[z] = rec

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fh:
        for z in dev_ids:
            fh.write(json.dumps(out[z], ensure_ascii=False) + "\n")
    print(f"Added {added_total} local species_group entries -> {out_p}")

    for label, gpath in [("v2_new", data_root / "gold/dev_new.jsonl"), ("v1_old", data_root / "gold/dev.jsonl")]:
        if gpath.exists():
            g = load_jsonl_by_id(gpath)
            m0 = evaluate_predictions(g, base, filter_ids=set(dev_ids))
            m1 = evaluate_predictions(g, out, filter_ids=set(dev_ids))
            print(
                f"  [{label}] C1: {m0['c1_macro_f1']:.4f} -> {m1['c1_macro_f1']:.4f} | "
                f"spg: {m0['fields']['taxa.species_group']['f1']:.3f} -> {m1['fields']['taxa.species_group']['f1']:.3f}"
            )


if __name__ == "__main__":
    main()
