#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Build Phase 4 3-Family Consensus Teacher Dataset on Train-908
========================================================================================
- Purpose:
    Combines original Train-908 human gold (`data/gold/train.jsonl`) with a clean
    2/3 majority vote across three independent LLM families strictly on Train-908:
      1. Family 1 (Qwen/DeepSeek): `data/gold/train_908_silver_union_full.jsonl`
      2. Family 2 (Google):        `outputs/train908_teacher/train908_arch1_gemma4.jsonl`
      3. Family 3 (Mistral):       `outputs/train908_teacher/train908_arch1_mistral4.jsonl`

- Consensus Rule (Zero Dev Leakage):
    For every C1 field (`habitat`, `biodiversity_level`, `ecosystem_type.category`,
    `ecosystem_type.term`, `taxa.species_group`):
      final_labels = human_gold ∪ { label | count_across_3_families(label) >= 2 }
    Hard-asserts `set(train_ids) & set(dev_ids) == set()` before writing output.

- Usage:
    python3 scripts/build_phase4_3fam_teacher.py \
      --out data/gold/train_908_3fam_consensus_v2.jsonl
========================================================================================
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip().lstrip("\x00")
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        zid = obj.get("zotitem_ptr_id")
        if zid:
            out[zid] = obj
    return out


def avg_density(recs: dict[str, dict[str, Any]]) -> dict[str, float]:
    n = max(1, len(recs))
    return {
        "hab": round(sum(len(r.get("habitat") or []) for r in recs.values()) / n, 2),
        "lvl": round(sum(len(r.get("biodiversity_level") or []) for r in recs.values()) / n, 2),
        "eco_cat": round(
            sum(len({e.get("category") for e in (r.get("ecosystem_type") or []) if isinstance(e, dict) and e.get("category")}) for r in recs.values()) / n,
            2,
        ),
        "eco_term": round(
            sum(len({e.get("term") for e in (r.get("ecosystem_type") or []) if isinstance(e, dict) and e.get("term")}) for r in recs.values()) / n,
            2,
        ),
        "spg": round(
            sum(len({t.get("species_group") for t in (r.get("taxa") or []) if isinstance(t, dict) and t.get("species_group")}) for r in recs.values()) / n,
            2,
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 3-family 2/3 consensus teacher dataset on Train-908.")
    ap.add_argument("--train-gold", type=Path, default=Path("data/gold/train.jsonl"))
    ap.add_argument("--dev-ids", type=Path, default=Path("data/gold/dev_100_ids.txt"))
    ap.add_argument("--fam1", type=Path, default=Path("data/gold/train_908_silver_union_full.jsonl"))
    ap.add_argument("--fam2", type=Path, default=Path("outputs/train908_teacher/train908_arch1_gemma4.jsonl"))
    ap.add_argument("--fam3", type=Path, default=Path("outputs/train908_teacher/train908_arch1_mistral4.jsonl"))
    ap.add_argument("--quorum", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("data/gold/train_908_3fam_consensus_v2.jsonl"))
    args = ap.parse_args()

    gold = load_jsonl(args.train_gold)
    dev_ids = {l.strip() for l in args.dev_ids.read_text(encoding="utf-8").splitlines() if l.strip()}
    f1 = load_jsonl(args.fam1)
    f2 = load_jsonl(args.fam2)
    f3 = load_jsonl(args.fam3)

    train_ids = sorted(gold.keys())
    overlap = set(train_ids) & dev_ids
    assert not overlap, f"FATAL: Train/Dev overlap detected: {sorted(overlap)[:5]}"
    assert len(f1) == len(train_ids) and len(f2) == len(train_ids) and len(f3) == len(train_ids), (
        f"Incomplete coverage: gold={len(train_ids)}, fam1={len(f1)}, fam2={len(f2)}, fam3={len(f3)}"
    )

    merged: dict[str, dict[str, Any]] = {}
    for z in train_ids:
        rec = copy.deepcopy(gold[z])
        sources = [f1[z], f2[z], f3[z]]

        # 1. habitat & biodiversity_level: human_gold U (>= quorum across 3 families)
        for fld in ("habitat", "biodiversity_level"):
            keep = {str(v).strip() for v in (rec.get(fld) or []) if str(v).strip()}
            cnt: Counter[str] = Counter()
            for s in sources:
                for v in {str(x).strip() for x in (s.get(fld) or []) if str(x).strip()}:
                    cnt[v] += 1
            keep |= {v for v, c in cnt.items() if c >= args.quorum}
            rec[fld] = sorted(keep)

        # 2. ecosystem_type: preserve human_gold + consensus categories & terms
        cat_cnt: Counter[str] = Counter()
        term_cnt: Counter[str] = Counter()
        term_to_cat: dict[str, str] = {}
        for s in sources:
            seen_c, seen_t = set(), set()
            for e in s.get("ecosystem_type") or []:
                if not isinstance(e, dict):
                    continue
                c, t = e.get("category"), e.get("term")
                if c and c not in seen_c:
                    seen_c.add(c)
                    cat_cnt[c] += 1
                if t and t not in seen_t:
                    seen_t.add(t)
                    term_cnt[t] += 1
                if c and t and t not in term_to_cat:
                    term_to_cat[t] = c

        new_eco: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str | None, str | None]] = set()
        used_cats: set[str] = set()
        for e in rec.get("ecosystem_type") or []:
            if isinstance(e, dict) and (e.get("category") or e.get("term")):
                k = (e.get("category"), e.get("term"))
                if k not in seen_pairs:
                    seen_pairs.add(k)
                    new_eco.append({"category": k[0], "term": k[1]})
                    if k[0]:
                        used_cats.add(k[0])
        for t, n in sorted(term_cnt.items()):
            if n >= args.quorum:
                c = term_to_cat.get(t)
                k = (c, t)
                if k not in seen_pairs:
                    seen_pairs.add(k)
                    new_eco.append({"category": c, "term": t})
                    if c:
                        used_cats.add(c)
        for c, n in sorted(cat_cnt.items()):
            if n >= args.quorum and c not in used_cats:
                k = (c, None)
                if k not in seen_pairs:
                    seen_pairs.add(k)
                    new_eco.append({"category": c, "term": None})
                    used_cats.add(c)
        rec["ecosystem_type"] = new_eco

        # 3. taxa.species_group: preserve all human_gold taxa + consensus species_groups
        taxa = list(rec.get("taxa") or [])
        exist_spg = {t.get("species_group") for t in taxa if isinstance(t, dict) and t.get("species_group")}
        spg_cnt: Counter[str] = Counter()
        for s in sources:
            sgs = {t.get("species_group") for t in (s.get("taxa") or []) if isinstance(t, dict) and t.get("species_group")}
            for sg in sgs:
                spg_cnt[sg] += 1
        for sg, n in sorted(spg_cnt.items()):
            if n >= args.quorum and sg not in exist_spg:
                taxa.append(
                    {
                        "species_group": sg,
                        "scientific_name": None,
                        "german_name": None,
                        "collective_term": True,
                    }
                )
                exist_spg.add(sg)
        rec["taxa"] = taxa
        merged[z] = rec

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for z in train_ids:
            f.write(json.dumps(merged[z], ensure_ascii=False) + "\n")

    print(f"Wrote {len(merged)} records -> {args.out} (overlap_dev=0)")
    print(f"  Human gold (sparse)   : {avg_density(gold)}")
    print(f"  Old d908 (1-run union): {avg_density(f1)}")
    print(f"  Gemma-4 (Arch1)       : {avg_density(f2)}")
    print(f"  Mistral-4 (Arch1)     : {avg_density(f3)}")
    print(f"  NEW 3-Fam 2/3 Teacher : {avg_density(merged)}")


if __name__ == "__main__":
    main()
