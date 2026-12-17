#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Reproducible 100% Local Distilled 16-Encoder Ensemble Builder
========================================================================================
- Purpose:
    Exact, deterministic merge/vote pipeline that produced the 0.6283 C1 100%-Local
    result (0 API calls) on `v2_distilled_encoders` (prefix `d1`), generalized via CLI
    flags (`--encoder-dir`, `--prefix`) so any new encoder suite (e.g., `v2_distilled908_encoders`
    with prefix `d908`) can be evaluated with 100% identical merge/vote rules.

- Exact Merge & Voting Rules (4 backbones per C1 field, non-ptuned default predictions):
    - `habitat`:                 >= 3 / 4 vote
    - `biodiversity_level`:      >= 2 / 4 vote
    - `ecosystem_type.term`:     >= 2 / 4 vote on (category, term) pairs
    - `ecosystem_type.category`: >= 1 / 4 union (adds category with term=None if no term survived)
    - `taxa.species_group`:      GLiNER-small (166M) taxa unioned with >= 3 / 4 encoder vote
    - `biodiversity_variable`:   intersection(gbert_ptuned, scibert_ptuned) if non-empty else gbert_ptuned
    - Optional post-step (`--apply-genus-mapper`, default ON):
        Runs `scripts/local_genus_species_group_mapper.py` (Train-908 exact lookup, 0 Dev leakage).

- Usage:
    # Reproduce 0.6283 baseline:
    .venv/bin/python scripts/build_distilled_local_ensemble.py \
      --encoder-dir outputs/v2_distilled_encoders --prefix d1 \
      --out-prefix outputs/v2_new/repro_local_16distill_d1

    # Evaluate new 908/908 distilled suite identically:
    .venv/bin/python scripts/build_distilled_local_ensemble.py \
      --encoder-dir outputs/v2_distilled908_encoders --prefix d908 \
      --out-prefix outputs/v2_new/g10_v2new_local_16distill908_plus_genus
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import load_jsonl_by_id


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 100% local 16-encoder ensemble (exact 0.6283 recipe)")
    ap.add_argument("--encoder-dir", required=True, help="Directory with 16 distilled encoder subdirs")
    ap.add_argument("--prefix", default="d1", help="Model filename prefix (e.g. d1 or d908)")
    ap.add_argument("--out-prefix", required=True, help="Output prefix (writes _predictions.jsonl and .zip)")
    ap.add_argument("--dev-ids", default="data/gold/dev_100_ids.txt")
    ap.add_argument("--gliner-preds", default="outputs/v2_new/local_gliner_small_dev100_taxa.jsonl")
    ap.add_argument(
        "--biovar-gbert",
        default="outputs/v2_new_encoders/c1_biodiversity_variable_gbert_base_grobid_qf_5ep/c1_biodiversity_variable_gbert_base_grobid_qf_5ep_ptuned_predictions.jsonl",
    )
    ap.add_argument(
        "--biovar-scibert",
        default="outputs/v2_new_encoders/c1_biodiversity_variable_scibert_grobid_qf_5ep/c1_biodiversity_variable_scibert_grobid_qf_5ep_ptuned_predictions.jsonl",
    )
    ap.add_argument("--hab-min-votes", type=int, default=3)
    ap.add_argument("--lvl-min-votes", type=int, default=2)
    ap.add_argument("--ecocat-min-votes", type=int, default=1)
    ap.add_argument("--ecoterm-min-votes", type=int, default=2)
    ap.add_argument("--spg-min-votes", type=int, default=3)
    ap.add_argument("--no-genus-mapper", action="store_true", help="Skip Train-908 genus mapper post-step")
    args = ap.parse_args()

    dev_ids = [l.strip() for l in (REPO_ROOT / args.dev_ids).read_text(encoding="utf-8").splitlines() if l.strip()]
    root = Path(args.encoder_dir)
    if not root.is_absolute():
        root = REPO_ROOT / root

    fields = ["habitat", "biodiversity_level", "ecosystem_type", "species_group"]
    by_f: dict[str, list[dict]] = {}
    for f in fields:
        paths = [p for p in sorted(root.rglob(f"{args.prefix}_{f}_*_predictions.jsonl")) if "_ptuned_" not in p.name]
        print(f"Field {f:18s}: {len(paths)} models -> {[p.name for p in paths]}")
        if not paths:
            raise FileNotFoundError(f"No predictions found for prefix={args.prefix!r}, field={f!r} under {root}")
        by_f[f] = [load_jsonl_by_id(p) for p in paths]

    gliner = load_jsonl_by_id(REPO_ROOT / args.gliner_preds)
    bv_g = load_jsonl_by_id(REPO_ROOT / args.biovar_gbert)
    bv_s = load_jsonl_by_id(REPO_ROOT / args.biovar_scibert)

    local_split = {}
    for z in dev_ids:
        rec: dict = {"zotitem_ptr_id": z}
        for f, key, kmin in [
            ("habitat", "habitat", args.hab_min_votes),
            ("biodiversity_level", "biodiversity_level", args.lvl_min_votes),
        ]:
            c: Counter = Counter()
            for m in by_f[f]:
                for v in set(m[z].get(key) or []):
                    c[v] += 1
            rec[key] = sorted(k for k, n in c.items() if n >= kmin)

        c_cat: Counter = Counter()
        c_pair: Counter = Counter()
        for m in by_f["ecosystem_type"]:
            seen_c, seen_p = set(), set()
            for e in (m[z].get("ecosystem_type") or []):
                cat, term = e.get("category"), e.get("term")
                if cat and cat not in seen_c:
                    seen_c.add(cat)
                    c_cat[cat] += 1
                if term and (cat, term) not in seen_p:
                    seen_p.add((cat, term))
                    c_pair[(cat, term)] += 1

        et, used_c = [], set()
        for (cat, term), n in sorted(c_pair.items(), key=lambda x: (str(x[0][0]), str(x[0][1]))):
            if n >= args.ecoterm_min_votes:
                et.append({"category": cat, "term": term})
                if cat:
                    used_c.add(cat)
        for cat, n in sorted(c_cat.items()):
            if n >= args.ecocat_min_votes and cat not in used_c:
                et.append({"category": cat, "term": None})
        rec["ecosystem_type"] = et

        taxa = list((gliner.get(z) or {}).get("taxa") or [])
        exist = {t.get("species_group") for t in taxa if isinstance(t, dict) and t.get("species_group")}
        c_sg: Counter = Counter()
        for m in by_f["species_group"]:
            for t in (m[z].get("taxa") or []):
                sg = t.get("species_group") if isinstance(t, dict) else None
                if sg:
                    c_sg[sg] += 1
        for sg, n in sorted(c_sg.items()):
            if n >= args.spg_min_votes and sg not in exist:
                taxa.append({"scientific_name": None, "german_name": None, "species_group": sg, "collective_term": False})
                exist.add(sg)
        rec["taxa"] = taxa

        s1 = set(bv_g.get(z, {}).get("biodiversity_variable") or [])
        s2 = set(bv_s.get(z, {}).get("biodiversity_variable") or [])
        rec["biodiversity_variable"] = sorted((s1 & s2) if (s1 & s2) else s1)
        local_split[z] = rec

    out_prefix = Path(args.out_prefix)
    if not out_prefix.is_absolute():
        out_prefix = REPO_ROOT / out_prefix
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    raw_path = Path(f"{out_prefix}_raw_predictions.jsonl") if not args.no_genus_mapper else Path(f"{out_prefix}_predictions.jsonl")
    final_path = Path(f"{out_prefix}_predictions.jsonl")
    zip_path = Path(f"{out_prefix}.zip")

    with open(raw_path, "w", encoding="utf-8") as fh:
        for z in dev_ids:
            fh.write(json.dumps(local_split[z], ensure_ascii=False) + "\n")

    print(f"\n--- Pre-Genus Ensemble ({raw_path.name}) ---")
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_dual_benchmark.py"), str(raw_path)], check=True)

    if not args.no_genus_mapper:
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/local_genus_species_group_mapper.py"),
                "--base-preds",
                str(raw_path),
                "--out",
                str(final_path),
            ],
            check=True,
        )
        print(f"\n--- Final Ensemble + Train-908 Genus Mapper ({final_path.name}) ---")
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_dual_benchmark.py"), str(final_path)], check=True)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(final_path, arcname="predictions.jsonl")
    print(f"\nWROTE: {final_path} & {zip_path}")


if __name__ == "__main__":
    main()
