#!/usr/bin/env python3
"""Build the merged Task-C reference (C1 from the re-annotated dev, C2b fields from dev-900).

EXECUTIVE SUMMARY
  Concept & goal
    The course published two references for the same 100 dev papers: the original `dev-900.jsonl`
    (sparse labels, all fields) and the re-annotated `dev.jsonl` (dense labels, C1 fields only).
    CodaBench scores the practice phase against the re-annotated file, which contains no C2b
    fields at all, so C2b cannot be measured there. This script builds one reference that keeps
    the better annotation per field, so C1 and C2b can be scored from a single file.
  How it works
    Per paper:
      * habitat, biodiversity_level, ecosystem_type  <- the NEW re-annotated file (denser);
      * taxa.species_group                           <- the NEW file (it is a C1 field);
      * taxa.scientific_name, taxa.german_name       <- the OLD dev-900 file (absent in the new);
      * ecosystem_service                            <- the OLD dev-900 file (absent in the new).
    Taxa entries are written as separate objects (groups without names, names without groups), so
    each subfield set is exactly "new groups" plus "old names" and the two never contaminate each
    other. The official CodaBench evaluator scores subfields independently, so this is safe.

    Note: `taxa.species_group` and `biodiversity_level` belong to C1 *and* C2b. They therefore come
    from the new file, and C2b inherits them - the merge cannot satisfy both conventions at once
    because a paper has only one label set.
  Results
    On this reference: our AutoParser route C1 0.5712 / C2b 0.3747; Minh's Pipeline F C1 0.5559 /
    C2b 0.4400 (official evaluator, 100 dev papers).

Usage:
    python scripts/build_merged_reference.py \
        --new data/gold/dev_new.jsonl \
        --old data/gold/dev.jsonl \
        --out data/gold/dev_merged.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

C1_FIELDS = ("habitat", "biodiversity_level", "ecosystem_type")
OLD_ONLY_FIELDS = ("ecosystem_service",)


def load(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return out


def merge_record(new: dict, old: dict) -> dict:
    """One merged reference record: C1 from the new file, C2b-only fields from the old one."""
    rec = {"zotitem_ptr_id": new["zotitem_ptr_id"]}
    for field in C1_FIELDS:
        rec[field] = new.get(field)
    for field in OLD_ONLY_FIELDS:
        rec[field] = old.get(field)
    groups = [
        {"species_group": t.get("species_group")}
        for t in (new.get("taxa") or [])
        if isinstance(t, dict) and t.get("species_group")
    ]
    names = [
        {
            "scientific_name": t.get("scientific_name"),
            "german_name": t.get("german_name"),
            "collective_term": t.get("collective_term", False),
        }
        for t in (old.get("taxa") or [])
        if isinstance(t, dict)
    ]
    rec["taxa"] = groups + names
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", default="data/gold/dev_new.jsonl", help="Re-annotated 100-paper dev.jsonl")
    parser.add_argument("--old", default="data/gold/dev.jsonl", help="Original dev-900.jsonl (900 papers)")
    parser.add_argument("--out", default="data/gold/dev_merged.jsonl")
    args = parser.parse_args()

    new = load(Path(args.new))
    old = load(Path(args.old))
    missing = [z for z in new if z not in old]
    if missing:
        raise SystemExit(f"{len(missing)} new ids are missing in the old reference: {missing[:5]}")

    merged = [merge_record(new[z], old[z]) for z in sorted(new)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged), encoding="utf-8")
    print(f"written: {out} ({len(merged)} records)")


if __name__ == "__main__":
    main()
