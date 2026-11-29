#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: SFT dataset builder for the fine-tuning workstream
========================================================================================
- Concept & Goal:
    Turns the 908 gold-labeled training papers into a supervised fine-tuning (SFT)
    dataset for our own trained extraction model: input = paper text (same 16k
    budget as inference), target = the exact gold record as compact JSON. This is
    the first use of the train labels as TRAINING DATA instead of few-shot examples.
- How It Works:
    Reads data/gold/train.jsonl (gold labels), pairs each paper with its cached
    text (data/parsed_text/train/<id>_p2.txt, capped at 16k chars), and writes
    chat-format JSONL rows {"messages": [user: instruction+text, assistant: gold
    JSON]}. Splits with random.Random(42) into pilot_50 / heldout_30 / rest, plus
    a full_908 file (pilot + rest + heldout). Prints label statistics.
- Results on Dev Set:
    Dataset builder — no model runs. Fine-tuning results: see the milestone-2
    fine-tuning section in docs/experiment_log.md.
- Usage (on lenlenovo, from the repo root):
    python3 scripts/build_sft_dataset.py [--out outputs/sft/dataset]
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

SEED = 42
MAX_CHARS = 16000
HELDOUT = 30
PILOT = 50

INSTRUCTION = (
    "You are an ecologist filling a fixed German biodiversity record for the paper below. "
    "Read the text and answer with ONE JSON object only (no markdown, no code fences) with "
    "these keys: habitat (list), biodiversity_level (list), ecosystem_type (list of "
    '{"category": ..., "term": ...}), taxa (list of {"species_group": ..., "scientific_name": '
    '..., "german_name": ..., "collective_term": bool}), ecosystem_service (list of '
    '{"category": ..., "term": ...}). Copy allowed German enum values character-by-character; '
    "an empty list is valid when the paper does not cover a field.\n\n"
    "## Paper text\n<<<\n__TEXT__\n>>>"
)


def compact_gold(rec: dict[str, Any]) -> dict[str, Any]:
    """Extracts the exact gold record the evaluator scores (same key layout as predictions)."""
    return {
        "habitat": rec.get("habitat") or [],
        "biodiversity_level": rec.get("biodiversity_level") or [],
        "ecosystem_type": rec.get("ecosystem_type") or [],
        "taxa": rec.get("taxa") or [],
        "ecosystem_service": rec.get("ecosystem_service") or [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="outputs/sft/dataset")
    parser.add_argument("--text-dir", default="data/parsed_text/train")
    parser.add_argument("--gold", default="data/gold/train.jsonl")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    skipped = []
    for line in Path(args.gold).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        zid = rec.get("zotitem_ptr_id") or rec.get("id")
        text_path = Path(args.text_dir) / f"{zid}_p2.txt"
        if not text_path.exists():
            text_path = Path(args.text_dir) / f"{zid}.txt"
        if not text_path.exists():
            skipped.append(zid)
            continue
        text = text_path.read_text(errors="ignore")[:MAX_CHARS]
        gold_json = json.dumps(compact_gold(rec), ensure_ascii=False)
        records.append(
            {
                "id": zid,
                "messages": [
                    {"role": "user", "content": INSTRUCTION.replace("__TEXT__", text)},
                    {"role": "assistant", "content": gold_json},
                ],
            }
        )

    rng = random.Random(SEED)
    shuffled = records[:]
    rng.shuffle(shuffled)
    pilot = sorted(r["id"] for r in shuffled[:PILOT])
    heldout = sorted(r["id"] for r in shuffled[PILOT : PILOT + HELDOUT])
    pilot_set, heldout_set = set(pilot), set(heldout)

    def dump(name: str, rows: list[dict]) -> None:
        path = out / name
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {path} ({len(rows)} rows)")

    dump("train_pilot_50.jsonl", [r for r in records if r["id"] in pilot_set])
    dump("eval_heldout_30.jsonl", [r for r in records if r["id"] in heldout_set])
    dump("train_full_908.jsonl", records)
    (out / "pilot_50_ids.txt").write_text("\n".join(pilot) + "\n")
    (out / "heldout_30_ids.txt").write_text("\n".join(heldout) + "\n")

    n_with_taxa = sum(1 for r in records if r["messages"][1] and json.loads(r["messages"][1]["content"]).get("taxa"))
    n_with_service = sum(
        1 for r in records if r["messages"][1] and json.loads(r["messages"][1]["content"]).get("ecosystem_service")
    )
    print(f"total {len(records)} | skipped(no text): {len(skipped)} | with taxa {n_with_taxa} | with services {n_with_service}")
    print(f"pilot {len(pilot)} | heldout {len(heldout)}")
    if skipped:
        print("skipped ids:", ", ".join(skipped[:10]))


if __name__ == "__main__":
    main()
