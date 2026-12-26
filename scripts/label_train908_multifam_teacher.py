#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Phase 4 Multi-Family Consensus Teacher Labeling on Train-908
========================================================================================
- Purpose:
    Runs our top independent open-weights LLM families (e.g., `mistral-large-4-1t-a52b`
    and `gemma-4-31b-it` via SAIA, EUR 0 extra cost) strictly on the 908 Train papers
    (`data/gold/train.jsonl`) to replace noisy single-run silver labels with a clean
    3-family consensus teacher (`Qwen/DeepSeek` + `Mistral Large 4` + `Gemma 4 31B`).

- Zero Dev Leakage Guarantee:
    Hard-asserts `set(train_ids) & set(dev_ids) == set()` before making a single API call.

- Preprocessing & Checkpointing:
    Uses GROBID -> plain-text fallback with our winning `48k HMT + TOC` preprocessing
    (`strip_references_and_hmt`) and exact official guideline prompts from
    `src/models/architectures/llm_zeroshot_guidelines.py`. Every paper is appended
    immediately to `--out` for crash-safe resume.

- Usage:
    python3 -u scripts/label_train908_multifam_teacher.py \
      --provider saia --model gemma-4-31b-it --rpm 25 \
      --out outputs/train908_teacher/train908_arch1_gemma4.jsonl
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.hierarchical_ecoterm_and_level_refiner import strip_references_and_hmt
from src.evaluation.evaluator import load_jsonl_by_id
from src.models.architectures.llm_zeroshot_guidelines import (
    MAX_ATTEMPTS,
    PROVIDERS,
    SYSTEM_PROMPT,
    OpenAICompatClient,
    build_user_prompt,
    extract_json_block,
    format_field_spec,
    load_field_spec,
    normalize_prediction,
)


def load_best_train_text(zid: str, rec: dict[str, Any], max_chars: int) -> tuple[str, str]:
    """Load GROBID train text if clean and substantial, else plain-text train fallback."""
    grobid_candidates = [
        REPO_ROOT / "data" / "parsed_text" / "grobid_train" / f"{zid}.txt",
        REPO_ROOT / "data" / "parsed_text" / "grobid_train" / f"{zid}_full.txt",
    ]
    plain_candidates = [
        REPO_ROOT / "data" / "parsed_text" / "train" / f"{zid}.txt",
        REPO_ROOT / "data" / "parsed_text" / "train" / f"{zid}_full.txt",
    ]
    for p in grobid_candidates:
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            if len(txt) >= 1500:
                return strip_references_and_hmt(txt, max_chars=max_chars), "grobid_train"
    for p in plain_candidates:
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                return strip_references_and_hmt(txt, max_chars=max_chars), "train"
    fallback = f"{rec.get('title', '')}\n\n{rec.get('abstract', '')}".strip()
    return fallback, "metadata_only"


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            zid = obj.get("zotitem_ptr_id")
            if zid:
                done[zid] = obj
        except json.JSONDecodeError:
            continue
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description="Label Train-908 with an independent LLM teacher (0% Dev leakage).")
    ap.add_argument("--provider", choices=list(PROVIDERS.keys()), default="saia")
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--rpm", type=int, default=25)
    ap.add_argument("--max-chars", type=int, default=48000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing")
    args = ap.parse_args()

    train_gold = load_jsonl_by_id(REPO_ROOT / "data" / "gold" / "train.jsonl")
    dev_ids = {
        l.strip()
        for l in (REPO_ROOT / "data" / "gold" / "dev_100_ids.txt").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    train_ids = sorted(train_gold.keys())

    # STRICT ZERO DEV LEAKAGE ASSERTION
    overlap = set(train_ids) & dev_ids
    assert not overlap, f"FATAL: Train/Dev overlap detected: {sorted(overlap)[:5]}"

    if args.limit > 0:
        train_ids = train_ids[: args.limit]

    field_spec = load_field_spec()
    field_spec_str = format_field_spec(field_spec)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = load_checkpoint(args.out)

    client = OpenAICompatClient(args.provider, args.model, args.temperature, args.rpm)
    t0 = time.time()
    n_new = 0
    n_fail = 0
    print(
        f"=== Train-908 Teacher | model={args.model} | total={len(train_ids)} | "
        f"resumed={len(done)} | overlap_dev=0 ===",
        flush=True,
    )

    for idx, zid in enumerate(train_ids, 1):
        if zid in done:
            continue
        rec = train_gold[zid]
        text, src = load_best_train_text(zid, rec, max_chars=args.max_chars)
        user_prompt = build_user_prompt(rec, text, field_spec_str, args.max_chars)

        pred_raw: dict[str, Any] | None = None
        for _ in range(MAX_ATTEMPTS):
            raw_out = client.chat(SYSTEM_PROMPT, user_prompt)
            parsed = extract_json_block(raw_out)
            if parsed is not None:
                pred_raw = parsed
                break

        if pred_raw is None:
            n_fail += 1
            pred = {f: [] for f in field_spec}
        else:
            pred = normalize_prediction(pred_raw, field_spec)
        pred["zotitem_ptr_id"] = zid
        done[zid] = pred
        n_new += 1

        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

        if n_new <= 5 or idx % 10 == 0 or idx == len(train_ids):
            elapsed = time.time() - t0
            rate = elapsed / max(1, n_new)
            eta_min = rate * (len(train_ids) - idx) / 60.0
            status = "OK" if pred_raw is not None else "PARSE-FAIL"
            print(
                f"[{idx:>3}/{len(train_ids)}] {zid} {status} src={src} "
                f"hab={len(pred['habitat'])} lvl={len(pred['biodiversity_level'])} "
                f"eco={len(pred['ecosystem_type'])} taxa={len(pred['taxa'])} | "
                f"{rate:.1f}s/p | ETA={eta_min:.1f}m",
                flush=True,
            )

    print(
        f"\nDONE Train-908 Teacher ({args.model}) in {(time.time()-t0)/60:.1f}m | "
        f"new={n_new} total={len(done)} parse_fail={n_fail} | "
        f"calls={client.n_calls} prompt_tok={client.prompt_tokens} comp_tok={client.completion_tokens}",
        flush=True,
    )


if __name__ == "__main__":
    main()
