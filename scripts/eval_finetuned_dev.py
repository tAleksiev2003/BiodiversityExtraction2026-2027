#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Inference + evaluation for the fine-tuned extraction model
========================================================================================
- Concept & Goal:
    Runs the LoRA-fine-tuned model on dev papers (greedy decoding) and scores the
    predictions with the official evaluator against gold — the honest check whether
    a trained 7B model internalizes the database conventions.
- How It Works:
    Loads the base model + adapter (or a merged model dir), generates one JSON
    record per paper with the same instruction as training (16k-char text cap,
    greedy, max 900 new tokens), strips code fences, extracts the JSON object, and
    writes predictions.jsonl in the exact layout our evaluator reads. Compares
    against the best-run predictions on the same subset when available.
- Results on Dev Set:
    See the fine-tuning section in docs/experiment_log.md.
- Usage (on gruenau, inside the SFT venv, from the sft work dir):
    python3 scripts/eval_finetuned_dev.py --adapter <dir> --limit 25
    (needs evaluator.py + best-run predictions.jsonl copied next to this script's
    repo layout; paths are relative to --root)
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import glob

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def utc() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="work dir holding data/, src/evaluation/evaluator.py, best predictions")
    parser.add_argument("--adapter", required=True, help="LoRA adapter dir (output of finetune_lora_sft.py)")
    parser.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--max-new", type=int, default=1500)
    parser.add_argument("--out", default=None, help="output dir (default <root>/outputs/ft_eval)")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    out_dir = Path(args.out) if args.out else root / "outputs/ft_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(root / "src/evaluation"))
    from evaluator import ALL_EVAL_FIELDS, evaluate_predictions, extract_field_set, load_jsonl_by_id  # noqa: E402

    gold = load_jsonl_by_id(root / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (root / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    pilot = sorted(random.Random(42).sample(dev_ids, min(args.limit, len(dev_ids))))

    best_hits = glob.glob(str(root / "best_run_predictions.jsonl"))
    best = load_jsonl_by_id(Path(best_hits[0])) if best_hits else None

    print(f"loading {args.base} + adapter {args.adapter}")
    tokenizer = AutoTokenizer.from_pretrained(args.base)  # adapter holds weights only
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    def route_text(zid: str) -> str:
        """Matches our inference-time text: cached full text capped at 16k chars."""
        for cand in (
            root / f"data/parsed_text/dev_full/{zid}.txt",
            root / f"data/parsed_text/dev/{zid}.txt",
        ):
            if cand.exists():
                return cand.read_text(errors="ignore")[:12000]
        return ""

    from collections import Counter  # noqa: E402

    predictions = {}
    n_failed = 0
    for i, zid in enumerate(pilot, 1):
        text = route_text(zid)
        prompt = INSTRUCTION.replace("__TEXT__", text)
        # gaping pitfall: training used the chat template, so inference must too
        templated = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        ids_in = tokenizer(templated, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **ids_in,
                max_new_tokens=args.max_new,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(out[0][ids_in["input_ids"].shape[1]:], skip_special_tokens=True)
        with (out_dir / "raw_generations.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": zid, "raw": raw}, ensure_ascii=False) + "\n")
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
        match = re.search(r"\{.*", raw, flags=re.S)
        repaired = ""
        rec = None
        if match:
            # close truncated JSON objects (generation capped by max_new_tokens)
            for candidate in (match.group(0), match.group(0) + '"}]}', match.group(0) + "}]}"):
                try:
                    rec = json.loads(candidate)
                    break
                except json.JSONDecodeError:
                    repaired = candidate[-80:]
        if rec is None:
            n_failed += 1
            print(f"[{i}/{len(pilot)}] {zid}: JSON repair failed ({len(raw)} chars)")
            predictions[zid] = {k: [] for k in ("habitat", "biodiversity_level", "ecosystem_type", "taxa", "ecosystem_service")}
            continue
        rec.pop("reasoning", None)
        rec.pop("doc_type", None)
        rec["zotitem_ptr_id"] = zid
        predictions[zid] = rec
        emitted = {k: len(rec.get(k) or []) for k in ("habitat", "biodiversity_level", "ecosystem_type", "taxa", "ecosystem_service")}
        print(f"[{i}/{len(pilot)}] {zid}: {emitted}")

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for zid in pilot:
            fh.write(json.dumps(predictions[zid], ensure_ascii=False) + "\n")

    def score(record_set) -> dict:
        tp = fp = fn = 0
        per_field: dict = {}
        for f in ALL_EVAL_FIELDS:
            t = fp2 = fn2 = 0
            for zid in pilot:
                gs = extract_field_set(gold.get(zid, {}), f)
                ps = extract_field_set(record_set.get(zid, {}), f)
                t += len(gs & ps)
                fp2 += len(ps - gs)
                fn2 += len(gs - ps)
            prec = t / max(t + fp2, 1)
            rec_ = t / max(t + fn2, 1)
            per_field[f] = {"f1": 2 * prec * rec_ / max(prec + rec_, 1e-9), "precision": prec, "recall": rec_, "tp": t, "fp": fp2, "fn": fn2}
            tp, fp, fn = tp + t, fp + fp2, fn + fn2
        micro = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        c1_fields = ALL_EVAL_FIELDS[:5]
        c1 = sum(per_field[f]["f1"] for f in c1_fields) / len(c1_fields)
        c2b = sum(per_field[f]["f1"] for f in ALL_EVAL_FIELDS) / len(ALL_EVAL_FIELDS)
        return {"c1_macro_f1": round(c1, 4), "c2b_macro_f1": round(c2b, 4), "micro_f1": round(micro, 4), "fields": per_field}

    mine = score(predictions)
    result = {"pilot_papers": pilot, "n_json_failures": n_failed, "generated_utc": utc(), "finetuned": mine}
    if best:
        best_score = score(best)
        result["best_run_same_subset"] = best_score
        print("\n=== fine-tuned vs best run (same subset) ===")
        print("%-26s %9s %9s %8s" % ("field", "ft", "best", "delta"))
        for f in ALL_EVAL_FIELDS:
            d, b = mine["fields"][f]["f1"], best_score["fields"][f]["f1"]
            print("%-26s %9.3f %9.3f %+8.3f" % (f, d, b, d - b))
        print("C1      %.4f vs %.4f" % (mine["c1_macro_f1"], best_score["c1_macro_f1"]))
        print("C1+C2b  %.4f vs %.4f" % (mine["c2b_macro_f1"], best_score["c2b_macro_f1"]))
        print("Micro   %.4f vs %.4f" % (mine["micro_f1"], best_score["micro_f1"]))
        result["best_run_same_subset"] = best_score

    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nwritten: {out_dir/'predictions.jsonl'}, {out_dir/'metrics.json'} | json failures: {n_failed}")


if __name__ == "__main__":
    main()
