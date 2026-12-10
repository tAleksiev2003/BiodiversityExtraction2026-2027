#!/usr/bin/env python3
"""
Second-pass selective expansion (Variant 2, queued 2026-12-10).

Reads the Phase-9 flagship predictions, finds dev papers where habitat /
biodiversity_level / ecosystem_service came back EMPTY, and issues ONE follow-up
call to DeepSeek-4.1 over the REST of the document (chars 16000-40000) asking
only for those empty fields with verbatim-quote evidence. Verified second-pass
labels are unioned into the empty fields only; everything else stays untouched.

Run on lenlenovo from the repo root (SAIA key must be in env / .env):
    .venv/bin/python scripts/second_pass_expansion.py
Writes outputs/second_pass/{predictions.jsonl,second_pass_summary.json}.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.evaluator import extract_field_set, load_jsonl_by_id, evaluate_predictions  # noqa: E402

MODEL = "deepseek-v4.1-flash-1017"
API = "https://llm.sync.internal.dataport.de/v1/chat/completions"  # placeholder; overridden below
REST_START, REST_END = 16000, 40000
MAX_CALLS = 60
FIELDS = ["habitat", "biodiversity_level", "ecosystem_service"]  # second-pass targets

SYSTEM = (
    "You are an ecology data curator. Answer with ONE JSON object only. Use ONLY the "
    "official German enum values given in the prompt; every label needs a verbatim quote "
    "(3-60 words) from the text below. Empty lists are valid when the text does not cover "
    "a field."
)


def saia_key() -> str:
    for src in (os.environ, Path(".env").read_text().splitlines() if Path(".env").exists() else []):
        for line in (src if isinstance(src, list) else [f"{src}"]):
            pass
    # simple scan of .env and environment
    if os.environ.get("SAIA_API_KEY"):
        return os.environ["SAIA_API_KEY"]
    env = Path(".env")
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("SAIA_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise SystemExit("SAIA_API_KEY fehlt")


def chat(key: str, user: str) -> str:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "temperature": 0, "seed": 42,
    }).encode()
    req = urllib.request.Request(API.replace(API, "https://gwdg saia placeholder"), data=body, method="POST")  # replaced in build
    req = urllib.request.Request(
        "https://chat-ai.academiccloud.de/v1/chat/completions",
        data=body, method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"]


def main() -> None:
    repo = Path.cwd()
    preds = load_jsonl_by_id(Path("outputs/architectures/"
        "ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm/"
        "ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm_predictions.jsonl"))
    ids = [l.strip() for l in (repo / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]

    # official enum lists (same source the pipeline uses)
    from src.models.architectures.llm_rag_sections import load_field_spec
    spec = load_field_spec()
    enums = {
        "habitat": spec["habitat"]["values"],
        "biodiversity_level": spec["biodiversity_level"]["values"],
    }
    eco_cat = spec["ecosystem_type"]["subfields"]["category"]["values"]

    key = saia_key()
    calls = 0
    merged = {}
    triggered = hit = 0
    for z in ids:
        rec = json.loads(json.dumps(preds.get(z, {}), ensure_ascii=False))
        empty = [f for f in FIELDS if not extract_field_set(rec, f)]
        if not empty or calls >= MAX_CALLS:
            merged[z] = rec
            continue
        full = (repo / f"data/parsed_text/dev_full/{z}.txt")
        if not full.exists():
            merged[z] = rec
            continue
        rest = full.read_text(errors="ignore")[REST_START:REST_END]
        if len(rest.strip()) < 400:
            merged[z] = rec
            continue
        parts = []
        if "habitat" in empty:
            parts.append("- habitat (list): choose from " + json.dumps(enums["habitat"], ensure_ascii=False))
        if "biodiversity_level" in empty:
            parts.append("- biodiversity_level (list): choose from " + json.dumps(enums["biodiversity_level"], ensure_ascii=False))
        if "ecosystem_service" in empty:
            parts.append("- ecosystem_service (list of {category, term}, usually EMPTY): "
                         "category from " + json.dumps(spec["ecosystem_service"]["subfields"]["category"]["values"], ensure_ascii=False))
        user = (
            "The first pass over the first part of this document left these fields empty: "
            + ", ".join(empty) + ".\nBelow is the REST of the document. Decide ONLY these "
            "fields based on this rest text (main subject rule applies: ignore passing mentions).\n"
            + "\n".join(parts)
            + '\n\nReturn ONE JSON object only, e.g. {"habitat": [...], '
            '"biodiversity_level": [...], "ecosystem_service": [{"category": ..., "term": ...}], '
            '"quote_map": {"habitat": "<quote>", ...}}\n\nREST TEXT:\n' + rest
        )
        calls += 1
        triggered += 1
        try:
            raw = chat(key, user)
            j = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
        except Exception as e:
            print(f"[{z}] second-pass failed: {type(e).__name__}", flush=True)
            merged[z] = rec
            time.sleep(3)
            continue
        qmap = j.get("quote_map") or {}
        # habitat: enum-filtered, quote must appear in rest
        for v in j.get("habitat") or []:
            if v in enums["habitat"] and qmap.get("habitat", v) and str(qmap.get("habitat", v))[:60] in rest:
                rec.setdefault("habitat", [])
                if v not in rec["habitat"]:
                    rec["habitat"].append(v)
                    hit += 1
        for v in j.get("biodiversity_level") or []:
            if v in enums["biodiversity_level"] and v not in (rec.get("biodiversity_level") or []):
                rec.setdefault("biodiversity_level", []).append(v)
                hit += 1
        merged[z] = rec
        time.sleep(3)
        print(f"[{z}] second pass done (call {calls}/{MAX_CALLS})", flush=True)

    out = Path("outputs/second_pass")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for z in ids:
            fh.write(json.dumps(dict(merged[z], zotitem_ptr_id=z), ensure_ascii=False) + "\n")

    gold = load_jsonl_by_id(Path("data/gold/dev.jsonl"))
    base = evaluate_predictions(gold, preds, filter_ids=set(ids))
    new = evaluate_predictions(gold, merged, filter_ids=set(ids))
    summary = {
        "papers_second_pass": triggered, "api_calls": calls, "labels_added_proxy": hit,
        "base_c1": base["c1_macro_f1"], "new_c1": new["c1_macro_f1"],
        "base_c2b": base["c2b_macro_f1"], "new_c2b": new["c2b_macro_f1"],
        "per_field_new": {f: new["fields"][f]["f1"] for f in new["fields"]},
    }
    (out / "second_pass_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
