#!/usr/bin/env python3
"""Mechanical verification and origin attribution of the shared-C1-error cause table.

EXECUTIVE SUMMARY
  Concept & goal
    Read-only agents read the parsed full text of the Dev papers and classified the
    93 C1 errors that the DeepSeek flagship and the Qwen composite make IDENTICALLY
    on the 67 audit-clean Dev papers (outputs/c1_error_causes/causes_*.csv). A
    model-written table is not evidence until a program has checked it. This script
    re-checks every row without any model call and adds the one thing the agents
    could not see: WHERE each error enters the pipeline.
  How it works
    1. coverage - every input row has exactly one classification row (same paper,
       field, FP/FN and label); nothing added, nothing lost.
    2. error status - the row really is a SHARED error of the two compared systems
       (the DeepSeek flagship composite and the Qwen composite), re-derived from
       their prediction files and the gold labels.
    3. evidence - every `evidence_quote` is a verbatim part of the parsed full text
       of that paper (line-break hyphenation, Unicode look-alikes and whitespace are
       normalised; "no evidence" sentinels are counted as such).
    4. origin - the submitted flagship is NOT the plain LLM call: encoder-stack
       post-processing (phases 7-9) sits between the LLM run and the submission and
       is worth about +8 C1 points. For each error the script checks whether the
       plain LLM run already had this error ("LLM") or had it right ("post" = the
       post-processing introduced it), on both the DeepSeek and the Qwen side.
       A prompt rule can only reach "LLM" errors.
    5. cause distribution per field and overall, and crossed with the origin.
  Results
    Written to --out (default outputs/c1_error_causes/verification.md). The exit code
    is 1 when a hard check fails (missing rows, rows that are not shared errors,
    quotes that are not in the text).

Usage (from the repo root; the prediction files may be scratch copies outside the repo):
    python3 scripts/verify_error_causes.py \
        --ds  /tmp/x/ds_flagship_composite_predictions.jsonl \
        --hu  /tmp/x/qwen_composite_predictions.jsonl \
        --ds-raw /tmp/x/ds_raw_llm_predictions.jsonl \
        --hu-raw /tmp/x/qwen_raw_llm_predictions.jsonl
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import extract_field_set  # noqa: E402

CAUSE_DIR = REPO_ROOT / "outputs/c1_error_causes"
TEXT_DIR = REPO_ROOT / "data/parsed_text/dev_full"
GROUPS = ("level", "species_group", "eco_type", "habitat")
SENTINELS = ("NO_EVIDENCE_IN_TEXT", "NOT FOUND")

# Causes that a prompt or pipeline rule can address vs. causes that live in the gold
# labels vs. causes that need a different parse of the PDF.
CAUSE_BUCKETS = {
    "GOAL_MISREAD": "model decision (prompt / rule)",
    "INDICATOR_MAPPING": "model decision (prompt / rule)",
    "BACKGROUND_VS_SUBJECT": "model decision (prompt / rule)",
    "MODEL_KNOWLEDGE_GAP": "model decision (prompt / rule)",
    "GOLD_CONVENTION": "gold convention",
    "GOLD_SUSPECT": "gold convention",
    "MISSING_EVIDENCE": "text / parse",
    "OTHER": "other",
}
ORIGINS = ("LLM+LLM", "LLM+post", "post+LLM", "post+post")


def load_jsonl(path: Path) -> dict[str, dict]:
    """Reads a JSONL file into an id -> record map."""
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return out


def flagged_ids() -> set[str]:
    """Paper ids marked in the 'Flagged Papers' section of the Dev-100 audit table."""
    text = (REPO_ROOT / "docs/dev_100_paper_audit_table.md").read_text(encoding="utf-8")
    m = re.search(r"## Flagged Papers.*?\n(.*?)(?:\n## |\Z)", text, re.S)
    out: set[str] = set()
    if m:
        for line in m.group(1).splitlines():
            mm = re.match(r"\|\s*`([A-Z0-9]{8})`\s*\|", line)
            if mm:
                out.add(mm.group(1))
    return out


# --- quote normalisation ---------------------------------------------------------

# Characters that carry the same meaning in the parsed text and in a typed quote.
QUOTE_MAP = {
    "\u00a0": " ", "\u202f": " ", "\u2009": " ", "\t": " ",
    "\u201e": '"', "\u201c": '"', "\u201d": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2018": "'", "\u2019": "'", "\u2032": "'",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
}


def normalise(text: str, join_hyphens: bool) -> str:
    """Lower-cases, unifies look-alike characters and collapses whitespace.

    With `join_hyphens`, a word that the PDF parser split at a line end
    ("Unter-\nsuchung") is joined ("Untersuchung").
    """
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    for src, dst in QUOTE_MAP.items():
        text = text.replace(src, dst)
    if join_hyphens:
        text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_status(quote: str, text: str) -> str:
    """Returns how (or whether) a quote is contained in the parsed text."""
    q = quote.strip()
    if any(s in q for s in SENTINELS):
        return "sentinel (no evidence claimed)"
    # Strict first: the untouched quote inside the untouched text. Then two relaxed
    # passes - only the text is normalised, then quote and text both.
    if q and q in text:
        return "verbatim"
    for norm_quote, norm_text in ((False, True), (True, True)):
        qn = normalise(q, norm_quote)
        if qn and qn in normalise(text, norm_text):
            return "found after normalisation"
    return "NOT FOUND"


def best_window(quote: str, text: str) -> float:
    """Similarity of the quote to the most similar text window (0..1), for near misses."""
    qn = normalise(quote, True)
    tn = normalise(text, True)
    if not qn or not tn:
        return 0.0
    step = max(1, len(qn) // 4)
    best = 0.0
    for start in range(0, max(1, len(tn) - len(qn) + 1), step):
        window = tn[start:start + len(qn) + 20]
        best = max(best, difflib.SequenceMatcher(None, qn, window, autojunk=False).ratio())
        if best > 0.98:
            break
    return best


def origin_of(error: str, label: str, raw: set[str]) -> str:
    """"LLM" when the plain LLM run already had this error, "post" when it was right."""
    if error == "FP":
        return "LLM" if label in raw else "post"
    return "LLM" if label not in raw else "post"


# --- main -----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ds", required=True, help="DeepSeek flagship composite *_predictions.jsonl (what we submit)")
    parser.add_argument("--hu", required=True, help="Qwen composite *_predictions.jsonl (the compared system)")
    parser.add_argument("--ds-raw", default=None, help="plain DeepSeek LLM run (for the origin attribution)")
    parser.add_argument("--hu-raw", default=None, help="plain Qwen LLM run (for the origin attribution)")
    parser.add_argument("--out", default=str(CAUSE_DIR / "verification.md"))
    args = parser.parse_args()

    gold = load_jsonl(REPO_ROOT / "data/gold/dev.jsonl")
    ds, hu = load_jsonl(Path(args.ds)), load_jsonl(Path(args.hu))
    ds_raw = load_jsonl(Path(args.ds_raw)) if args.ds_raw else {}
    hu_raw = load_jsonl(Path(args.hu_raw)) if args.hu_raw else {}
    have_raw = bool(ds_raw) and bool(hu_raw)
    flagged = flagged_ids()

    lines: list[str] = ["# Verification and origin of the shared-error cause table\n",
                        "Checked by `scripts/verify_error_causes.py` (no model calls). Compared systems: "
                        f"`{Path(args.ds).name}` (DeepSeek flagship composite) and `{Path(args.hu).name}` "
                        f"(Qwen composite). Plain LLM runs for the origin: `{Path(args.ds_raw).name if args.ds_raw else '-'}` "
                        f"and `{Path(args.hu_raw).name if args.hu_raw else '-'}`.\n",
                        "Origin = where the error enters the pipeline. `LLM` = the plain LLM run already had this "
                        "error. `post` = the plain LLM run was right and the encoder-stack post-processing "
                        "(phases 7-9) introduced it. Written as `DeepSeek+Qwen`.\n"]
    hard_failures = 0
    all_rows: list[dict] = []
    introduced: list[dict] = []

    for group in GROUPS:
        in_path, c_path = CAUSE_DIR / f"input_{group}.csv", CAUSE_DIR / f"causes_{group}.csv"
        if not in_path.exists():
            continue
        inputs = list(csv.DictReader(in_path.open(encoding="utf-8")))
        if not c_path.exists():
            lines += [f"## `{group}` - PENDING (no `causes_{group}.csv` yet; {len(inputs)} input rows)\n"]
            continue
        rows = list(csv.DictReader(c_path.open(encoding="utf-8")))

        key = lambda r: (r["paper"], r["field"], r["error"], r["label"])  # noqa: E731
        missing = [key(r) for r in inputs if key(r) not in {key(x) for x in rows}]
        extra = [key(r) for r in rows if key(r) not in {key(x) for x in inputs}]

        status_bad: list[str] = []
        quote_counts: Counter[str] = Counter()
        near: list[str] = []
        for r in rows:
            z, field, err, lab = key(r)
            g = extract_field_set(gold[z], field)
            a = extract_field_set(ds.get(z, {}), field)
            b = extract_field_set(hu.get(z, {}), field)
            if err == "FP":
                ok = lab in a and lab in b and lab not in g
            else:
                ok = lab in g and lab not in a and lab not in b
            clean = z not in flagged
            if not ok or not clean:
                status_bad.append(f"{z} {field} {err} `{lab}` "
                                  f"(gold={lab in g}, DS={lab in a}, QW={lab in b}, audit-clean={clean})")

            text = (TEXT_DIR / f"{z}_full.txt").read_text(encoding="utf-8")
            qs = quote_status(r["evidence_quote"], text)
            quote_counts[qs] += 1
            if qs == "NOT FOUND":
                sim = best_window(r["evidence_quote"], text)
                near.append(f"{z} {err} `{lab}` - best window similarity {sim:.2f} - "
                            f"quote: {r['evidence_quote'][:110]!r}")

            r["_group"], r["_quote_status"] = group, qs
            if have_raw:
                o_ds = origin_of(err, lab, extract_field_set(ds_raw.get(z, {}), field))
                o_qw = origin_of(err, lab, extract_field_set(hu_raw.get(z, {}), field))
                r["_origin"] = f"{o_ds}+{o_qw}"
                if "post" in r["_origin"]:
                    introduced.append(r)
            all_rows.append(r)

        n_hard = len(missing) + len(extra) + len(status_bad) + quote_counts["NOT FOUND"]
        hard_failures += n_hard
        lines += [f"## `{group}` - {len(rows)} rows ({len(inputs)} input rows)\n",
                  "| check | result |", "|---|---|",
                  f"| every input row classified once, nothing added | {'OK' if not missing and not extra else 'FAILED'}"
                  f"{f' - missing {missing}' if missing else ''}{f' - extra {extra}' if extra else ''} |",
                  f"| each row is a shared error of the two composites on an audit-clean paper | "
                  f"{'OK' if not status_bad else 'FAILED'} |",
                  f"| evidence quote is in the parsed text | "
                  f"{quote_counts['verbatim']} verbatim, {quote_counts['found after normalisation']} after normalisation, "
                  f"{quote_counts['sentinel (no evidence claimed)']} sentinel, {quote_counts['NOT FOUND']} not found |",
                  f"| hard failures | {n_hard} |", ""]
        if status_bad:
            lines += ["<details><summary>rows that are NOT shared errors</summary>", "", "```",
                      *status_bad, "```", "", "</details>", ""]
        if near:
            lines += ["<details><summary>quotes not found</summary>", "", "```", *near, "```", "", "</details>", ""]

    if not all_rows:
        print("\n".join(lines))
        sys.exit(1)

    # --- where the errors enter the pipeline -------------------------------------
    if have_raw:
        lines += ["## Origin: where the shared errors enter the pipeline\n",
                  "| field | rows | " + " | ".join(ORIGINS) + " | at least one side: LLM was right |",
                  "|---|---:|" + "---:|" * len(ORIGINS) + "---:|"]
        for group in [g for g in GROUPS if any(r["_group"] == g for r in all_rows)]:
            rs = [r for r in all_rows if r["_group"] == group]
            cnt = Counter(r["_origin"] for r in rs)
            lines.append(f"| {group} | {len(rs)} | " + " | ".join(str(cnt.get(o, 0)) for o in ORIGINS)
                         + f" | {sum('post' in r['_origin'] for r in rs)} |")
        cnt = Counter(r["_origin"] for r in all_rows)
        lines.append(f"| **all** | **{len(all_rows)}** | " + " | ".join(f"**{cnt.get(o, 0)}**" for o in ORIGINS)
                     + f" | **{len(introduced)}** |")
        lines += ["", "By error type: " + ", ".join(
            f"{e}: " + "/".join(str(sum(1 for r in all_rows if r["error"] == e and r["_origin"] == o)) for o in ORIGINS)
            for e in ("FP", "FN")) + f" (order: {' / '.join(ORIGINS)}).\n"]

        lines += ["### cause × origin (primary cause)\n",
                  "| cause | " + " | ".join(ORIGINS) + " | total |", "|---|" + "---:|" * (len(ORIGINS) + 1)]
        for cause in CAUSE_BUCKETS:
            rs = [r for r in all_rows if r["cause_primary"] == cause]
            if rs:
                c = Counter(r["_origin"] for r in rs)
                lines.append(f"| {cause} | " + " | ".join(str(c.get(o, 0)) for o in ORIGINS) + f" | {len(rs)} |")
        lines.append("")

        lines += ["### rows where at least one plain LLM run was right (the post-processing made the error)\n",
                  "| paper | field | error | label | origin | cause | what the plain LLM runs predicted |",
                  "|---|---|---|---|---|---|---|"]
        for r in sorted(introduced, key=lambda r: (r["field"], r["paper"])):
            z, field = r["paper"], r["field"]
            show = lambda s: ", ".join(sorted(s)) or "∅"  # noqa: E731
            lines.append(f"| {z} | {field.split('.')[-1]} | {r['error']} | {r['label']} | {r['_origin']} | "
                         f"{r['cause_primary']} | DS: {show(extract_field_set(ds_raw.get(z, {}), field))} / "
                         f"QW: {show(extract_field_set(hu_raw.get(z, {}), field))} |")
        lines.append("")

        reachable = [r for r in all_rows
                     if CAUSE_BUCKETS.get(r["cause_primary"]) == "model decision (prompt / rule)"
                     and r["_origin"] == "LLM+LLM"]
        lines += [f"### prompt-reachable rows: both plain LLM runs made the error and the cause is a model decision "
                  f"({len(reachable)} of {len(all_rows)})\n",
                  "| paper | field | error | label | cause | evidence quote |", "|---|---|---|---|---|---|"]
        for r in sorted(reachable, key=lambda r: (r["field"], r["cause_primary"], r["paper"])):
            quote = " ".join(r["evidence_quote"].split())[:120]
            lines.append(f"| {r['paper']} | {r['field'].split('.')[-1]} | {r['error']} | {r['label']} | "
                         f"{r['cause_primary']} | {quote} |")
        lines.append("")

    # --- cause distribution -------------------------------------------------------
    lines += ["## Cause distribution (primary cause)\n",
              "| field | rows | FP | FN | " + " | ".join(CAUSE_BUCKETS) + " |",
              "|---|---:|---:|---:|" + "---:|" * len(CAUSE_BUCKETS)]
    for group in [g for g in GROUPS if any(r["_group"] == g for r in all_rows)]:
        rs = [r for r in all_rows if r["_group"] == group]
        cnt = Counter(r["cause_primary"] for r in rs)
        lines.append(f"| {group} | {len(rs)} | {sum(r['error'] == 'FP' for r in rs)} | "
                     f"{sum(r['error'] == 'FN' for r in rs)} | "
                     + " | ".join(str(cnt.get(c, 0)) for c in CAUSE_BUCKETS) + " |")
    cnt = Counter(r["cause_primary"] for r in all_rows)
    lines.append(f"| **all** | **{len(all_rows)}** | **{sum(r['error'] == 'FP' for r in all_rows)}** | "
                 f"**{sum(r['error'] == 'FN' for r in all_rows)}** | "
                 + " | ".join(f"**{cnt.get(c, 0)}**" for c in CAUSE_BUCKETS) + " |")
    lines += ["", "| bucket | rows | share |", "|---|---:|---:|"]
    bucket = Counter(CAUSE_BUCKETS.get(r["cause_primary"], "other") for r in all_rows)
    for name, n in bucket.most_common():
        lines.append(f"| {name} | {n} | {n / len(all_rows):.0%} |")
    conf = Counter(r["confidence"] for r in all_rows)
    lines += ["", "Confidence of the classification: " + ", ".join(f"{k} {v}" for k, v in conf.most_common()) + ".", ""]

    text = "\n".join(lines)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwritten: {out}")
    sys.exit(1 if hard_failures else 0)


if __name__ == "__main__":
    main()
