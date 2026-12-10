#!/usr/bin/env python3
"""
EXECUTIVE SUMMARY: Journal / decade / document-type label priors (0 API calls)
=============================================================================
Concept & Goal:
    The failure analysis lists "convention / metadata patterns" as the second biggest
    error class. This script asks a narrow, testable question: does the *outlet* of a
    paper (approximate journal, decade, bibtex document type) predict annotation
    conventions strongly enough to post-process predictions (e.g. "policy reports almost
    never carry ecosystem_service", "1990s journal articles rarely carry a biodiversity
    level")? Rules are mined ONLY on train gold (908 papers) and then applied ONCE to
    Dev-100; nothing is tuned on Dev.

How It Works:
    1. Metadata available at test time: `bibtex_year`, `bibtex_type` and the PDF itself.
       Gold has NO journal field, so the journal is approximated offline from the first
       page (data/parsed_text/{train,dev}/<id>_p2.txt):
         - a dictionary of outlet headers is mined from TRAIN first pages only
           (short, header-like lines that recur in >=3 train papers, e.g.
           "NATURSCHUTZ UND LANDSCHAFTSPLANUNG", "Journal of Environmental Management");
         - a paper is assigned the longest dictionary entry that occurs in the first
           1200 characters of its first page (cached header text), else journal=None.
       Coverage is reported for train and dev -- the detector is a *proxy*, and this is
       the honest limitation of the experiment.
    2. Variance analysis: per decade, per bibtex_type and per top-20 journal we report
       support, empty rates (habitat / biodiversity_level / ecosystem_type /
       ecosystem_service), mean label counts and median PDF size. Spearman correlation
       between a journal's empty rate and its median length quantifies whether there is
       signal beyond "long papers have more labels".
    3. Rule mining (train only, fixed thresholds, no Dev peeking): for every
       (metadata feature -> field) pair we test the rule "clear this field" when the
       train group has support >= 15 papers and an empty rate >= 0.90. Rules are stored
       in a JSON artifact and applied to Dev-100 in a single pass.
    4. Evaluation on Dev-100 with the official evaluator against two baselines (Phase-9
       flagship and the g10_7 fusion), reporting per-rule and combined C1 / C1+C2b delta.

Results: see outputs/journal_year_priors/journal_year_priors_report.txt (single source).

Usage (on lenlenovo, from the repo root):
    .venv/bin/python scripts/journal_year_priors.py
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import (  # noqa: E402
    C1_FIELDS,
    C2B_EXTRA_FIELDS,
    evaluate_predictions,
    extract_field_set,
    load_jsonl_by_id,
)

# ----------------------------------------------------------------------------- constants
SEED = 42
TOP_JOURNALS = 20  # variance-analysis depth
MIN_JOURNAL_SUPPORT = 3  # dictionary: a header must recur in >=3 distinct train papers
MIN_RULE_SUPPORT = 15  # a mined rule needs >=15 train papers in its group
MIN_RULE_EMPTY_RATE = 0.90  # ... and >=90% empty gold for that field
RULE_FIELDS = ["habitat", "biodiversity_level", "ecosystem_type", "ecosystem_service"]
# Header-ish words that make a first-page line a journal/outlet candidate.
JOURNAL_HINTS = re.compile(
    r"journal|zeitschrift|acta|annals|proceedings|bulletin|review|reports?|letters|ecology|"
    r"ecological|ecolog|biolog|botan|zoolog|forest|forst|naturschutz|landschaft|umwelt|"
    r"environment|conservation|biodiversity|marine|limnolog|oecolog|ökolog|agricultur|"
    r"science|research|studies|archiv|mitteilungen|berichte|schriftenreihe|verhandlungen",
    re.IGNORECASE,
)
# Lines that are clearly not outlet headers (addresses, links, boilerplate).
NON_JOURNAL_PATTERNS = re.compile(
    r"www\.|http|@|doi|isbn|issn|verlag|press\b|universit|straße|strasse|e-mail|tel\.|"
    r"^\d+$|^page\b|^contents|^abstract|^keywords|^summary|^received|^accepted|^copyright|"
    r"^downloaded|^dx\.doi|^https?",
    re.IGNORECASE,
)
# Publishing boilerplate that repeats on every first page of a given publisher and is
# NOT an outlet name. The first mining run showed exactly this failure mode: generic
# headers ("article info", "see profile", "research article") outranked real journals.
GENERIC_HEADER_PATTERNS = re.compile(
    r"^(article|original|research|review|short|full|brief|regular)\s+"
    r"(info|information|article|paper|research|report|communication|note)s?$|"
    r"^see profile$|^reviewed by$|^article info$|^original paper$|^research article$|"
    r"^original article$|^original research$|^research paper$|^short communication$|"
    r"^introduction$|^\d*\s*introduction$|^contents$|^volume\b|^issue\b|^number\b|"
    r"^table of contents$|^front matter$|^title page$|^preface$|^editorial$|"
    r"^springer|^elsevier$|^wiley$|^taylor|^frontiers$|^mdpi$|^c211|^abroad or from public|"
    r"^downloaded from",
    re.IGNORECASE,
)
# Publisher/imprint strings that appear inside header lines but never name an outlet.
PUBLISHER_ONLY_PATTERNS = re.compile(
    r"springer|elsevier|wiley|taylor|francis|frontiers|mdpi|public library of science|"
    r"cambridge university|oxford university|academic press|boell|oekom|kohlhammer|"
    r"verlag|zentralaussch",
    re.IGNORECASE,
)


# ------------------------------------------------------------------------------- helpers
def normalize_header(line: str) -> str:
    """Lowercases, strips digits/punctuation and compresses whitespace for matching."""
    line = re.sub(r"[^0-9A-Za-zÄÖÜäöüß& ]+", " ", line)
    line = re.sub(r"\s+", " ", line).strip().lower()
    return line


def first_page_text(zid: str, split: str) -> str:
    """Cached first-page text (p2) for journal detection; empty string when missing."""
    path = REPO_ROOT / f"data/parsed_text/{split}/{zid}_p2.txt"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")[:4000]


def journal_candidates(text: str) -> list[str]:
    """Extracts candidate outlet-header strings from one first page."""
    out = []
    for raw in text.splitlines()[:14]:
        line = raw.strip()
        if not (6 <= len(line) <= 90):
            continue
        norm = normalize_header(line)
        if len(norm) < 6:
            continue
        # Filters run on the normalized form: punctuation/digits are already stripped,
        # so "Reviewed by:" -> "reviewed by" and "1 Introduction" -> "introduction".
        if NON_JOURNAL_PATTERNS.search(line):
            continue
        if GENERIC_HEADER_PATTERNS.search(norm):
            continue
        if PUBLISHER_ONLY_PATTERNS.search(norm):
            continue
        words = line.split()
        if not (2 <= len(words) <= 12):
            continue
        letters = [c for c in line if c.isalpha()]
        if not letters:
            continue
        upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
        if JOURNAL_HINTS.search(line) or upper_ratio >= 0.75:
            out.append(norm)
    return out


def build_journal_dictionary(train_ids: list[str]) -> dict[str, int]:
    """Mines outlet headers from train first pages; keeps those seen in >=3 papers."""
    doc_freq: Counter[str] = Counter()
    for zid in train_ids:
        for cand in set(journal_candidates(first_page_text(zid, "train"))):
            doc_freq[cand] += 1
    return {c: n for c, n in doc_freq.items() if n >= MIN_JOURNAL_SUPPORT}


def detect_journal(zid: str, split: str, dictionary: dict[str, int]) -> tuple[str | None, str]:
    """Returns (journal, source_text_used). Longest dictionary entry wins."""
    text = first_page_text(zid, split)
    if not text:
        return None, "missing"
    norm_text = normalize_header(text[:1200])
    hits = [c for c in dictionary if c in norm_text]
    if not hits:
        return None, "no_match"
    return max(hits, key=len), "match"


def empty(record: dict[str, Any], field: str) -> bool:
    return not (record.get(field) or [])


def label_count(record: dict[str, Any], field: str) -> int:
    return len(record.get(field) or [])


def decade(year: Any) -> str:
    try:
        y = int(str(year)[:4])
    except (TypeError, ValueError):
        return "unknown"
    return f"{y // 10 * 10}s"


def rankdata(values: list[float]) -> np.ndarray:
    """Average-rank transform (Spearman needs ranks; ties get the mean rank)."""
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    # Simple tie handling: identical values get their mean rank.
    for v in set(values):
        idx = [i for i, x in enumerate(values) if x == v]
        if len(idx) > 1:
            ranks[idx] = np.mean(ranks[idx])
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return 0.0
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
    return float((rx * ry).sum() / denom) if denom else 0.0


def group_stats(records: dict[str, dict[str, Any]], ids: list[str], pdf_split: str) -> dict[str, Any]:
    """Descriptive statistics for one metadata group."""
    n = len(ids)
    stats: dict[str, Any] = {
        "n": n,
        "empty_rate": {f: round(sum(empty(records[z], f) for z in ids) / n, 3) for f in RULE_FIELDS},
        "mean_labels": {f: round(sum(label_count(records[z], f) for z in ids) / n, 2) for f in RULE_FIELDS},
        "median_pdf_kb": round(
            statistics.median([(REPO_ROOT / f"data/raw_pdfs/{pdf_split}/{z}.pdf").stat().st_size / 1024
                               for z in ids if (REPO_ROOT / f"data/raw_pdfs/{pdf_split}/{z}.pdf").exists()] or [0]), 1
        ),
    }
    for f in ("habitat", "biodiversity_level"):
        cnt = Counter(v for z in ids for v in (records[z].get(f) or []))
        stats[f"top_{f}"] = cnt.most_common(3)
    return stats


def mine_rules(
    train: dict[str, dict[str, Any]],
    train_journal: dict[str, str | None],
) -> list[dict[str, Any]]:
    """Mines "clear field F for metadata group G" rules on train gold only.

    Three feature families: decade, bibtex_type, journal (approximate). A rule is kept
    when its train group has at least MIN_RULE_SUPPORT papers and at least
    MIN_RULE_EMPTY_RATE of them are empty for that field.
    """
    groups: list[tuple[str, str, dict[str, list[str]]]] = []
    groups.append(("decade", "decade", _group_by(train, lambda z, r: decade(r.get("bibtex_year")))))
    groups.append(("bibtex_type", "bibtex_type", _group_by(train, lambda z, r: str(r.get("bibtex_type") or "unknown"))))
    groups.append(("journal", "journal", _group_by(train, lambda z, r: train_journal.get(z) or "UNKNOWN")))

    rules: list[dict[str, Any]] = []
    for family, label, mapping in groups:
        for group, ids in mapping.items():
            if len(ids) < MIN_RULE_SUPPORT:
                continue
            for field in RULE_FIELDS:
                rate = sum(empty(train[z], field) for z in ids) / len(ids)
                if rate >= MIN_RULE_EMPTY_RATE:
                    rules.append(
                        {
                            "feature_family": family,
                            "feature_value": group,
                            "field": field,
                            "action": "clear_field",
                            "train_support": len(ids),
                            "train_empty_rate": round(rate, 4),
                        }
                    )
    # Strongest first: support x purity-distance, then support.
    rules.sort(key=lambda r: (r["train_empty_rate"], r["train_support"]), reverse=True)
    return rules


def _group_by(records: dict[str, dict[str, Any]], keyfn) -> dict[str, list[str]]:
    """Groups paper ids by keyfn(zid, record); returns {group_key: [zid, ...]}."""
    mapping: dict[str, list[str]] = defaultdict(list)
    for zid, rec in records.items():
        mapping[keyfn(zid, rec)].append(zid)
    return mapping


def rule_applies(rule: dict[str, Any], zid: str, rec: dict[str, Any], journal: str | None) -> bool:
    fam = rule["feature_family"]
    val = rule["feature_value"]
    if fam == "decade":
        return decade(rec.get("bibtex_year")) == val
    if fam == "bibtex_type":
        return str(rec.get("bibtex_type") or "unknown") == val
    if fam == "journal":
        return (journal or "UNKNOWN") == val
    return False


def apply_rules(
    predictions: dict[str, dict[str, Any]],
    gold_meta: dict[str, dict[str, Any]],
    journals: dict[str, str | None],
    rules: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Applies 'clear field' rules in one pass; returns (predictions, cleared counts)."""
    out = {z: json.loads(json.dumps(r)) for z, r in predictions.items()}
    cleared = Counter()
    for zid, rec in out.items():
        meta = gold_meta.get(zid, {})
        for rule in rules:
            if rule_applies(rule, zid, meta, journals.get(zid)):
                field = rule["field"]
                if rec.get(field):
                    rec[field] = []
                    cleared[field] += 1
    return out, dict(cleared)


def summarize(preds: dict[str, dict[str, Any]], gold: dict[str, dict[str, Any]], dev_ids: set[str]) -> dict[str, Any]:
    full = evaluate_predictions(gold, preds, filter_ids=dev_ids)
    fields = full["fields"]
    return {
        "c1_macro_f1": full["c1_macro_f1"],
        "c2b_macro_f1": full["c2b_macro_f1"],
        "micro_f1": full["micro_f1"],
        "fields": {f: fields[f] for f in C1_FIELDS + C2B_EXTRA_FIELDS},
    }


def per_paper_record(preds: dict[str, dict[str, Any]], gold: dict[str, dict[str, Any]], dev_ids: list[str],
                     journals: dict[str, str | None], cleared: dict[str, int]) -> list[dict[str, Any]]:
    """Per-paper per-field correctness record for the flagship variant."""
    free_text = {"taxa.scientific_name", "taxa.german_name"}
    rows = []
    for zid in dev_ids:
        row: dict[str, Any] = {
            "zotitem_ptr_id": zid,
            "detected_journal": journals.get(zid),
            "pipeline_phase": "flagship+journal_priors",
            "rules_cleared": cleared,
        }
        for f in C1_FIELDS + C2B_EXTRA_FIELDS:
            g = extract_field_set(gold.get(zid, {}), f)
            p = extract_field_set(preds.get(zid, {}), f)
            row[f] = {"correct": g == p, "free_text": f in free_text,
                      "gold_n": len(g), "pred_n": len(p), "tp": len(g & p), "fp": len(p - g), "fn": len(g - p)}
        rows.append(row)
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Journal / decade / doctype label priors (0 calls).")
    parser.add_argument(
        "--flagship-predictions",
        default="outputs/architectures/ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm/"
        "ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm_predictions.jsonl",
    )
    parser.add_argument("--fusion-jsonl", default="outputs/codabench_submissions/g10_7_fusion_dash.jsonl")
    parser.add_argument("--output-dir", default="outputs/journal_year_priors")
    args = parser.parse_args()
    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    dev_set = set(dev_ids)

    # ----------------------------------------------------------- journal proxy detection
    print("[1/5] Mining outlet dictionary from train first pages ...", flush=True)
    journal_dict = build_journal_dictionary(sorted(train))
    train_journal = {z: detect_journal(z, "train", journal_dict)[0] for z in train}
    dev_journal = {z: detect_journal(z, "dev", journal_dict)[0] for z in dev_ids}
    cov_train = sum(1 for v in train_journal.values() if v) / len(train_journal)
    cov_dev = sum(1 for v in dev_journal.values() if v) / len(dev_journal)
    print(f"    dictionary={len(journal_dict)} | coverage train={cov_train:.1%} dev={cov_dev:.1%}")

    # ------------------------------------------------------------------ variance analysis
    print("[2/5] Variance analysis (journal / decade / bibtex_type) ...", flush=True)
    by_journal: dict[str, list[str]] = defaultdict(list)
    for z, j in train_journal.items():
        if j:
            by_journal[j].append(z)
    top_journals = sorted(by_journal.items(), key=lambda kv: len(kv[1]), reverse=True)[:TOP_JOURNALS]
    journal_stats = {j: group_stats(train, ids, "train") for j, ids in top_journals}

    by_decade = _group_by(train, lambda z, r: decade(r.get("bibtex_year")))
    by_type = _group_by(train, lambda z, r: str(r.get("bibtex_type") or "unknown"))
    decade_stats = {d: group_stats(train, ids, "train") for d, ids in sorted(by_decade.items()) if len(ids) >= 5}
    type_stats = {t: group_stats(train, ids, "train") for t, ids in sorted(by_type.items()) if len(ids) >= 5}

    # Is there signal beyond paper length? Correlate journal empty rate vs median size.
    js = [v for v in journal_stats.values() if v["n"] >= 5]
    length_corr = {
        f: round(spearman([v["empty_rate"][f] for v in js], [v["median_pdf_kb"] for v in js]), 3)
        for f in RULE_FIELDS
    } if len(js) >= 3 else {}

    # --------------------------------------------------------------- rule mining (train)
    print("[3/5] Mining train-only convention rules ...", flush=True)
    rules = mine_rules(train, train_journal)
    print(f"    mined rules={len(rules)}")

    strongest_patterns = _describe_strongest_patterns(rules, journal_stats, decade_stats, type_stats)

    # ------------------------------------------------------------ apply once to Dev-100
    print("[4/5] Applying rules to Dev-100 (single pass, no tuning) ...", flush=True)
    baselines: dict[str, dict[str, dict[str, Any]]] = {}
    flagship_path = REPO_ROOT / args.flagship_predictions
    if flagship_path.exists():
        baselines["flagship"] = load_jsonl_by_id(flagship_path)
    fusion_path = REPO_ROOT / args.fusion_jsonl if args.fusion_jsonl else None
    if fusion_path is not None and fusion_path.exists():
        baselines["fusion"] = load_jsonl_by_id(fusion_path)
    if "flagship" not in baselines:
        raise SystemExit(f"Flagship predictions not found: {flagship_path}")

    # Per-rule isolation (each rule alone) and the combined rule set, for both baselines.
    variants: dict[str, dict[str, Any]] = {}
    cleared_stats: dict[str, dict[str, int]] = {}
    applied: dict[str, dict[str, dict[str, Any]]] = {}
    for name, preds in baselines.items():
        variants[f"{name} (baseline)"] = summarize(preds, dev, dev_set)
        fixed, cleared = apply_rules(preds, dev, dev_journal, rules)
        variants[f"{name} + priors (all rules)"] = summarize(fixed, dev, dev_set)
        applied[name] = fixed
        cleared_stats[name] = cleared
    # Individual rule isolation only on the flagship (keeps the report readable).
    rule_isolation = []
    for rule in rules:
        fixed, cleared = apply_rules(baselines["flagship"], dev, dev_journal, [rule])
        m = summarize(fixed, dev, dev_set)
        base = variants["flagship (baseline)"]
        rule_isolation.append({
            **rule,
            "dev_cleared": cleared,
            "dev_delta_c1": round(m["c1_macro_f1"] - base["c1_macro_f1"], 4),
            "dev_delta_c2b": round(m["c2b_macro_f1"] - base["c2b_macro_f1"], 4),
            "dev_delta_micro": round(m["micro_f1"] - base["micro_f1"], 4),
        })

    # ---------------------------------------------------------------------- artifacts
    print("[5/5] Writing artifacts ...", flush=True)
    for name, preds in applied.items():
        write_jsonl(list(preds.values()), out_dir / f"journal_priors_{name}_predictions.jsonl")
    write_jsonl(per_paper_record(applied["flagship"], dev, dev_ids, dev_journal, cleared_stats["flagship"]),
                out_dir / "journal_priors_flagship_per_paper.jsonl")
    write_jsonl(
        [{"zotitem_ptr_id": z, "detected_journal": dev_journal[z]} for z in dev_ids],
        out_dir / "journal_detection_dev.jsonl",
    )

    metrics = {
        "experiment": "journal_year_priors",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "journal_proxy": {
            "dictionary_size": len(journal_dict),
            "coverage_train": round(cov_train, 4),
            "coverage_dev": round(cov_dev, 4),
            "min_support": MIN_JOURNAL_SUPPORT,
            "limitation": "Gold has no journal field; the outlet is detected from first-page headers.",
        },
        "journal_stats_train": journal_stats,
        "decade_stats_train": decade_stats,
        "type_stats_train": type_stats,
        "journal_length_spearman": length_corr,
        "strongest_patterns": strongest_patterns,
        "rules": rules,
        "rule_isolation_flagship": rule_isolation,
        "cleared": cleared_stats,
        "variants": variants,
    }
    (out_dir / "journal_year_priors_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), "utf-8")

    # ---------------------------------------------------------------- ASCII report
    def fmt_group(label: str, s: dict[str, Any]) -> str:
        er = s["empty_rate"]
        return (f" {label[:34]:<34} | {s['n']:>4} | {er['habitat']:5.2f} | {er['biodiversity_level']:5.2f} | "
                f"{er['ecosystem_type']:5.2f} | {er['ecosystem_service']:5.2f} | {s['median_pdf_kb']:8.0f}")

    lines = [
        "=" * 110,
        " JOURNAL / DECADE / DOCUMENT-TYPE PRIORS (0 API calls) — train-derived, Dev-100 measured",
        "=" * 110,
        f" journal proxy : {len(journal_dict)} outlet headers mined from train first pages "
        f"(coverage train {cov_train:.1%} / dev {cov_dev:.1%})",
        " limitation    : gold has no journal field -> outlet is a first-page header proxy",
        "",
        " A. Train gold empty rates by outlet (top journals)",
        f" {'journal':<34} | {'n':>4} | {'H':>5} | {'L':>5} | {'E':>5} | {'S':>5} | {'medKB':>8}",
        "-" * 110,
    ]
    for j, s in sorted(journal_stats.items(), key=lambda kv: kv[1]["n"], reverse=True):
        lines.append(fmt_group(j, s))
    lines += ["", " B. Train gold empty rates by decade", f" {'decade':<34} | {'n':>4} | {'H':>5} | {'L':>5} | {'E':>5} | {'S':>5} | {'medKB':>8}", "-" * 110]
    for d, s in decade_stats.items():
        lines.append(fmt_group(d, s))
    lines += ["", " C. Train gold empty rates by bibtex_type", f" {'type':<34} | {'n':>4} | {'H':>5} | {'L':>5} | {'E':>5} | {'S':>5} | {'medKB':>8}", "-" * 110]
    for t, s in type_stats.items():
        lines.append(fmt_group(t, s))
    lines += [
        "",
        " D. Is it more than paper length? Spearman(empty rate, median PDF size) across journals:",
        "    " + ", ".join(f"{k}={v:+.2f}" for k, v in length_corr.items()),
        "",
        " E. Three strongest train patterns (documented, not tuned):",
    ]
    lines += [f"    - {p}" for p in strongest_patterns]
    lines += ["", f" F. Mined rules (support>={MIN_RULE_SUPPORT}, empty>={MIN_RULE_EMPTY_RATE}): {len(rules)}"]
    for r in rules[:15]:
        lines.append(f"    {r['feature_family']}={r['feature_value']} -> clear {r['field']} "
                     f"(n={r['train_support']}, empty={r['train_empty_rate']:.2f})")
    lines += [
        "",
        " G. Dev-100 effect (official evaluator)",
        f" {'variant':<36} | {'C1':>6} | {'C1+C2b':>7} | {'Micro':>5} | cleared",
        "-" * 110,
    ]
    for name, m in variants.items():
        cleared = cleared_stats.get(name.split(" ")[0], {})
        clr = ", ".join(f"{k}:{v}" for k, v in sorted(cleared.items())) if cleared else "-"
        lines.append(f" {name:<36} | {m['c1_macro_f1']:.4f} | {m['c2b_macro_f1']:.4f} | {m['micro_f1']:.4f} | {clr}")
    lines += ["", " H. Per-rule isolation on the flagship (dev delta)"]
    for r in rule_isolation:
        lines.append(f"    {r['feature_family']}={r['feature_value']} clear {r['field']}: "
                     f"dC1={r['dev_delta_c1']:+.4f} dC2b={r['dev_delta_c2b']:+.4f} dMicro={r['dev_delta_micro']:+.4f}")
    (out_dir / "journal_year_priors_report.txt").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))
    print(f"\nArtifacts -> {out_dir}")


def _describe_strongest_patterns(
    rules: list[dict[str, Any]],
    journal_stats: dict[str, dict[str, Any]],
    decade_stats: dict[str, dict[str, Any]],
    type_stats: dict[str, dict[str, Any]],
) -> list[str]:
    """Human-readable top-3 patterns, preferring high-support/high-purity cells."""
    patterns = []
    for r in rules[:3]:
        patterns.append(
            f"{r['feature_family']} '{r['feature_value']}' -> {r['field']} empty in "
            f"{r['train_empty_rate']*100:.0f}% of {r['train_support']} train papers"
        )
    if len(patterns) < 3:
        # Fill with descriptive extremes when the miner found fewer rules.
        cells = []
        for name, stats in (("journal", journal_stats), ("decade", decade_stats), ("type", type_stats)):
            for key, s in stats.items():
                for f in RULE_FIELDS:
                    cells.append((s["empty_rate"][f], s["n"], f"{name} '{key}' {f} empty={s['empty_rate'][f]:.2f} (n={s['n']})"))
        cells.sort(reverse=True)
        for _, _, text in cells[: 3 - len(patterns)]:
            patterns.append(text)
    return patterns


if __name__ == "__main__":
    main()
