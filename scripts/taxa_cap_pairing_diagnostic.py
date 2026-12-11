#!/usr/bin/env python3
"""CPU-only diagnostics for the taxa-name error block and three queue questions.

Names carry 448 of the 720 individual Dev-100 errors of the Phase-9 flagship
(scientific_name 202, german_name 246). Before any new LLM run is queued, this
script answers five questions with zero API calls:

  A. R7 CAP           How many taxa entries does gold hold per paper, and does the
                      prompt rule "at most 10 taxa entries (if more, give higher
                      group)" cap our recall? Splits the scientific-name false
                      negatives by paper behaviour (cap hit / group abstraction /
                      short list / wrong names).
  B. GERMAN PAIRING   How many german_name false negatives sit next to a CORRECT
                      scientific name in our own record? Those are fillable by a
                      lookup. Reports train-gold glossary coverage, the real
                      glossary fill, and an oracle upper bound.
  C. TEXT CEILING     Are gold scientific names verbatim in the parsed text, inside
                      vs. beyond the prompt budget? (ceiling of a candidate ranker)
  D. NEAR-DUPLICATES  How many Dev papers have a near-identical Train paper
                      (char-n-gram TF-IDF cosine > 0.95) in the pipeline's own index?
  E. GOLD NOISE       Flagship score on audit-clean vs. audit-flagged Dev papers.

Usage (from the repo root):
    .venv/bin/python scripts/taxa_cap_pairing_diagnostic.py \
        --pred outputs/architectures/ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm/<id>_predictions.jsonl
Writes outputs/taxa_diagnostics/diagnostic_report.md.

  Results on Dev Set (2026-12-11, Phase-9 flagship)
    A. The R7 cap is not binding: gold holds p95 = 10-11 scientific names per paper
       (5 % of Train papers have more than 10; recall ceiling at cap 10 = 0.80 Train /
       0.91 Dev), but the flagship never emits more than 9 names (p95 = 4). Of the 127
       missed names, 87 sit on 18 papers with too short lists, 28 on 7 papers with a
       group word, 12 are wrong names.
    B. German-name completion is capped: only 13 of 161 missed German names sit next to
       a correct scientific name (train glossary covers 8, fills 0 because the entries
       carry a wrong name rather than none). Oracle: german F1 0.363 -> 0.429,
       C1+C2b +0.007, C1 unchanged.
    C. Of 186 gold names, 87 are inside the first 16k chars, 44 only beyond, 55 are
       not in the parsed text. Of the 127 missed: 52 inside the prompt, 31 beyond 16k,
       44 not in the text.
    D. Needs the Train texts (data/parsed_text/train/<id>_p2.txt); with them 1 Dev
       paper has a neighbour above cosine 0.95 (near-duplicate copy is irrelevant).
       Bonus finding: the pipeline's retriever looks for <id>.txt, so it has indexed
       the Train TITLES only; neighbour-gold coverage is 0.653 with titles and 0.692
       with the first-pages text (-> flag --knn-real-text).
    E. Flagship C1 is 0.7245 on the 67 audit-clean papers and 0.6727 on the 33
       audit-flagged papers (C1+C2b 0.5933 vs 0.4408).
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import evaluate_predictions, extract_field_set  # noqa: E402
from src.models.architectures.llm_rag_sections import (  # noqa: E402
    TrainKNNRetriever,
    apply_german_glossary,
    build_german_glossary,
)

# Higher-rank words that stand for a GROUP of organisms. A predicted scientific
# name equal to one of these is an "abstraction" (the text names species, the
# record gets the group word) - the dominant scientific-name error class.
GROUP_WORDS = {
    "plantae", "animalia", "fungi", "aves", "insecta", "insecten", "arthropoda", "lepidoptera",
    "coleoptera", "hymenoptera", "diptera", "hemiptera", "orthoptera", "anura", "amphibia",
    "reptilia", "mammalia", "pisces", "actinopterygii", "bacteria", "bakterien", "archaea",
    "protista", "nematoda", "annelida", "mollusca", "arachnida", "crustacea", "tracheophyta",
    "magnoliopsida", "angiospermae", "gymnospermae", "bryophyta", "chlorophyta",
    "zooplankton", "phytoplankton", "macrozoobenthos", "benthos", "zoobenthos",
    "birds", "plants", "animals", "fish", "trees", "invertebrates", "vertebrates",
    "vögel", "pflanzen", "tiere", "fische", "insekten", "käfer", "schmetterlinge", "moose",
    "flechten", "pilze", "bäume", "wirbellose", "wildbienen", " bestäuber",
}

FIELDS = ["habitat", "biodiversity_level", "ecosystem_type.category", "ecosystem_type.term",
          "taxa.species_group", "taxa.scientific_name", "taxa.german_name",
          "ecosystem_service.category", "ecosystem_service.term"]


def load_jsonl_map(path: Path) -> dict[str, dict]:
    """Reads a JSONL file into an id -> record map."""
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["zotitem_ptr_id"]] = rec
    return out


def nrm(value: object) -> str:
    """Lower-cases and collapses whitespace (lookup / text-search normal form)."""
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def real_names(rec: dict, sub: str) -> set[str]:
    """Taxa names without the '-' collective placeholder (the scoring units are kept verbatim)."""
    return {v for v in extract_field_set(rec, f"taxa.{sub}") if v != "-"}


def is_group_word(name: str) -> bool:
    """True for a higher-rank / group word used in place of concrete species names."""
    return nrm(name) in GROUP_WORDS


def dist(values: list[int]) -> dict:
    """Percentile summary of a count distribution."""
    arr = np.asarray(values, dtype=float)
    total = float(arr.sum())

    def pct(p: float) -> float:
        return float(np.percentile(arr, p))

    def ceiling(k: int) -> float:
        # Share of all names that survives if every paper may hold at most K names.
        return float(np.minimum(arr, k).sum() / total) if total else 0.0

    return {
        "n": int(arr.size), "mean": float(arr.mean()), "p50": pct(50), "p75": pct(75),
        "p90": pct(90), "p95": pct(95), "p99": pct(99), "max": float(arr.max()),
        "gt10": int((arr > 10).sum()), "gt15": int((arr > 15).sum()), "gt20": int((arr > 20).sum()),
        "ceiling": {k: ceiling(k) for k in (5, 10, 15, 20, 30)},
    }


def score(gold: dict, pred: dict, ids: set[str]) -> dict:
    """Official evaluator output restricted to the given paper ids."""
    return evaluate_predictions(gold, pred, filter_ids=ids)


def fmt(m: dict) -> str:
    return f"C1 {m['c1_macro_f1']:.4f} / C2b {m['c2b_macro_f1']:.4f} / Micro {m['micro_f1']:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", required=True, help="Predictions JSONL of the pipeline to diagnose")
    parser.add_argument("--out-dir", default="outputs/taxa_diagnostics")
    args = parser.parse_args()

    train = load_jsonl_map(REPO_ROOT / "data/gold/train.jsonl")
    dev_gold_all = load_jsonl_map(REPO_ROOT / "data/gold/dev.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    ids = set(dev_ids)
    pred = load_jsonl_map(REPO_ROOT / args.pred)
    lines: list[str] = ["# Taxa diagnostics (zero API calls)\n"]

    # ---------------------------------------------------------------- A. cap
    lines += ["## A. R7 cap - taxa entries per paper\n"]
    lines.append("| set | n | mean | p50 | p75 | p90 | p95 | p99 | max | >10 | >15 | >20 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rows = {
        "Train gold, entries": [len(r.get("taxa") or []) for r in train.values()],
        "Train gold, sci names": [len(real_names(r, "scientific_name")) for r in train.values()],
        "Dev-100 gold, entries": [len(dev_gold_all[z].get("taxa") or []) for z in dev_ids],
        "Dev-100 gold, sci names": [len(real_names(dev_gold_all[z], "scientific_name")) for z in dev_ids],
        "Flagship pred, entries": [len(pred.get(z, {}).get("taxa") or []) for z in dev_ids],
        "Flagship pred, sci names": [len(real_names(pred.get(z, {}), "scientific_name")) for z in dev_ids],
    }
    stats = {k: dist(v) for k, v in rows.items()}
    for k, d in stats.items():
        lines.append(f"| {k} | {d['n']} | {d['mean']:.1f} | {d['p50']:.0f} | {d['p75']:.0f} | {d['p90']:.0f} | "
                     f"{d['p95']:.0f} | {d['p99']:.0f} | {d['max']:.0f} | {d['gt10']} | {d['gt15']} | {d['gt20']} |")
    lines.append("")
    lines.append("Recall ceiling if every paper may hold at most K scientific names "
                 "(share of all gold names that can survive):")
    lines.append("")
    lines.append("| set | K=5 | K=10 | K=15 | K=20 | K=30 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for k in ("Train gold, sci names", "Dev-100 gold, sci names"):
        c = stats[k]["ceiling"]
        lines.append(f"| {k} | {c[5]:.3f} | {c[10]:.3f} | {c[15]:.3f} | {c[20]:.3f} | {c[30]:.3f} |")
    lines.append("")

    # Split the scientific-name false negatives by what our own record looks like.
    cat_labels = Counter()
    cat_papers = Counter()
    pred_words = Counter()
    dash_papers = 0
    for z in dev_ids:
        g = real_names(dev_gold_all[z], "scientific_name")
        p = real_names(pred.get(z, {}), "scientific_name")
        if "-" in extract_field_set(pred.get(z, {}), "taxa.scientific_name"):
            dash_papers += 1
        if not (g - p):
            continue
        pred_words.update(nrm(x) for x in p)
        if len(p) >= 10:
            cat = "cap_hit: >=10 names emitted"
        elif any(is_group_word(x) for x in p):
            cat = "group_abstraction: <10 names, a group word among them"
        elif len(g) > len(p):
            cat = "short_list: <10 names, no group word, gold lists more"
        else:
            cat = "wrong_names: enough names emitted, but different ones"
        cat_labels[cat] += len(g - p)
        cat_papers[cat] += 1
    lines.append("Split of the flagship's scientific-name false negatives by paper behaviour:")
    lines.append("")
    lines.append("| category | FN labels | papers |")
    lines.append("|---|---:|---:|")
    for c, n in cat_labels.most_common():
        lines.append(f"| {c} | {n} | {cat_papers[c]} |")
    lines.append("")
    lines.append(f"Papers where we emit a '-' collective entry as scientific_name: {dash_papers}")
    lines.append("")
    lines.append("Most frequent predicted names on papers with missed names: "
                 + ", ".join(f"`{w}` x{n}" for w, n in pred_words.most_common(25)))
    lines.append("")

    # ------------------------------------------------------------ B. pairing
    lines += ["## B. Deterministic German-name completion\n"]
    glossary = build_german_glossary(train)
    glossary_ci = {nrm(k): v for k, v in glossary.items()}
    missing_german_in_pred = 0
    for z in dev_ids:
        for t in pred.get(z, {}).get("taxa") or []:
            if isinstance(t, dict) and str(t.get("scientific_name") or "").strip() not in ("", "-") \
                    and not str(t.get("german_name") or "").strip():
                missing_german_in_pred += 1
    addressable: dict[str, dict[str, str]] = {}
    fn_entries = 0
    for z in dev_ids:
        ps = {nrm(x) for x in real_names(pred.get(z, {}), "scientific_name")}
        pg = {nrm(x) for x in real_names(pred.get(z, {}), "german_name")}
        pairs: dict[str, str] = {}
        raw = 0
        for t in dev_gold_all[z].get("taxa") or []:
            if not isinstance(t, dict):
                continue
            s, g = str(t.get("scientific_name") or "").strip(), str(t.get("german_name") or "").strip()
            if g and g != "-" and nrm(g) not in pg:
                raw += 1
                if s and nrm(s) in ps:
                    pairs[nrm(s)] = g
        fn_entries += raw
        if pairs:
            addressable[z] = pairs
    n_addr = sum(len(v) for v in addressable.values())
    n_cov = sum(1 for v in addressable.values() for s in v if s in glossary_ci)
    lines.append(f"German-name FN labels (entry-level count): {fn_entries}")
    lines.append(f"- next to a CORRECT scientific name in our record (fillable): **{n_addr}** "
                 f"on {len(addressable)} papers")
    lines.append(f"- of those, covered by the train-gold glossary ({len(glossary)} Latin->German pairs): **{n_cov}**")
    lines.append(f"- our entries with a scientific name but NO German name: {missing_german_in_pred}")
    lines.append("")

    base = score(dev_gold_all, pred, ids)
    lines.append(f"| variant | C1 | C1+C2b | Micro | sci F1 | ger F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(f"| flagship | {base['c1_macro_f1']:.4f} | {base['c2b_macro_f1']:.4f} | {base['micro_f1']:.4f} | "
                 f"{base['fields']['taxa.scientific_name']['f1']:.3f} | {base['fields']['taxa.german_name']['f1']:.3f} |")

    filled = copy.deepcopy(pred)
    n_filled = 0
    for z in dev_ids:
        n_filled += apply_german_glossary(filled.get(z, {}), glossary)
    m = score(dev_gold_all, filled, ids)
    lines.append(f"| + train-gold glossary fill ({n_filled} names) | {m['c1_macro_f1']:.4f} | {m['c2b_macro_f1']:.4f} | "
                 f"{m['micro_f1']:.4f} | {m['fields']['taxa.scientific_name']['f1']:.3f} | "
                 f"{m['fields']['taxa.german_name']['f1']:.3f} |")

    # Oracle: every fillable pair gets its gold German name (upper bound of ANY lookup).
    oracle = copy.deepcopy(pred)
    for z, pairs in addressable.items():
        for t in oracle.get(z, {}).get("taxa") or []:
            if isinstance(t, dict) and nrm(t.get("scientific_name")) in pairs:
                t["german_name"] = pairs[nrm(t.get("scientific_name"))]
    o = score(dev_gold_all, oracle, ids)
    lines.append(f"| + oracle fill ({n_addr} names; upper bound) | {o['c1_macro_f1']:.4f} | {o['c2b_macro_f1']:.4f} | "
                 f"{o['micro_f1']:.4f} | {o['fields']['taxa.scientific_name']['f1']:.3f} | "
                 f"{o['fields']['taxa.german_name']['f1']:.3f} |")
    lines.append("")

    # --------------------------------------------------------- C. text ceiling
    lines += ["## C. Text ceiling - are gold scientific names in the parsed text?\n"]
    cnt = Counter()
    for z in dev_ids:
        f = REPO_ROOT / f"data/parsed_text/dev_full/{z}_full.txt"
        if not f.exists():
            f = REPO_ROOT / f"data/parsed_text/dev_full/{z}.txt"
        text = nrm(f.read_text(encoding="utf-8", errors="ignore")) if f.exists() else ""
        for name in real_names(dev_gold_all[z], "scientific_name"):
            key = nrm(name)
            binomial = " ".join(key.split()[:2])
            if key in text:
                cnt["verbatim in full text"] += 1
                cnt["  ... inside first 16k chars (prompt proxy)" if key in text[:16000]
                    else "  ... only beyond 16k"] += 1
            elif len(binomial) > 3 and binomial in text:
                cnt["only as first two tokens (author suffix etc.)"] += 1
                cnt["  ... inside first 16k chars (prompt proxy)" if binomial in text[:16000]
                    else "  ... only beyond 16k"] += 1
            else:
                cnt["NOT in parsed text"] += 1
    lines.append("| where is the gold name? | labels |")
    lines.append("|---|---:|")
    for k, v in cnt.most_common():
        lines.append(f"| {k} | {v} |")
    lines.append("")

    # ------------------------------------------------------- D. near-duplicates
    lines += ["## D. Near-duplicates Dev-100 vs Train-908 (pipeline's own kNN index)\n"]
    train_text_dir = REPO_ROOT / "data/parsed_text/train"
    n_train_txt = sum(1 for z in train if (train_text_dir / f"{z}.txt").exists())
    retriever = TrainKNNRetriever(train, train_text_dir, bilingual_knn=True)
    pairs_out = []
    for z in dev_ids:
        f = REPO_ROOT / f"data/parsed_text/dev_full/{z}_full.txt"
        if not f.exists():
            f = REPO_ROOT / f"data/parsed_text/dev_full/{z}.txt"
        q = f.read_text(encoding="utf-8", errors="ignore")[:12000] if f.exists() else ""
        if not q:
            continue
        q_vec = retriever.vectorizer.transform([q])
        from sklearn.metrics.pairwise import cosine_similarity

        sims = cosine_similarity(q_vec, retriever.train_matrix).ravel()
        j = int(np.argmax(sims))
        tr = retriever.train_ids[j]
        pairs_out.append((float(sims[j]), z, tr))
    pairs_out.sort(reverse=True)
    top = np.asarray([c for c, _, _ in pairs_out])
    lines.append(f"Train texts available: {n_train_txt}/{len(train)}; Dev papers queried: {len(pairs_out)}")
    lines.append(f"- top-1 cosine > 0.95: **{int((top > 0.95).sum())}** papers")
    lines.append(f"- top-1 cosine > 0.90: {int((top > 0.90).sum())} papers; > 0.85: {int((top > 0.85).sum())}; "
                 f"median top-1: {np.median(top):.3f}")
    lines.append("")
    lines.append("| cosine | Dev paper | Dev title | Train title |")
    lines.append("|---:|---|---|---|")
    for c, z, tr in pairs_out[:8]:
        lines.append(f"| {c:.3f} | `{z}` | {dev_gold_all[z].get('bibtex_title', '')[:60]} | "
                     f"{train[tr].get('bibtex_title', '')[:60]} |")
    lines.append("")

    # ----------------------------------------------------------- E. gold noise
    lines += ["## E. Gold-noise stratification (audit table)\n"]
    audit_text = (REPO_ROOT / "docs/dev_100_paper_audit_table.md").read_text(encoding="utf-8")
    m_sec = re.search(r"## Flagged Papers.*?\n(.*?)(?:\n## |\Z)", audit_text, re.S)
    flagged: dict[str, str] = {}
    if m_sec:
        for line in m_sec.group(1).splitlines():
            mm = re.match(r"\|\s*`([A-Z0-9]{8})`\s*\|\s*`([^`]+)`", line)
            if mm:
                flagged[mm.group(1)] = mm.group(2)
    clean = ids - set(flagged)
    fl = ids & set(flagged)
    lines.append("| subset | papers | C1 | C1+C2b | Micro |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, sub in (("all", ids), ("audit-clean", clean), ("audit-flagged", fl)):
        m = score(dev_gold_all, pred, sub)
        lines.append(f"| {name} | {len(sub)} | {m['c1_macro_f1']:.4f} | {m['c2b_macro_f1']:.4f} | {m['micro_f1']:.4f} |")
    lines.append("")

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "diagnostic_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir / 'diagnostic_report.md'}")


if __name__ == "__main__":
    main()
