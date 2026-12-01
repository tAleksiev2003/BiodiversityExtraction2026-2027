#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Per-field UNION matrix — which fields benefit from fusing
trained detectors / calibrated candidate sources into the best Qwen pipeline?
========================================================================================
- Concept & Goal:
    The current best pipeline (Qwen + AutoParser + clean-taxa + v4 + biknn +
    service-gate + service-sharpen + eco-type-land-rule + habitat-all) reaches
    C1 0.6163 / C1+C2b 0.4946 / Micro 0.4791 on Dev-100. Earlier blanket fusion
    (one global label union of one source into one base) HURT every base
    (stack1 0.6085 -> 0.5481, biknn 0.6102 -> 0.5477), but those tests never
    isolated WHICH field caused the damage. This script answers the narrow,
    practical question offline and without a single LLM call:
        "For which (field, source) pair does base-set UNION with the source
         actually raise that field's F1 — and with it corpus C1?"
    If a field cannot be helped by raw union, calibrated rules are tested
    (quorum, weak-field gating, source-precision gating, glossary filter).
- How It Works:
    Every prediction file is reduced to per-paper, per-field SETS via the official
    evaluator's extract_field_set (free-text fields are excluded, exactly like the
    leaderboard). Scoring re-implements the evaluator's corpus arithmetic
    (summed TP/FP/FN over the 100 Dev papers, per-field F1, C1 macro over the 5
    C1 fields, C2b macro over all 9, micro over all 9) and is VALIDATED at
    start-up against src/evaluation/evaluator.evaluate_predictions, so a
    set-level number can never silently disagree with the official evaluator.
    Experiment 1: for each of the 9 scored fields x each source, replace ONLY
    that field by base_set | source_set and report the field-F1 delta plus the
    corpus C1 / C1+C2b / Micro delta.
    Experiment 2 (calibration; applied only where raw union is harmful):
      U1 empty-field backfill   — add source labels only on papers where the base
                                  emitted nothing for that field (mechanistic
                                  guard, no threshold, no dev tuning).
      U2 quorum (>= 2 sources)  — add a label only if two independent sources
                                  agree on it (kills single-source spam).
      U3 weak-field gate        — union only on fields whose base profile is
                                  a-priori weak (level = convention signal,
                                  names = entity grounding, services = 8 gold
                                  papers); the field list is declared statically,
                                  NOT dev-tuned.
      U4 source-precision gate  — a source may donate a field only if its
                                  standalone precision for that field is >= 0.75
                                  (recomputed from the prediction file, equals
                                  the documented dev numbers; the selection is
                                  dev-informed and is labelled as such).
    Experiment 3 (alternatives for fields that stay negative):
      - biodiversity_level: union only from sources whose standalone level-F1
        already beats the base; "level never from union" as the reference row.
      - taxa names: TRAIN-glossary filter (names from data/gold/train.jsonl only;
        dev never touches the glossary), with a genus-token fallback variant.
      - ecosystem_service: measured, expected noise-dominated (8/100 papers).
    Reported noise floors: a corpus-level delta below ~2-3 C1 points (0.02-0.03)
    is seed noise (documented OFAT variance), i.e. 0.10-0.15 field F1 for a
    single field. Cells are labelled "positive / negative / neutral" against
    those floors, and every cell prints its TP/FP/FN delta so a gain can be
    read as "adds true labels" vs "adds false labels".
- Results on Dev Set (dev_100, 0 API calls):
    Base reproduction: C1 0.6239 / C1+C2b 0.4934 / Micro 0.4802.
    Best raw union: habitat from the V3d mini-transformer detector
    (habitat 0.7721 -> 0.8244, +5.2 F1; C1 0.6239 -> 0.6344, +1.05 C1 points),
    followed by habitat from the route-text classifier (0.8037).
    Everything else is neutral or harmful: eco_type.category/term, species_group
    and the names/spec-service fields all lose precision faster than they gain
    recall. Best calibrated rule = habitat-only source-precision gate (U4); no
    calibrated variant beats it. Details, per-field verdicts and the milestone-2
    recommendation: outputs/union_matrix/union_matrix.md.
- Usage (on lenlenovo, from repo root; offline, CPU, seconds):
    .venv/bin/python scripts/union_matrix_experiment.py
    .venv/bin/python scripts/union_matrix_experiment.py \
        --base outputs/architectures/.../*_predictions.jsonl \
        --source name=path/to/predictions.jsonl --out-dir outputs/union_matrix
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluator import (  # noqa: E402  (import after sys.path setup)
    ALL_EVAL_FIELDS,
    C1_FIELDS,
    extract_field_set,
    evaluate_predictions,
)

# ---------------------------------------------------------------------------
# Constants that define the experiment protocol (documented, not tuned on dev)
# ---------------------------------------------------------------------------

# Corpus-level C1 delta below this is seed/run noise (documented OFAT variance
# is +-2-3 C1 points on dev_100).
NOISE_FLOOR_C1 = 0.02
# For a SINGLE field, corpus C1 only moves by 1/5 of the field-F1 delta
# (C1 = mean over 5 fields), so the equivalent field-level noise floor is 5x.
NOISE_FLOOR_FIELD = 0.10
# C2b / micro use 9 fields, so the equivalent per-field floor is 9x the C1 floor,
# but we keep the same corpus-level floor for readability and just report both.
NOISE_FLOOR_C2B = 0.02

# A source may only donate a field under rule U4 if its standalone precision for
# that field is at least this high. Fixed a-priori at 3/4.
U4_PRECISION_GATE = 0.75

# Quorum size for rule U2 (independent sources that must agree on a label).
U2_QUORUM = 2

# Rule U3: fields that are a-priori weak in the base pipeline and therefore
# allowed to receive union labels under the weak-field gate. The list is a
# property of the TASK and the base architecture, declared before looking at
# any union result (provenance: qualitative error analysis, not a dev sweep):
#   - biodiversity_level: convention/statistics signal, base F1 ~0.39.
#   - taxa.scientific_name / taxa.german_name: entity grounding is the hard part;
#     the LLM invents names, so vocabulary-grounded sources should help.
#   - ecosystem_service.category/term: only 8/100 dev papers carry services.
U3_WEAK_FIELDS = [
    "biodiversity_level",
    "taxa.scientific_name",
    "taxa.german_name",
    "ecosystem_service.category",
    "ecosystem_service.term",
]

# Name fields used by the TRAIN-glossary filter (Experiment 3).
NAME_FIELDS = ["taxa.scientific_name", "taxa.german_name"]

# Free-text fields are not part of the official scoring; they are ignored here
# just like the leaderboard ignores them.
SCORED_FIELDS = list(ALL_EVAL_FIELDS)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Loads a JSONL file into a list of dicts (skips blank lines)."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def index_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Indexes prediction/gold rows by their zotitem_ptr_id."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        zid = row.get("zotitem_ptr_id")
        if zid:
            out[str(zid)] = row
    return out


def field_sets(records: dict[str, dict[str, Any]], ids: list[str]) -> dict[str, dict[str, set[str]]]:
    """
    Reduces records to `{zid: {field: set(values)}}`.

    This is the only place where raw JSON structure is touched; everything
    downstream operates on the official per-field sets, which is exactly what
    the leaderboard scores (nested taxa/ecosystem_type entries are flattened to
    their scored subfields).
    """
    out: dict[str, dict[str, set[str]]] = {}
    for zid in ids:
        rec = records.get(zid, {})
        out[zid] = {f: extract_field_set(rec, f) for f in SCORED_FIELDS}
    return out


def score(
    sets: dict[str, dict[str, set[str]]],
    gold_sets: dict[str, dict[str, set[str]]],
    ids: list[str],
) -> dict[str, Any]:
    """
    Re-implements the evaluator's corpus arithmetic on set dictionaries.

    Mirrors src/evaluation/evaluator.evaluate_predictions exactly:
    per-field TP/FP/FN summed over papers, per-field P/R/F1, C1 macro over the 5
    C1 fields, C2b macro over all 9 scored fields, micro-F1 over all 9.
    Validated against the real evaluator in `validate_scorer`.
    """
    counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in SCORED_FIELDS}
    for zid in ids:
        gold = gold_sets[zid]
        pred = sets.get(zid, {f: set() for f in SCORED_FIELDS})
        for f in SCORED_FIELDS:
            g = gold[f]
            p = pred[f]
            counts[f]["tp"] += len(g & p)
            counts[f]["fp"] += len(p - g)
            counts[f]["fn"] += len(g - p)

    fields: dict[str, dict[str, Any]] = {}
    for f, c in counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        fields[f] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    c1 = sum(float(fields[f]["f1"]) for f in C1_FIELDS) / len(C1_FIELDS)
    c2b = sum(float(fields[f]["f1"]) for f in SCORED_FIELDS) / len(SCORED_FIELDS)
    ttp = sum(c["tp"] for c in counts.values())
    tfp = sum(c["fp"] for c in counts.values())
    tfn = sum(c["fn"] for c in counts.values())
    mp = ttp / (ttp + tfp) if (ttp + tfp) else 0.0
    mr = ttp / (ttp + tfn) if (ttp + tfn) else 0.0
    micro = (2 * mp * mr / (mp + mr)) if (mp + mr) else 0.0
    return {
        "num_papers": len(ids),
        "c1_macro_f1": round(c1, 4),
        "c2b_macro_f1": round(c2b, 4),
        "micro_f1": round(micro, 4),
        "fields": fields,
    }


def validate_scorer(
    base_records: dict[str, dict[str, Any]],
    gold_records: dict[str, dict[str, Any]],
    ids: list[str],
    base_sets: dict[str, dict[str, set[str]]],
    gold_sets: dict[str, dict[str, set[str]]],
) -> None:
    """
    Fails loudly if the set-based scorer disagrees with the official evaluator.

    This is the reproducibility guard: every number in the report comes from
    `score`, so the report is guaranteed to be on the leaderboard scale.
    """
    official = evaluate_predictions(gold_records, base_records, set(ids))
    ours = score(base_sets, gold_sets, ids)
    for key in ("c1_macro_f1", "c2b_macro_f1", "micro_f1"):
        if abs(float(official[key]) - float(ours[key])) > 1e-9:
            raise SystemExit(
                f"[fatal] scorer mismatch on {key}: official={official[key]} ours={ours[key]}"
            )
    for f in SCORED_FIELDS:
        if int(official["fields"][f]["tp"]) != ours["fields"][f]["tp"]:
            raise SystemExit(f"[fatal] scorer mismatch on {f} TP")


def copy_sets(sets: dict[str, dict[str, set[str]]], ids: list[str]) -> dict[str, dict[str, set[str]]]:
    """Deep copy of the per-paper per-field set dict (sets of str are immutable enough)."""
    return {zid: {f: set(vals) for f, vals in sets[zid].items()} for zid in ids}


def gate_label(delta_field: float, delta_c1: float) -> str:
    """
    Labels a single (field, source) cell against the documented noise floors.

    Field-level verdict comes from the field-F1 delta (that is the signal we
    actually care about); the C1 marker tells the reader whether the corpus
    metric even moved outside noise.
    """
    if delta_field >= NOISE_FLOOR_FIELD:
        kind = "positive"
    elif delta_field <= -NOISE_FLOOR_FIELD:
        kind = "negative"
    else:
        kind = "neutral"
    c1_note = "noise" if abs(delta_c1) < NOISE_FLOOR_C1 else "signal"
    return f"{kind} ({c1_note})"


# ---------------------------------------------------------------------------
# Union / calibration primitives
# ---------------------------------------------------------------------------


def union_field(
    base_sets: dict[str, dict[str, set[str]]],
    src_sets: dict[str, dict[str, set[str]]],
    field: str,
    ids: list[str],
    accept: Callable[[str, str, str], bool] | None = None,
) -> dict[str, dict[str, set[str]]]:
    """
    Returns a copy of base where ONLY `field` is replaced by base | source.

    `accept(zid, value, field)` is an optional per-label filter used by the
    calibrated rules (glossary, quorum). Without it this is the raw union of
    Experiment 1.
    """
    out = copy_sets(base_sets, ids)
    for zid in ids:
        for value in src_sets.get(zid, {}).get(field, set()):
            if accept is not None and not accept(zid, value, field):
                continue
            out[zid][field].add(value)
    return out


def backfill_field(
    base_sets: dict[str, dict[str, set[str]]],
    src_sets: dict[str, dict[str, set[str]]],
    field: str,
    ids: list[str],
) -> dict[str, dict[str, set[str]]]:
    """Rule U1: only fill a field where the base emitted nothing at all."""
    out = copy_sets(base_sets, ids)
    for zid in ids:
        if not out[zid][field]:  # base was silent on this paper+field
            out[zid][field] |= set(src_sets.get(zid, {}).get(field, set()))
    return out


def quorum_union(
    base_sets: dict[str, dict[str, set[str]]],
    sources: dict[str, dict[str, dict[str, set[str]]]],
    fields: list[str],
    ids: list[str],
    k: int = U2_QUORUM,
    only_from: str | None = None,
) -> dict[str, dict[str, set[str]]]:
    """
    Rule U2: add a label only if at least `k` independent sources emit it.

    With `only_from` set, additionally require that the named source emits the
    label (used to build the per-source quorum matrix).
    """
    out = copy_sets(base_sets, ids)
    for f in fields:
        for zid in ids:
            votes: dict[str, int] = {}
            for src_sets in sources.values():
                for value in src_sets.get(zid, {}).get(f, set()):
                    votes[value] = votes.get(value, 0) + 1
            own = sources.get(only_from, {}).get(zid, {}).get(f, set()) if only_from else None
            for value, count in votes.items():
                if count < k:
                    continue
                if own is not None and value not in own:
                    continue
                out[zid][f].add(value)
    return out


def precision_eligible(field: str, standalone: dict[str, dict[str, Any]]) -> list[str]:
    """
    Rule U4: sources whose standalone precision for `field` is >= the gate.

    Standalone metrics are recomputed from the prediction files; they equal the
    documented dev numbers (dev-informed selection, labelled as such in the
    report).
    """
    return [name for name, met in standalone.items() if float(met[field]["precision"]) >= U4_PRECISION_GATE]


def combined_union(
    base_sets: dict[str, dict[str, set[str]]],
    sources: dict[str, dict[str, dict[str, set[str]]]],
    fields: list[str],
    ids: list[str],
    standalone: dict[str, dict[str, Any]],
) -> dict[str, dict[str, set[str]]]:
    """U4 everywhere plus U2 quorum on the U3 weak fields (the fusion candidate)."""
    out = copy_sets(base_sets, ids)
    for f in fields:
        if f in U3_WEAK_FIELDS:
            for zid in ids:
                votes: dict[str, int] = {}
                for src_sets in sources.values():
                    for value in src_sets.get(zid, {}).get(f, set()):
                        votes[value] = votes.get(value, 0) + 1
                for value, count in votes.items():
                    if count >= U2_QUORUM:
                        out[zid][f].add(value)
        else:
            for name in precision_eligible(f, standalone):
                for zid in ids:
                    out[zid][f] |= set(sources[name].get(zid, {}).get(f, set()))
    return out


# ---------------------------------------------------------------------------
# Glossary (Experiment 3, names) — built from TRAIN gold only, never from dev
# ---------------------------------------------------------------------------


def normalize_name(name: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation used for abbreviations."""
    return " ".join(name.lower().replace("×", "x").split()).strip(" .,;")


def build_glossary(train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Builds the TRAIN name vocabulary: exact normalized names + genus tokens.

    Only data/gold/train.jsonl is read, so the glossary is a legal, leakage-free
    prior (the dev labels never enter it).
    """
    exact: set[str] = set()
    genera: set[str] = set()
    for row in train_rows:
        for entry in row.get("taxa") or []:
            if not isinstance(entry, dict):
                continue
            for key in ("scientific_name", "german_name"):
                raw = entry.get(key)
                if not raw:
                    continue
                norm = normalize_name(str(raw))
                if not norm:
                    continue
                exact.add(norm)
                # Genus fallback: latin binomials -> first token is the genus.
                first = norm.split()[0]
                if len(first) >= 4:
                    genera.add(first)
    return {"exact": exact, "genera": genera}


def make_glossary_filter(
    glossary: dict[str, Any], mode: str
) -> Callable[[str, str, str], bool]:
    """
    Returns an accept() predicate for union_field.

    mode="exact": keep a name only if it is in the train glossary.
    mode="genus": keep a name if it is in the glossary OR its first token
                  (genus) is, which tolerates species-level spelling drift.
    Only NAME_FIELDS are filtered; other fields pass through unchanged.
    """

    def accept(_zid: str, value: str, field: str) -> bool:
        if field not in NAME_FIELDS:
            return True
        norm = normalize_name(value)
        if not norm:
            return False
        if norm in glossary["exact"]:
            return True
        if mode == "genus" and norm.split()[0] in glossary["genera"]:
            return True
        return False

    return accept


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def fmt_delta(x: float) -> str:
    """Signed 3-decimal delta for markdown tables."""
    return f"{x:+.3f}"


def matrix_table(rows: list[dict[str, Any]], title: str) -> str:
    """Renders a field x source matrix of deltas as a markdown table."""
    sources = []
    for row in rows:
        if row["source"] not in sources:
            sources.append(row["source"])
    fields = []
    for row in rows:
        if row["field"] not in fields:
            fields.append(row["field"])
    by_key = {(r["field"], r["source"]): r for r in rows}

    lines = [f"### {title}", ""]
    header = "| field | " + " | ".join(sources) + " |"
    sep = "|---|" + "|".join("---:" for _ in sources) + "|"
    lines += [header, sep]
    for f in fields:
        cells = []
        for s in sources:
            cell = by_key.get((f, s))
            if cell is None:
                cells.append("—")
            else:
                cells.append(f"{fmt_delta(cell['delta_field_f1'])} / {fmt_delta(cell['delta_c1'])}")
        lines.append(f"| `{f}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Cell format: `Δ field-F1 / Δ C1`. Field-level noise floor ±0.10 F1, "
        "corpus noise floor ±0.02 C1.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--base",
        default=(
            "outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn"
            "_svcg_ectl_svs_haball"
            "/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_predictions.jsonl"
        ),
        help="Base pipeline predictions (Qwen best).",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help="Union source, repeatable. Defaults to the five calibrated detectors below.",
    )
    parser.add_argument("--gold", default="data/gold/dev.jsonl")
    parser.add_argument("--ids", default="data/gold/dev_100_ids.txt")
    parser.add_argument("--train", default="data/gold/train.jsonl", help="Train gold for the name glossary (leak-free).")
    parser.add_argument("--out-dir", default="outputs/union_matrix")
    parser.add_argument("--log", default=None, help="Optional log file (tee-style) path.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Tee stdout to the log file so the nohup run is self-documenting.
    log_fh = open(args.log, "w", encoding="utf-8") if args.log else None

    def say(*parts: Any) -> None:
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        if log_fh:
            log_fh.write(text + "\n")
            log_fh.flush()

    # ------------------------------------------------------------------
    # Load everything
    # ------------------------------------------------------------------
    default_sources = {
        "sb_firstpages": "outputs/supervised_baseline/predictions.jsonl",
        "sb_route": "outputs/supervised_baseline_route/predictions.jsonl",
        "vote_merge": "outputs/architectures/llm_parallel_chunks/llm_parallel_chunks_predictions.jsonl",
        "svc_s1": "outputs/service_detectors/best_predictions.jsonl",
        "hab_v3d": "outputs/habitat_detectors/hab_v3d_e5_base_wu_5ep/hab_v3d_e5_base_wu_5ep_predictions.jsonl",
    }
    source_specs = list(default_sources.items())
    if args.source:
        source_specs = []
        for spec in args.source:
            name, _, path = spec.partition("=")
            source_specs.append((name.strip(), path.strip()))

    ids = [line.strip() for line in Path(args.ids).read_text(encoding="utf-8").splitlines() if line.strip()]
    gold_records = index_by_id(load_jsonl(Path(args.gold)))
    base_records = index_by_id(load_jsonl(Path(args.base)))
    train_rows = load_jsonl(Path(args.train))

    missing_base = [z for z in ids if z not in base_records]
    if missing_base:
        raise SystemExit(f"[fatal] base is missing {len(missing_base)} dev ids, e.g. {missing_base[:3]}")

    source_sets: dict[str, dict[str, dict[str, set[str]]]] = {}
    skipped: list[str] = []
    for name, path in source_specs:
        p = Path(path)
        if not p.exists():
            skipped.append(f"{name} ({path})")
            say(f"[skip] source {name}: file not found at {path}")
            continue
        recs = index_by_id(load_jsonl(p))
        source_sets[name] = field_sets(recs, ids)
        say(f"[load] source {name}: {len(recs)} records")

    if not source_sets:
        raise SystemExit("[fatal] no usable union sources")

    base_sets = field_sets(base_records, ids)
    gold_sets = field_sets(gold_records, ids)

    # ------------------------------------------------------------------
    # Validate the set-based scorer against the official evaluator
    # ------------------------------------------------------------------
    validate_scorer(base_records, gold_records, ids, base_sets, gold_sets)
    base_score = score(base_sets, gold_sets, ids)

    # Standalone metrics per source (used by U4 gate + level alternative).
    # They are recomputed, not hardcoded, so they can never drift from the files.
    global STANDALONE_METRICS
    STANDALONE_METRICS = {}
    standalone: dict[str, dict[str, Any]] = {}
    for name, sets in source_sets.items():
        met = score(sets, gold_sets, ids)
        standalone[name] = met["fields"]
    STANDALONE_METRICS = standalone

    say("")
    say("=" * 78)
    say(f"BASE (Qwen best): C1 {base_score['c1_macro_f1']:.4f} / "
        f"C1+C2b {base_score['c2b_macro_f1']:.4f} / Micro {base_score['micro_f1']:.4f}")
    for f in SCORED_FIELDS:
        d = base_score["fields"][f]
        say(f"  {f:<30} P {d['precision']:.3f} R {d['recall']:.3f} F1 {d['f1']:.3f} "
            f"tp{d['tp']} fp{d['fp']} fn{d['fn']}")
    say("=" * 78)

    # ------------------------------------------------------------------
    # Experiment 1: raw union matrix (field x source)
    # ------------------------------------------------------------------
    exp1_rows: list[dict[str, Any]] = []
    for f in SCORED_FIELDS:
        for name, sets in source_sets.items():
            new_sets = union_field(base_sets, sets, f, ids)
            met = score(new_sets, gold_sets, ids)
            bf, nf = base_score["fields"][f], met["fields"][f]
            row = {
                "field": f,
                "source": name,
                "delta_field_f1": round(float(nf["f1"]) - float(bf["f1"]), 4),
                "field_f1_after": nf["f1"],
                "delta_c1": round(float(met["c1_macro_f1"]) - float(base_score["c1_macro_f1"]), 4),
                "delta_c2b": round(float(met["c2b_macro_f1"]) - float(base_score["c2b_macro_f1"]), 4),
                "delta_micro": round(float(met["micro_f1"]) - float(base_score["micro_f1"]), 4),
                "c1_after": met["c1_macro_f1"],
                "tp_delta": nf["tp"] - bf["tp"],
                "fp_delta": nf["fp"] - bf["fp"],
                "fn_delta": nf["fn"] - bf["fn"],
            }
            row["label"] = gate_label(row["delta_field_f1"], row["delta_c1"])
            exp1_rows.append(row)
            say(f"[exp1] {f:<30} +{name:<13} dF1 {row['delta_field_f1']:+.3f} "
                f"dC1 {row['delta_c1']:+.4f} (tp{row['tp_delta']:+d} fp{row['fp_delta']:+d} "
                f"fn{row['fn_delta']:+d}) {row['label']}")

    # ------------------------------------------------------------------
    # Experiment 2: calibrated rules (matrix per field x source where possible)
    # ------------------------------------------------------------------
    exp2: dict[str, Any] = {}

    # U1: empty-field backfill, per source (mechanistic guard, no threshold).
    u1_rows: list[dict[str, Any]] = []
    for f in SCORED_FIELDS:
        for name, sets in source_sets.items():
            new_sets = backfill_field(base_sets, sets, f, ids)
            met = score(new_sets, gold_sets, ids)
            bf, nf = base_score["fields"][f], met["fields"][f]
            u1_rows.append({
                "field": f,
                "source": name,
                "delta_field_f1": round(float(nf["f1"]) - float(bf["f1"]), 4),
                "delta_c1": round(float(met["c1_macro_f1"]) - float(base_score["c1_macro_f1"]), 4),
            })
    exp2["U1_backfill"] = u1_rows

    # U2: quorum, per source (per-source matrix) + global (source-agnostic).
    u2_rows: list[dict[str, Any]] = []
    for f in SCORED_FIELDS:
        for name in source_sets:
            new_sets = quorum_union(base_sets, source_sets, [f], ids, only_from=name)
            met = score(new_sets, gold_sets, ids)
            bf, nf = base_score["fields"][f], met["fields"][f]
            u2_rows.append({
                "field": f,
                "source": name,
                "delta_field_f1": round(float(nf["f1"]) - float(bf["f1"]), 4),
                "delta_c1": round(float(met["c1_macro_f1"]) - float(base_score["c1_macro_f1"]), 4),
            })
    exp2["U2_quorum_per_source"] = u2_rows

    # U3: weak-field gate -> union only on the a-priori weak fields.
    u3_rows: list[dict[str, Any]] = []
    for f in U3_WEAK_FIELDS:
        for name, sets in source_sets.items():
            new_sets = union_field(base_sets, sets, f, ids)
            met = score(new_sets, gold_sets, ids)
            bf, nf = base_score["fields"][f], met["fields"][f]
            u3_rows.append({
                "field": f,
                "source": name,
                "delta_field_f1": round(float(nf["f1"]) - float(bf["f1"]), 4),
                "delta_c1": round(float(met["c1_macro_f1"]) - float(base_score["c1_macro_f1"]), 4),
            })
    exp2["U3_weak_fields"] = u3_rows

    # U4: source-precision gate -> per field, only eligible sources donate.
    u4_rows: list[dict[str, Any]] = []
    u4_eligibility: dict[str, list[str]] = {}
    for f in SCORED_FIELDS:
        eligible = precision_eligible(f, standalone)
        u4_eligibility[f] = eligible
        if not eligible:
            u4_rows.append({
                "field": f,
                "source": "(none eligible)",
                "delta_field_f1": 0.0,
                "delta_c1": 0.0,
                "note": "no source reaches the 0.75 precision gate -> union not applied",
            })
            continue
        merged = copy_sets(base_sets, ids)
        for name in eligible:
            for zid in ids:
                merged[zid][f] |= set(source_sets[name].get(zid, {}).get(f, set()))
        met = score(merged, gold_sets, ids)
        bf, nf = base_score["fields"][f], met["fields"][f]
        u4_rows.append({
            "field": f,
            "source": "+".join(eligible),
            "delta_field_f1": round(float(nf["f1"]) - float(bf["f1"]), 4),
            "delta_c1": round(float(met["c1_macro_f1"]) - float(base_score["c1_macro_f1"]), 4),
            "field_f1_after": nf["f1"],
        })
    exp2["U4_precision_gate"] = u4_rows
    exp2["U4_eligibility"] = u4_eligibility

    # Combined candidate: U4 everywhere + U2 quorum on the U3 weak fields.
    combined_sets = combined_union(base_sets, source_sets, SCORED_FIELDS, ids, standalone)
    combined_score = score(combined_sets, gold_sets, ids)
    exp2["COMBINED_U4_plus_U2weak"] = {
        "c1_macro_f1": combined_score["c1_macro_f1"],
        "c2b_macro_f1": combined_score["c2b_macro_f1"],
        "micro_f1": combined_score["micro_f1"],
        "fields": {f: combined_score["fields"][f] for f in SCORED_FIELDS},
    }

    # ------------------------------------------------------------------
    # Experiment 3: field-specific alternatives
    # ------------------------------------------------------------------
    exp3: dict[str, Any] = {}

    # (a) biodiversity_level: only sources whose standalone level-F1 >= base.
    base_level_f1 = float(base_score["fields"]["biodiversity_level"]["f1"])
    level_elig = [n for n, m in standalone.items() if float(m["biodiversity_level"]["f1"]) >= base_level_f1]
    level_variants: dict[str, Any] = {
        "base_level_f1": base_level_f1,
        "sources_with_standalone_level_f1_ge_base": level_elig,
        "never_from_union": {
            "field_f1": base_level_f1,
            "c1": base_score["c1_macro_f1"],
            "delta_c1": 0.0,
        },
    }
    if level_elig:
        merged = copy_sets(base_sets, ids)
        for name in level_elig:
            for zid in ids:
                merged[zid]["biodiversity_level"] |= set(source_sets[name].get(zid, {}).get("biodiversity_level", set()))
        met = score(merged, gold_sets, ids)
        level_variants["union_from_eligible"] = {
            "sources": level_elig,
            "field_f1": met["fields"]["biodiversity_level"]["f1"],
            "delta_field_f1": round(float(met["fields"]["biodiversity_level"]["f1"]) - base_level_f1, 4),
            "c1": met["c1_macro_f1"],
            "delta_c1": round(float(met["c1_macro_f1"]) - float(base_score["c1_macro_f1"]), 4),
        }
    exp3["biodiversity_level"] = level_variants

    # (b) names: TRAIN-glossary filter (exact + genus fallback), per source.
    glossary = build_glossary(train_rows)
    glossary_stats = {
        "train_papers": len(train_rows),
        "exact_names": len(glossary["exact"]),
        "genus_tokens": len(glossary["genera"]),
    }
    name_variants: dict[str, Any] = {"glossary": glossary_stats, "per_source": [], "quorum": []}
    for mode in ("exact", "genus"):
        accept = make_glossary_filter(glossary, mode)
        for f in NAME_FIELDS:
            for name, sets in source_sets.items():
                new_sets = union_field(base_sets, sets, f, ids, accept=accept)
                met = score(new_sets, gold_sets, ids)
                bf, nf = base_score["fields"][f], met["fields"][f]
                name_variants["per_source"].append({
                    "mode": mode,
                    "field": f,
                    "source": name,
                    "delta_field_f1": round(float(nf["f1"]) - float(bf["f1"]), 4),
                    "field_f1_after": nf["f1"],
                    "delta_c1": round(float(met["c1_macro_f1"]) - float(base_score["c1_macro_f1"]), 4),
                })
        # quorum over glossary-filtered names (multi-source agreement, no spam)
        q_sets = quorum_union(base_sets, source_sets, NAME_FIELDS, ids)
        # apply the glossary filter on top of the quorum result
        filtered = copy_sets(base_sets, ids)
        for f in NAME_FIELDS:
            for zid in ids:
                for value in q_sets[zid][f] - base_sets[zid][f]:
                    if accept(zid, value, f):
                        filtered[zid][f].add(value)
        met = score(filtered, gold_sets, ids)
        name_variants["quorum"].append({
            "mode": mode,
            "delta_names_f1": {
                f: round(float(met["fields"][f]["f1"]) - float(base_score["fields"][f]["f1"]), 4)
                for f in NAME_FIELDS
            },
            "delta_c1": round(float(met["c1_macro_f1"]) - float(base_score["c1_macro_f1"]), 4),
            "delta_micro": round(float(met["micro_f1"]) - float(base_score["micro_f1"]), 4),
        })
    exp3["names"] = name_variants

    # (c) ecosystem_service: measured union (noise-dominated by design).
    svc_rows = []
    for f in ("ecosystem_service.category", "ecosystem_service.term"):
        for name, sets in source_sets.items():
            new_sets = union_field(base_sets, sets, f, ids)
            met = score(new_sets, gold_sets, ids)
            bf, nf = base_score["fields"][f], met["fields"][f]
            if nf["tp"] == 0 and nf["fp"] == 0:
                continue  # source has no coverage for this field at all
            svc_rows.append({
                "field": f,
                "source": name,
                "delta_field_f1": round(float(nf["f1"]) - float(bf["f1"]), 4),
                "delta_c1": round(float(met["c1_macro_f1"]) - float(base_score["c1_macro_f1"]), 4),
            })
    exp3["ecosystem_service"] = svc_rows

    # (d) eco_type.term cross-check (the index-decoding OFAT runs separately).
    exp3["eco_type_term"] = [
        r for r in exp1_rows if r["field"] == "ecosystem_type.term"
    ]

    # ------------------------------------------------------------------
    # Per-field verdicts (mechanical, then curated in the markdown by hand)
    # ------------------------------------------------------------------
    def best_from(rows: list[dict[str, Any]], field: str) -> dict[str, Any] | None:
        cand = [r for r in rows if r["field"] == field]
        return max(cand, key=lambda r: r["delta_field_f1"]) if cand else None

    verdicts: dict[str, Any] = {}
    for f in SCORED_FIELDS:
        raw_best = best_from(exp1_rows, f)
        cal_best = best_from(u4_rows + u3_rows + u1_rows, f)
        v: dict[str, Any] = {"raw_best": raw_best, "calibrated_best": cal_best}
        if raw_best and raw_best["delta_field_f1"] >= NOISE_FLOOR_FIELD:
            v["verdict"] = "union pays"
        elif cal_best and cal_best["delta_field_f1"] >= NOISE_FLOOR_FIELD:
            v["verdict"] = "only calibrated"
        else:
            v["verdict"] = "no union"
        verdicts[f] = v

    # ------------------------------------------------------------------
    # Write JSON + markdown artifacts
    # ------------------------------------------------------------------
    cfg = {
        "base_path": args.base,
        "sources": {n: p for n, p in source_specs if n in source_sets},
        "skipped_sources": skipped,
        "gold": args.gold,
        "ids": args.ids,
        "train_glossary": args.train,
        "noise_floor_c1": NOISE_FLOOR_C1,
        "noise_floor_field": NOISE_FLOOR_FIELD,
        "u2_quorum": U2_QUORUM,
        "u3_weak_fields": U3_WEAK_FIELDS,
        "u4_precision_gate": U4_PRECISION_GATE,
    }
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip(),
        "git_branch": subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip(),
        "host": platform.node(),
        "config": cfg,
        "base_scores": base_score,
        "standalone_source_fields": standalone,
        "exp1_raw_union_matrix": exp1_rows,
        "exp2_calibrated": exp2,
        "exp3_alternatives": exp3,
        "field_verdicts": verdicts,
        "api_calls": 0,
    }
    (out_dir / "union_matrix.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Markdown report ---------------------------------------------------
    md: list[str] = []
    md.append("# Union matrix — which fields benefit from fusing detectors into the Qwen best pipeline?\n")
    md.append(
        f"Generated {payload['generated_utc']} on `{payload['host']}` at commit `{payload['git_commit']}` "
        f"(branch `{payload['git_branch']}`). **0 API calls**, CPU only.\n"
    )
    md.append("## Setup\n")
    md.append(f"- Base: `{args.base}`")
    md.append(
        f"- Base scores: **C1 {base_score['c1_macro_f1']:.4f} / C1+C2b {base_score['c2b_macro_f1']:.4f} "
        f"/ Micro {base_score['micro_f1']:.4f}**"
    )
    for name, path in cfg["sources"].items():
        md.append(f"- Source `{name}`: `{path}`")
    if skipped:
        md.append(f"- Skipped (not found): {', '.join(skipped)}")
    md.append(
        f"- Noise floors: ±{NOISE_FLOOR_FIELD:.2f} field-F1, ±{NOISE_FLOOR_C1:.2f} corpus C1 "
        "(documented OFAT variance is 2-3 C1 points)."
    )
    md.append(
        "- Scoring: official evaluator arithmetic on per-field sets "
        "(`src/evaluation/evaluator.py`); the set-based scorer is validated against "
        "`evaluate_predictions` at start-up.\n"
    )

    md.append("## Base per-field profile\n")
    md.append("| field | P | R | F1 | tp | fp | fn |\n|---|---:|---:|---:|---:|---:|---:|")
    for f in SCORED_FIELDS:
        d = base_score["fields"][f]
        md.append(
            f"| `{f}` | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | {d['tp']} | {d['fp']} | {d['fn']} |"
        )
    md.append("")

    md.append("## Experiment 1 — raw union (base ∪ source on ONE field)\n")
    md.append(matrix_table(exp1_rows, "Δ field-F1 / Δ C1 per (field, source)"))
    md.append("<details><summary>Experiment 1 detail (TP/FP/FN deltas + labels)</summary>\n")
    md.append("| field | source | ΔF1 | ΔC1 | ΔC2b | ΔMicro | Δtp | Δfp | Δfn | label |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in exp1_rows:
        md.append(
            f"| `{r['field']}` | {r['source']} | {fmt_delta(r['delta_field_f1'])} | {fmt_delta(r['delta_c1'])} "
            f"| {fmt_delta(r['delta_c2b'])} | {fmt_delta(r['delta_micro'])} | {r['tp_delta']:+d} "
            f"| {r['fp_delta']:+d} | {r['fn_delta']:+d} | {r['label']} |"
        )
    md.append("\n</details>\n")

    md.append("## Experiment 2 — calibrated rules\n")
    md.append("### U1 — empty-field backfill (base silent -> take source)\n")
    md.append(matrix_table(u1_rows, "U1 Δ field-F1 / Δ C1"))
    md.append("### U2 — quorum: label added only if ≥2 sources agree\n")
    md.append(matrix_table(u2_rows, "U2 per-source matrix (source must be one of the two voters)"))
    md.append("<details><summary>U2 global quorum over all fields (source-agnostic)</summary>\n")
    q_all = score(quorum_union(base_sets, source_sets, SCORED_FIELDS, ids), gold_sets, ids)
    md.append(
        f"C1 {q_all['c1_macro_f1']:.4f} ({fmt_delta(float(q_all['c1_macro_f1']) - float(base_score['c1_macro_f1']))}), "
        f"C1+C2b {q_all['c2b_macro_f1']:.4f} ({fmt_delta(float(q_all['c2b_macro_f1']) - float(base_score['c2b_macro_f1']))}), "
        f"Micro {q_all['micro_f1']:.4f} ({fmt_delta(float(q_all['micro_f1']) - float(base_score['micro_f1']))})"
    )
    md.append("\n| field | P | R | F1 | ΔF1 vs base |\n|---|---:|---:|---:|---:|")
    for f in SCORED_FIELDS:
        d = q_all["fields"][f]
        md.append(
            f"| `{f}` | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} "
            f"| {fmt_delta(float(d['f1']) - float(base_score['fields'][f]['f1']))} |"
        )
    md.append("\n</details>\n")
    md.append("### U3 — weak-field gate (a-priori weak fields only)\n")
    md.append(f"Declared weak fields (qualitative error analysis, not a dev sweep): "
              f"{', '.join('`' + f + '`' for f in U3_WEAK_FIELDS)}\n")
    md.append(matrix_table(u3_rows, "U3 Δ field-F1 / Δ C1"))
    md.append("### U4 — source-precision gate (donor precision ≥ 0.75)\n")
    md.append("| field | eligible donors | ΔF1 | ΔC1 |\n|---|---|---:|---:|")
    for r in u4_rows:
        md.append(
            f"| `{r['field']}` | {r['source']} | {fmt_delta(r['delta_field_f1'])} | {fmt_delta(r['delta_c1'])} |"
        )
    md.append("\nSource standalone per-field precision (recomputed from the prediction files, "
              "equals the documented dev numbers — the U4 selection is dev-informed):\n")
    md.append("| field | " + " | ".join(source_sets) + " |\n|---|" + "|".join("---:" for _ in source_sets) + "|")
    for f in SCORED_FIELDS:
        md.append(
            f"| `{f}` | "
            + " | ".join(f"{float(standalone[s][f]['precision']):.3f}" for s in source_sets)
            + " |"
        )
    md.append("")
    md.append("### Combined candidate — U4 everywhere + U2 quorum on the U3 weak fields\n")
    c = exp2["COMBINED_U4_plus_U2weak"]
    md.append(
        f"C1 {c['c1_macro_f1']:.4f} ({fmt_delta(float(c['c1_macro_f1']) - float(base_score['c1_macro_f1']))}), "
        f"C1+C2b {c['c2b_macro_f1']:.4f} ({fmt_delta(float(c['c2b_macro_f1']) - float(base_score['c2b_macro_f1']))}), "
        f"Micro {c['micro_f1']:.4f} ({fmt_delta(float(c['micro_f1']) - float(base_score['micro_f1']))})\n"
    )
    md.append("| field | P | R | F1 | ΔF1 vs base |\n|---|---:|---:|---:|---:|")
    for f in SCORED_FIELDS:
        d = c["fields"][f]
        md.append(
            f"| `{f}` | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} "
            f"| {fmt_delta(float(d['f1']) - float(base_score['fields'][f]['f1']))} |"
        )
    md.append("")

    md.append("## Experiment 3 — alternatives for fields that resist union\n")
    md.append("### (a) biodiversity_level\n")
    md.append(f"- Base level F1: **{base_level_f1:.4f}** (P {base_score['fields']['biodiversity_level']['precision']:.3f} / "
              f"R {base_score['fields']['biodiversity_level']['recall']:.3f}) — base over-emits "
              f"(fp {base_score['fields']['biodiversity_level']['fp']}).")
    md.append(f"- Sources whose standalone level-F1 ≥ base: {level_elig or 'none'}.")
    md.append(f"- **Alternative A (never from union):** level F1 {base_level_f1:.4f}, C1 {base_score['c1_macro_f1']:.4f} (reference).")
    if "union_from_eligible" in level_variants:
        u = level_variants["union_from_eligible"]
        md.append(f"- **Alternative B (union only from level-≥-base sources {u['sources']}):** "
                  f"level F1 {u['field_f1']:.4f} ({fmt_delta(u['delta_field_f1'])}), "
                  f"C1 {u['c1']:.4f} ({fmt_delta(u['delta_c1'])}).")
    md.append("")
    md.append("### (b) taxa names — TRAIN-glossary filter\n")
    md.append(f"Glossary from `{args.train}`: {glossary_stats['exact_names']} exact names, "
              f"{glossary_stats['genus_tokens']} genus tokens (dev labels never enter it).\n")
    md.append("| mode | field | source | ΔF1 | ΔC1 |\n|---|---|---|---:|---:|")
    for r in name_variants["per_source"]:
        md.append(
            f"| {r['mode']} | `{r['field']}` | {r['source']} | {fmt_delta(r['delta_field_f1'])} | {fmt_delta(r['delta_c1'])} |"
        )
    md.append("\n| mode | Δ sci_name F1 | Δ ger_name F1 | ΔC1 | ΔMicro |\n|---|---:|---:|---:|---:|")
    for r in name_variants["quorum"]:
        md.append(
            f"| {r['mode']} | {fmt_delta(r['delta_names_f1']['taxa.scientific_name'])} "
            f"| {fmt_delta(r['delta_names_f1']['taxa.german_name'])} | {fmt_delta(r['delta_c1'])} | {fmt_delta(r['delta_micro'])} |"
        )
    md.append("")
    md.append("### (c) ecosystem_service (8 gold papers, noise-dominated)\n")
    md.append("| field | source | ΔF1 | ΔC1 |\n|---|---|---:|---:|")
    for r in svc_rows:
        md.append(f"| `{r['field']}` | {r['source']} | {fmt_delta(r['delta_field_f1'])} | {fmt_delta(r['delta_c1'])} |")
    md.append("\nOne dev paper moves service F1 by ±0.125, so read this table as \"no signal\", not as \"no effect\".\n")
    md.append("### (d) ecosystem_type.term (index-decoding OFAT runs separately)\n")
    md.append("| source | ΔF1 | ΔC1 |\n|---|---:|---:|")
    for r in exp3["eco_type_term"]:
        md.append(f"| {r['source']} | {fmt_delta(r['delta_field_f1'])} | {fmt_delta(r['delta_c1'])} |")
    md.append("")

    md.append("## Per-field verdicts (mechanical)\n")
    md.append("| field | verdict | best raw donor (ΔF1) | best calibrated (ΔF1) |\n|---|---|---|---|")
    for f in SCORED_FIELDS:
        v = verdicts[f]
        rb, cb = v.get("raw_best"), v.get("calibrated_best")
        rb_s = f"{rb['source']} ({fmt_delta(rb['delta_field_f1'])})" if rb else "—"
        cb_s = f"{cb['source']} ({fmt_delta(cb['delta_field_f1'])})" if cb else "—"
        md.append(f"| `{f}` | **{v['verdict']}** | {rb_s} | {cb_s} |")
    md.append("")
    md.append("<!-- RECOMMENDATION -->\n")

    (out_dir / "union_matrix.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    say("")
    say(f"[write] {out_dir / 'union_matrix.json'}")
    say(f"[write] {out_dir / 'union_matrix.md'}")
    say("[done] 0 API calls")
    if log_fh:
        log_fh.close()


if __name__ == "__main__":
    main()
