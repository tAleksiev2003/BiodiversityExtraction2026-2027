"""Router verification on train: score the three trainverif arms against TRAIN gold.

Evaluates the 46-paper stratified train sample under three parser routes
(GROBID / Marker / Docling) per paper group (long >=25p, medium 10-24p,
short <10p, scan), then answers the two router questions:
  1) long papers: does Docling beat GROBID on train labels too?
  2) scan papers: does Marker beat GROBID?
Reads the checkpoints written by the trainverif runs (--no-save runs keep
their checkpoint jsonl, which is prediction-format already).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from src.evaluation.evaluator import ALL_EVAL_FIELDS, extract_field_set, load_jsonl_by_id  # noqa: E402

ROOT = Path(".")
ARMS = {
    "grobid": "llm_rag_sections_saia_deepseek-v4.1-flash-1017_grobid_tr",
    "marker": "llm_rag_sections_hu_hu-reasoning_marker_tr",
    "docling": "llm_rag_sections_hu_hu-reasoning_docling_tr",
}
ARMS = {
    "grobid": "llm_rag_sections_saia_deepseek-v4.1-flash-1017_grobid_tr",
    "marker": "llm_rag_sections_saia_deepseek-v4.1-flash-1017_marker_tr",
    "docling": "llm_rag_sections_saia_deepseek-v4.1-flash-1017_docling_tr",
}

gold = load_jsonl_by_id(Path("data/gold/train.jsonl"))
ids = [l.strip() for l in Path("scripts/train_router_sample_ids.txt").read_text().splitlines() if l.strip()]
signals = json.load(open("/home/lennard/router_train_signals.json"))

groups = {}
for z in ids:
    s = signals.get(z, {})
    pages = s.get("pages", 0)
    if (s.get("text_layer_ratio") or 1) < 0.3 or s.get("chars", 0) < 500:
        groups[z] = "scan"
    elif pages >= 25:
        groups[z] = "long"
    elif pages >= 10:
        groups[z] = "med"
    else:
        groups[z] = "short"


def field_f1(preds, subset, field):
    tp = fp = fn = 0
    for z in subset:
        gs = extract_field_set(gold.get(z, {}), field)
        ps = extract_field_set(preds.get(z, {}), field)
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return 2 * prec * rec / max(prec + rec, 1e-9)


C1 = ["habitat", "biodiversity_level", "ecosystem_type.category", "ecosystem_type.term", "taxa.species_group"]
C2 = ["taxa.scientific_name", "taxa.german_name", "ecosystem_service.category", "ecosystem_service.term"]


def macro(preds, subset, fields):
    return sum(field_f1(preds, subset, f) for f in fields) / len(fields)


preds = {}
for arm, run in ARMS.items():
    ck = ROOT / f"outputs/architectures/{run}/{run}_checkpoint.jsonl"
    table = {}
    for line in ck.read_text().splitlines():
        if line.strip():
            o = json.loads(line)
            table[o["zotitem_ptr_id"]] = o
    preds[arm] = table
    print(f"{arm}: {len(table)} papers in checkpoint")

print()
print("=== per-group C1 Macro-F1 (train labels, 46-paper sample) ===")
print("%-8s %4s %8s %8s %8s" % ("group", "n", "grobid", "marker", "docling"))
for grp in ("scan", "short", "med", "long"):
    subset = [z for z in ids if groups.get(z) == grp]
    if not subset:
        continue
    row = []
    for arm in ("grobid", "marker", "docling"):
        # missing papers in an arm count as empty predictions (fair: a route that
        # fails a paper produces nothing)
        row.append(macro(preds[arm], subset, C1))
    print("%-8s %4d %8.3f %8.3f %8.3f" % (grp, len(subset), *row))

print()
print("=== per-group C1+C2b ===")
for grp in ("scan", "short", "med", "long"):
    subset = [z for z in ids if groups.get(z) == grp]
    if not subset:
        continue
    row = [macro(preds[arm], subset, C1 + C2) for arm in ("grobid", "marker", "docling")]
    print("%-8s %4d %8.3f %8.3f %8.3f" % (grp, len(subset), *row))

print()
print("=== corpus over all 46 ===")
for arm in ("grobid", "marker", "docling"):
    print("%-8s C1 %.4f | C1+C2b %.4f" % (
        arm, macro(preds[arm], ids, C1), macro(preds[arm], ids, C1 + C2)))
