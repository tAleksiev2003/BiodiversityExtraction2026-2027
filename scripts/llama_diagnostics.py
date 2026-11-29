"""Llama-8B diagnostics requested by external review (Claude, round 3).

Per-field: coverage (% papers with >=1 label), precision, recall, and the
empty<->nonempty transition matrix vs the DeepSeek best run. Plus service-term
prediction counts (recall collapse vs precision problem) and a taxon-name
validity check of every emitted name against the train-gold vocabulary.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.evaluation.evaluator import ALL_EVAL_FIELDS, extract_field_set, load_jsonl_by_id  # noqa: E402

dev = load_jsonl_by_id(Path("data/gold/dev.jsonl"))
ids = [l.strip() for l in Path("data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]


def load(run):
    return load_jsonl_by_id(Path(sorted(glob.glob(f"outputs/architectures/{run}/*_predictions.jsonl"))[0]))


import glob  # noqa: E402

llama = load("llm_rag_sections_saia_meta-llama-3.1-8b-instruct_autoparser_ctaxa_v4_biknn")
ds = load("llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn")

print("=== per-field: coverage / P / R + empty-transition matrix (llama vs DS) ===")
print("%-26s %8s %6s %6s %6s | %-24s" % ("field", "cover%", "P", "R", "F1", "transitions L->D / D->L"))
for f in ALL_EVAL_FIELDS:
    cover = sum(1 for z in ids if extract_field_set(llama.get(z, {}), f))
    tp = fp = fn = 0
    ll_empty_ds_labels = ds_empty_ll_labels = 0
    for z in ids:
        gs = extract_field_set(dev.get(z, {}), f)
        ls = extract_field_set(llama.get(z, {}), f)
        dss = extract_field_set(ds.get(z, {}), f)
        tp += len(gs & ls)
        fp += len(ls - gs)
        fn += len(gs - ls)
        if not ls and dss:
            ll_empty_ds_labels += len(dss)
        if not dss and ls:
            ds_empty_ll_labels += len(ls)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    print("%-26s %8d %6.2f %6.2f %6.3f | %4d / %4d" % (f, cover, prec, rec, f1, ll_empty_ds_labels, ds_empty_ll_labels))

print()
print("=== service-term counts (llama) ===")
svc_preds = []
for z in ids:
    for e in llama.get(z, {}).get("ecosystem_service") or []:
        svc_preds.append(str(e.get("term") or e.get("category")))
print("total service entries predicted:", len(svc_preds), "| distinct:", len(set(svc_preds)))
print("top:", sorted(set(svc_preds))[:6])

print()
print("=== taxon name validity (llama) vs train vocabulary ===")
train = load_jsonl_by_id(Path("data/gold/train.jsonl"))
vocab_sci, vocab_ger, vocab_grp = set(), set(), set()
for rec in train.values():
    for t in rec.get("taxa") or []:
        if isinstance(t, dict):
            if t.get("scientific_name"):
                vocab_sci.add(str(t["scientific_name"]).strip().lower())
            if t.get("german_name"):
                vocab_ger.add(str(t["german_name"]).strip().lower())
            if t.get("species_group"):
                vocab_grp.add(str(t["species_group"]).strip().lower())
invented_sci = total_sci = 0
invented_ger = total_ger = 0
for z in ids:
    for t in llama.get(z, {}).get("taxa") or []:
        sci = str(t.get("scientific_name") or "").strip().lower()
        ger = str(t.get("german_name") or "").strip().lower()
        if sci:
            total_sci += 1
            if sci not in vocab_sci:
                invented_sci += 1
        if ger:
            total_ger += 1
            if ger not in vocab_ger:
                invented_ger += 1
print("sci names emitted: %d, outside train vocab: %d (%.0f%%)" % (total_sci, invented_sci, 100 * invented_sci / max(total_sci, 1)))
print("ger names emitted: %d, outside train vocab: %d (%.0f%%)" % (total_ger, invented_ger, 100 * invented_ger / max(total_ger, 1)))
