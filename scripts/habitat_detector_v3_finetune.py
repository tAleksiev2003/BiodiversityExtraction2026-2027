#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: V3 - Fine-tuned multilingual-e5-small multi-label habitat head
========================================================================================
- Concept & Goal:
    Variant V3 of the 0-API-call habitat detector experiment. V1/V2 use FROZEN e5
    embeddings + logistic regression; V3 instead FINE-TUNES the whole transformer
    with a 6-output multi-label head (binary cross-entropy) directly on the 908
    train papers. Goal: beat habitat F1 = 0.808 (Minh Qwen pipeline) and ideally the
    DS pipeline (0.811) with a small trained model (runs in minutes on one A100).
- How It Works:
    * Backbone: intfloat/multilingual-e5-small (118M params), inputs prefixed with
      "passage: " (e5 convention), text capped at 8k chars like V1/V2, tokenizer
      truncation at 512 tokens. Custom head: MEAN pooling over token embeddings
      (matches e5 pretraining) -> dropout -> linear(384 -> 6 sigmoid logits).
    * Loss: BCEWithLogitsLoss with per-label pos_weight = neg/pos (mirrors the
      class_weight=balanced setting of V1/V2 logistic regressions).
    * Training: AdamW lr 3e-5, batch 16, 3 epochs, linear warmup (10%), seed 42.
      Final model trains on all 908 papers; ADDITIONALLY 5 fold models produce
      out-of-fold probabilities for threshold calibration (same deterministic
      numpy fold split as scripts/habitat_detector_variants.py so V1/V2/V3 are
      comparable; scikit-learn is NOT needed on this machine).
    * Threshold calibration (eval discipline): per-label thresholds maximize
      label-F1 on the TRAIN out-of-fold probabilities only. Dev-100 is touched
      once, at the very end, for the final reported score.
    * This script is self-contained (no repo src/ import except the bundled
      evaluator) and expects a data bundle layout given by --data-root:
        <data-root>/gold/{train.jsonl, dev.jsonl, dev_100_ids.txt}
        <data-root>/parsed_text/train/<id>_p2.txt        (first-pages route)
        <data-root>/parsed_text/{marker_dev,dev_full}/   (dev route fallback)
        <data-root>/evaluator/evaluator.py               (bundled copy)
- Results on Dev Set:
    Trained on gruenau (A100, ~3.5 min total for 5 OOF folds + 1 final model).
    habitat P/R/F1 = 0.6267 / 0.6812 / 0.6528 on Dev-100 -> BELOW the 0.808 target.
    Diagnosis: the single 512-token pass sees only the first ~2k chars of the paper
    (habitat mentions deeper in the text are missed -> recall bottleneck), while the
    pos_weighted head sacrifices precision on weak labels. The window-level V3b
    (scripts/habitat_detector_v3b_window_ft.py) fixes exactly this and reaches 0.7574
    (e5-small) / 0.7812 (e5-base) / 0.7863 (e5-base, 5 epochs).
    Artifacts: $HOME/sft/out/habitat_detectors/hab_v3_e5_ft_firstpages/.
- Usage (on gruenau, from $HOME/sft):
    ./venv/bin/python code/habitat_detector_v3_finetune.py \
        --data-root data/habitat_bundle --out-root out/habitat_detectors
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Force offline HF usage: the e5-small model is already in the machine's HF cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# --------------------------------------------------------------------------- constants
SEED = 42
HABITAT_LABELS = [
    "Agrar- und Offenland",
    "Binnengewässer und Auen",
    "Boden",
    "Küsten und Küstengewässer",
    "Urbane Räume",
    "Wald",
]
MODEL_ID = "intfloat/multilingual-e5-small"
E5_PASSAGE_PREFIX = "passage: "
N_FOLDS = 5
MAX_CHARS = 8000
MAX_TOKENS = 512
EPOCHS = 3
BATCH_SIZE = 16
LR = 3e-5
WARMUP_RATIO = 0.1
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}
DEV_FALLBACK_DIRS = [
    ("parsed_text/marker_dev", (".md",)),
    ("parsed_text/dev_full", ("_full.txt", ".txt")),
    ("parsed_text/dev", ("_p2.txt",)),
]


# --------------------------------------------------------------------------- data I/O
def tei_to_text(path: Path) -> str | None:
    """Extracts whitespace-normalized plain text from a GROBID TEI XML file."""
    try:
        root = ET.fromstring(path.read_text(encoding="utf-8", errors="ignore"))
    except ET.ParseError:
        return None
    parts: list[str] = []
    abstract_el = root.find(".//tei:profileDesc/tei:abstract", TEI_NS)
    if abstract_el is not None:
        parts.append(" ".join("".join(abstract_el.itertext()).split()))
    for div in root.findall(".//tei:body/tei:div", TEI_NS):
        parts.append(" ".join("".join(div.itertext()).split()))
    return " ".join(p for p in parts if p).strip() or None


def read_paper_text(directory: Path, zid: str, suffixes) -> str | None:
    """Loads one paper's text (first matching suffix with content)."""
    for suffix in suffixes:
        path = directory / f"{zid}{suffix}"
        if not path.exists():
            continue
        if suffix == ".tei.xml":
            text = tei_to_text(path)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        if text and text.strip():
            return text
    return None


def load_dev_texts(data_root: Path, ids: list[str]) -> tuple[list[str], dict[str, str]]:
    """Dev route texts with per-paper fallback (marker_dev -> dev_full -> dev)."""
    texts, sources = [], {}
    for zid in ids:
        found = None
        for dir_spec, suffixes in DEV_FALLBACK_DIRS:
            hit = read_paper_text(data_root / dir_spec, zid, suffixes)
            if hit:
                found = (hit[:MAX_CHARS], Path(dir_spec).name)
                break
        if found is None:
            texts.append("")
            sources[zid] = "missing"
        else:
            texts.append(found[0])
            sources[zid] = found[1]
    return texts, sources


def load_train_texts(data_root: Path, ids: list[str]) -> tuple[list[str], dict[str, str]]:
    """Train first-pages route texts (<id>_p2.txt)."""
    texts, sources = [], {}
    for zid in ids:
        hit = read_paper_text(data_root / "parsed_text" / "train", zid, ("_p2.txt", ".txt"))
        if hit:
            texts.append(hit[:MAX_CHARS])
            sources[zid] = "train(firstpages)"
        else:
            texts.append("")
            sources[zid] = "missing"
    return texts, sources


def load_jsonl(path: Path) -> dict[str, dict]:
    """Loads a gold JSONL keyed by zotitem_ptr_id."""
    data = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                data[obj["zotitem_ptr_id"]] = obj
    return data


def habitat_set(record: dict) -> set[str]:
    """Set of habitat values from a gold record (empty set when absent)."""
    values = record.get("habitat") or []
    return {str(v).strip() for v in values if str(v).strip()}


def paper_label_matrix(gold: dict, ids: list[str]) -> np.ndarray:
    """(n, 6) float matrix with 1.0 where the gold habitat value is present."""
    mat = np.zeros((len(ids), len(HABITAT_LABELS)), dtype=np.float32)
    idx = {v: i for i, v in enumerate(HABITAT_LABELS)}
    for row, zid in enumerate(ids):
        for value in habitat_set(gold.get(zid, {})):
            if value in idx:
                mat[row, idx[value]] = 1.0
    return mat


def kfold_indices(n: int, k: int = N_FOLDS, seed: int = SEED):
    """Identical deterministic fold split as habitat_detector_variants.py (pure numpy)."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    splits = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((train, val))
    return splits


def best_thresholds(scores: np.ndarray, labels: np.ndarray, grid=THRESHOLD_GRID) -> list[float]:
    """Per-label threshold maximizing label-F1 on (OOF) scores."""
    thresholds = []
    for j in range(scores.shape[1]):
        s, y = scores[:, j], labels[:, j] > 0
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            pred = s >= t
            tp = float(np.sum(pred & y))
            fp = float(np.sum(pred & ~y))
            fn = float(np.sum(~pred & y))
            denom = 2 * tp + fp + fn
            f1 = (2 * tp / denom) if denom > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thresholds.append(best_t)
    return thresholds


# ------------------------------------------------------------------------ torch model
def build_model():
    """e5-small backbone (mean pooling, e5-native) + fresh 6-label sigmoid head."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class E5MultiLabel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = AutoModel.from_pretrained(MODEL_ID)
            hidden = self.backbone.config.hidden_size
            self.dropout = nn.Dropout(0.1)
            self.classifier = nn.Linear(hidden, len(HABITAT_LABELS))

        def forward(self, input_ids, attention_mask):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).float()
            summed = (out.last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts  # mean pooling, same as e5's ST Pooling module
            return self.classifier(self.dropout(pooled))

    return E5MultiLabel()


def tokenize_batch(tokenizer, texts, max_tokens=MAX_TOKENS):
    """Tokenizes a list of texts with the e5 passage prefix and dynamic padding."""
    return tokenizer(
        [f"{E5_PASSAGE_PREFIX}{t}" if t.strip() else "passage: (empty)" for t in texts],
        padding=True, truncation=True, max_length=max_tokens, return_tensors="pt",
    )


def train_one_model(texts, labels_np, val_texts=None, val_labels=None, epochs=EPOCHS):
    """
    Trains one e5+head model; returns per-label pos_weight vector computed from data.
    If val data given, returns (model, val_probs); otherwise (model, None).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)

    # Per-label pos_weight = neg/pos, so rare habitats are not drowned (rarest: 55/908)
    pos = labels_np.sum(axis=0)
    neg = len(labels_np) - pos
    pos_weight = torch.tensor(neg / np.clip(pos, 1.0, None), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    dataset = list(range(len(texts)))
    def collate(batch_indices):
        batch_texts = [texts[i] for i in batch_indices]
        enc = tokenize_batch(tokenizer, batch_texts)
        y = torch.tensor([labels_np[i] for i in batch_indices], dtype=torch.float32)
        return enc, y

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(1, len(loader) * epochs)
    warmup = max(1, int(total_steps * WARMUP_RATIO))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    for epoch in range(epochs):
        running = 0.0
        for enc, y in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits = model(**enc)
                loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
        print(f"    epoch {epoch + 1}/{epochs} avg loss {running / max(1, len(loader)):.4f}",
              flush=True)

    val_probs = None
    if val_texts is not None:
        model.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(val_texts), BATCH_SIZE * 2):
                chunk = val_texts[start:start + BATCH_SIZE * 2]
                enc = tokenize_batch(tokenizer, chunk)
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    logits = model(**enc)
                probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        val_probs = np.concatenate(probs, axis=0) if probs else np.zeros((0, 6), np.float32)
    return model, tokenizer, val_probs


def predict_probs(model, tokenizer, texts, batch=BATCH_SIZE * 2):
    """Sigmoid probabilities for a list of texts with a trained model."""
    import torch

    device = next(model.parameters()).device
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch):
            chunk = texts[start:start + batch]
            enc = tokenize_batch(tokenizer, chunk)
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits = model(**enc)
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs, axis=0)


# ------------------------------------------------------------------------- reporting
def habitat_prf(pred_lists, gold_sets):
    """Corpus-level habitat micro P/R/F1 over set-valued labels (evaluator rules)."""
    tp = fp = fn = 0
    for pred, gold in zip(pred_lists, gold_sets):
        p = set(pred)
        tp += len(p & gold)
        fp += len(p - gold)
        fn += len(gold - p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def per_label_prf(scores: np.ndarray, labels: np.ndarray, thresholds):
    """Per-label P/R/F1 + thresholds for a score matrix (diagnostics)."""
    out = {}
    for j, label in enumerate(HABITAT_LABELS):
        pred = scores[:, j] >= thresholds[j]
        gold = labels[:, j] > 0
        tp = int(np.sum(pred & gold)); fp = int(np.sum(pred & ~gold)); fn = int(np.sum(~pred & gold))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[label] = {"precision": round(prec, 4), "recall": round(rec, 4),
                      "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn,
                      "threshold": thresholds[j]}
    return out


def main() -> None:
    global EPOCHS, BATCH_SIZE
    parser = argparse.ArgumentParser(description="V3 fine-tuned e5-small habitat detector.")
    parser.add_argument("--data-root", default="data/habitat_bundle",
                        help="Bundle root with gold/, parsed_text/ and evaluator/ (see docstring).")
    parser.add_argument("--out-root", default="out/habitat_detectors",
                        help="Output root ($HOME/sft/out/habitat_detectors).")
    parser.add_argument("--model-id", default="hab_v3_e5_ft_firstpages")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--save-model", action="store_true", default=True)
    args = parser.parse_args()

    EPOCHS, BATCH_SIZE = args.epochs, args.batch_size

    import torch

    data_root = Path(args.data_root).expanduser()
    out_dir = Path(args.out_root).expanduser() / args.model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    print(f"[v3] torch {torch.__version__} | cuda {torch.cuda.is_available()} | "
          f"device count {torch.cuda.device_count()}", flush=True)
    if torch.cuda.is_available():
        print(f"[v3] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # ----- gold + texts
    train_gold = load_jsonl(data_root / "gold" / "train.jsonl")
    dev_gold = load_jsonl(data_root / "gold" / "dev.jsonl")
    dev_ids = [l.strip() for l in (data_root / "gold" / "dev_100_ids.txt")
               .read_text(encoding="utf-8").splitlines() if l.strip()]
    train_ids = sorted(train_gold.keys())
    Y_train = paper_label_matrix(train_gold, train_ids)
    train_texts, train_sources = load_train_texts(data_root, train_ids)
    dev_texts, dev_sources = load_dev_texts(data_root, dev_ids)
    print(f"[v3] train {len(train_ids)} papers (label sum {int(Y_train.sum())}, "
          f"{sum(1 for s in train_sources.values() if s == 'missing')} without text) | "
          f"dev {len(dev_ids)} papers", flush=True)

    # ----- 5 OOF fold models for threshold calibration (train-only information)
    oof = np.zeros_like(Y_train)
    for fold, (tr_idx, va_idx) in enumerate(kfold_indices(len(train_ids))):
        t0 = time.time()
        print(f"[v3] fold {fold + 1}/{N_FOLDS}: train {len(tr_idx)}, val {len(va_idx)}", flush=True)
        _, _, va_probs = train_one_model(
            [train_texts[i] for i in tr_idx], Y_train[tr_idx],
            [train_texts[i] for i in va_idx], Y_train[va_idx],
        )
        oof[va_idx] = va_probs
        print(f"[v3] fold {fold + 1} done in {time.time() - t0:.1f}s", flush=True)

    thresholds = best_thresholds(oof, Y_train)
    oof_label = per_label_prf(oof, Y_train, thresholds)
    print(f"[v3] OOF thresholds: {dict(zip(HABITAT_LABELS, thresholds))}", flush=True)
    print(f"[v3] OOF per-label F1: {[oof_label[l]['f1'] for l in HABITAT_LABELS]}", flush=True)

    # ----- final model on all 908 papers -> dev probabilities
    t0 = time.time()
    print("[v3] training final model on all train papers", flush=True)
    model, tokenizer, _ = train_one_model(train_texts, Y_train)
    print(f"[v3] final model trained in {time.time() - t0:.1f}s", flush=True)

    dev_scores = predict_probs(model, tokenizer, dev_texts)
    pred_lists = [[HABITAT_LABELS[j] for j in range(len(HABITAT_LABELS))
                   if dev_scores[i, j] >= thresholds[j]] for i in range(len(dev_ids))]
    gold_sets = [habitat_set(dev_gold.get(z, {})) for z in dev_ids]
    p, r, f1 = habitat_prf(pred_lists, gold_sets)
    print(f"[v3] DEV habitat P={p:.4f} R={r:.4f} F1={f1:.4f}", flush=True)

    # ----- official evaluator (bundled copy) for the habitat field + report
    try:
        sys.path.insert(0, str(data_root / "evaluator"))
        from evaluator import evaluate_predictions, format_report  # noqa: E402

        pred_records = {z: {"zotitem_ptr_id": z, "habitat": pred_lists[i]}
                        for i, z in enumerate(dev_ids)}
        results = evaluate_predictions(dev_gold, pred_records, filter_ids=set(dev_ids))
        report = format_report("V3 fine-tuned e5-small habitat detector (habitat-only run)", results)
        (out_dir / f"{args.model_id}_report.txt").write_text(report, encoding="utf-8")
        print(report, flush=True)
    except Exception as exc:  # evaluator optional; inline metrics already computed
        results = {"fields": {"habitat": {"precision": round(p, 4), "recall": round(r, 4),
                                          "f1": round(f1, 4), "tp": -1, "fp": -1, "fn": -1}}}
        print(f"[v3] bundled evaluator not usable ({exc}) -> inline metrics only", flush=True)

    # ----- artifacts
    runtime = time.time() - t_start
    with open(out_dir / f"{args.model_id}_predictions.jsonl", "w", encoding="utf-8") as fh:
        for i, z in enumerate(dev_ids):
            fh.write(json.dumps({"zotitem_ptr_id": z, "habitat": pred_lists[i]},
                                ensure_ascii=False) + "\n")
    with open(out_dir / f"{args.model_id}_per_paper.jsonl", "w", encoding="utf-8") as fh:
        for i, z in enumerate(dev_ids):
            fh.write(json.dumps({
                "zotitem_ptr_id": z, "field": "habitat",
                "correct": sorted(pred_lists[i]) == sorted(gold_sets[i]),
                "gold": sorted(gold_sets[i]), "pred": sorted(pred_lists[i]),
                "scores": {l: round(float(dev_scores[i, j]), 4)
                           for j, l in enumerate(HABITAT_LABELS)},
                "text_source": dev_sources.get(z, "unknown"),
                "pipeline": {"parser": "firstpages", "model_id": args.model_id,
                             "trained_on": "908 train papers, gruenau A100"},
            }, ensure_ascii=False) + "\n")
    (out_dir / f"{args.model_id}_metrics.json").write_text(json.dumps({
        "model_id": args.model_id,
        "habitat": {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)},
        "evaluator_results": results,
        "dev_per_label": per_label_prf(dev_scores, paper_label_matrix(dev_gold, dev_ids), thresholds),
        "train_oof_per_label": oof_label,
        "thresholds": {l: t for l, t in zip(HABITAT_LABELS, thresholds)},
        "note": ("habitat-only run: other fields empty by construction, C1/C2b macro "
                 "not meaningful for this model."),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez(out_dir / f"{args.model_id}_oof_scores.npz", oof=oof, dev_scores=dev_scores)
    (out_dir / f"{args.model_id}_run_info.json").write_text(json.dumps({
        "model_id": args.model_id,
        "backbone": MODEL_ID, "head": "mean-pool + linear(384->6) + BCE(pos_weight)",
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
        "warmup_ratio": WARMUP_RATIO, "max_chars": MAX_CHARS, "max_tokens": MAX_TOKENS,
        "seed": SEED, "folds": N_FOLDS,
        "threshold_selection": "max label-F1 on 5-fold train-OOF",
        "runtime_seconds": round(runtime, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "host": platform.node(),
        "train_papers": len(train_ids), "route": "firstpages",
        "provider": "local GPU gruenau (A100)",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.save_model:
        model_dir = out_dir / "model"
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)

    print(f"[v3] DONE in {runtime:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
