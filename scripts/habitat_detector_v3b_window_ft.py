#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: V3b - Window-level fine-tuned e5-small habitat detector (union)
========================================================================================
- Concept & Goal:
    Follow-up to V3 (habitat F1 0.6528, scripts/habitat_detector_v3_finetune.py).
    V3 saw only the FIRST 512 tokens (~2k chars) of each paper, because e5-small's
    position embedding stops at 512 tokens. V3b removes that bottleneck the same way
    V2 does for frozen embeddings: the paper is split into overlapping 512-TOKEN
    windows (stride 256) covering the full 8k char text, the transformer is
    fine-tuned per window with a 6-label multi-label head, and the paper-level score
    is the MAX window probability per habitat (union semantics). Goal: habitat F1
    > 0.808 (Minh Qwen pipeline); reference points: our DS pipeline 0.811, V1 0.692,
    V3 0.6528, classifier baseline 0.703.
- How It Works:
    * Backbone/head: intfloat/multilingual-e5-small + mean pooling + linear(384->6),
      BCEWithLogitsLoss with per-label pos_weight = neg/pos (identical to V3).
    * Training windows: each train paper contributes all token windows (max_length
      512, stride 256, e5 "passage: " prefix); every window inherits the paper's
      label vector (weak window-level supervision, same as V2's logistic setting).
    * Inference: dev papers are windowed the same way; paper score = max over its
      windows' sigmoid outputs.
    * Threshold calibration (eval discipline): per-label thresholds maximize
      label-F1 on TRAIN out-of-fold probabilities from the SAME deterministic
      5-fold paper split as V1/V2/V3 (pure numpy; scikit-learn not needed here).
      Dev-100 is touched once for the final score. A precision-tuned companion
      run (+0.05 on every threshold) is stored separately because the union
      aggregation is recall-heavy by construction.
    * Runtime: ~25-30 min on one A100 (6 models: 5 OOF folds + final; ~2.9k train
      windows per model, batch 32, 3 epochs).
- Results on Dev Set:
    Trained on gruenau A100 (GPU 2), same script with different --backbone/--epochs:
    - V3b e5-small, 3 epochs: habitat P/R/F1 = 0.7687 / 0.7464 / 0.7574
      (ptuned +0.05: P 0.8468 / R 0.6812 / F1 0.7550)
    - V3c e5-base, 3 epochs:  habitat P/R/F1 = 0.8475 / 0.7246 / 0.7812
    - V3d e5-base, 5 epochs:  habitat P/R/F1 = 0.8306 / 0.7464 / 0.7863  (best detector)
    All below the 0.808 target (Minh Qwen); remaining weakness: Urbane Raeume
    (OOF F1 0.48) and Boden (0.57) dominate the FP/FN mass. Post-hoc V3b+V3c /
    V3c+V3d score ensembles (thresholds still OOF-calibrated) reach 0.769-0.785,
    i.e. no gain over V3d alone -- the models are too correlated.
    Artifacts: $HOME/sft/out/habitat_detectors/hab_v3{b,c,d}_*/.
- Usage (on gruenau, from $HOME/sft):
    ./venv/bin/python code/habitat_detector_v3b_window_ft.py \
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
WINDOW_STRIDE_TOKENS = 256
EPOCHS = 3
BATCH_SIZE = 32
LR = 3e-5
WARMUP_RATIO = 0.1
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}
DEV_FALLBACK_DIRS = {
    "firstpages": [
        ("parsed_text/marker_dev", (".md",)),
        ("parsed_text/dev_full", ("_full.txt", ".txt")),
        ("parsed_text/dev", ("_p2.txt",)),
    ],
    "grobid": [
        ("parsed_text/grobid_dev", (".tei.xml",)),
        ("parsed_text/marker_dev", (".md",)),
        ("parsed_text/dev_full", ("_full.txt", ".txt")),
    ],
}
TRAIN_DIRS = {
    "firstpages": ("parsed_text/train", ("_p2.txt", ".txt")),
    "grobid": ("parsed_text/grobid_train", (".tei.xml", ".txt")),
}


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


def load_dev_texts(data_root: Path, ids: list[str], route: str = "firstpages") -> tuple[list[str], dict[str, str]]:
    """Dev route texts with per-paper fallback (route-dependent directory order)."""
    texts, sources = [], {}
    for zid in ids:
        found = None
        for dir_spec, suffixes in DEV_FALLBACK_DIRS[route]:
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


def load_train_texts(data_root: Path, ids: list[str], route: str = "firstpages") -> tuple[list[str], dict[str, str]]:
    """Train route texts (first-pages _p2.txt or GROBID TEI), capped at MAX_CHARS."""
    dir_spec, suffixes = TRAIN_DIRS[route]
    texts, sources = [], {}
    for zid in ids:
        hit = read_paper_text(data_root / dir_spec, zid, suffixes)
        if hit:
            texts.append(hit[:MAX_CHARS])
            sources[zid] = f"train({route})"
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


def make_token_windows(tokenizer, text: str) -> list[list[int]]:
    """
    Splits one paper into overlapping TOKEN windows (512 wide, stride 256) so the
    full 8k-char text is covered despite e5's 512-position limit.
    """
    if not text.strip():
        return []
    ids = tokenizer(f"{E5_PASSAGE_PREFIX}{text}", add_special_tokens=True,
                    truncation=True, max_length=4096)["input_ids"]
    # trim to what actually fits the cap (usually <= ~2200 tokens for 8k chars)
    windows = []
    step = MAX_TOKENS - WINDOW_STRIDE_TOKENS
    for start in range(0, len(ids), step):
        chunk = ids[start:start + MAX_TOKENS]
        if len(chunk) < 16 and windows:  # merge tiny tail into the previous window
            windows[-1] = windows[-1] + chunk
        else:
            windows.append(chunk)
        if start + MAX_TOKENS >= len(ids):
            break
    return windows


class WindowDataset:
    """Flattened (input_ids, label) pairs over all windows of many papers."""

    def __init__(self, tokenizer, texts, labels):
        self.rows: list[tuple[list[int], np.ndarray]] = []
        for text, label in zip(texts, labels):
            for window in make_token_windows(tokenizer, text):
                self.rows.append((window, label))

    def __len__(self):
        return len(self.rows)


def train_one_model(tokenizer, texts, labels_np, val_texts=None, val_labels=None):
    """
    Trains one window-level model. Returns (model, val_paper_probs): the val
    probabilities are already aggregated to paper level (max over windows).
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

    dataset = WindowDataset(tokenizer, texts, labels_np)
    print(f"    windows: {len(dataset)}", flush=True)

    def collate(indices):
        pad = tokenizer.pad_token_id
        batch = [dataset.rows[i] for i in indices]
        maxlen = max(len(r[0]) for r in batch)
        input_ids = torch.full((len(batch), maxlen), pad, dtype=torch.long)
        attention = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for b, (window, _) in enumerate(batch):
            input_ids[b, :len(window)] = torch.tensor(window, dtype=torch.long)
            attention[b, :len(window)] = 1
        labels = torch.from_numpy(np.stack([r[1] for r in batch])).float()
        return input_ids, attention, labels

    loader = DataLoader(list(range(len(dataset))), batch_size=BATCH_SIZE, shuffle=True,
                        collate_fn=collate, num_workers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(1, len(loader) * EPOCHS)
    warmup = max(1, int(total_steps * WARMUP_RATIO))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    for epoch in range(EPOCHS):
        running = 0.0
        for input_ids, attention, labels in loader:
            input_ids = input_ids.to(device)
            attention = attention.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention)
                loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
        print(f"    epoch {epoch + 1}/{EPOCHS} avg loss {running / max(1, len(loader)):.4f}",
              flush=True)

    val_probs = None
    if val_texts is not None:
        val_probs = predict_paper_probs(model, tokenizer, val_texts)
    return model, val_probs


def predict_paper_probs(model, tokenizer, texts, batch=BATCH_SIZE):
    """
    Window-level inference: every paper is embedded window by window; the returned
    (n_papers, 6) matrix holds the MAX window probability per label (union).
    """
    import torch

    device = next(model.parameters()).device
    model.eval()
    paper_probs = np.zeros((len(texts), len(HABITAT_LABELS)), dtype=np.float32)
    with torch.no_grad():
        for paper_idx, text in enumerate(texts):
            windows = make_token_windows(tokenizer, text)
            if not windows:
                continue
            probs = []
            for start in range(0, len(windows), batch):
                chunk = windows[start:start + batch]
                maxlen = max(len(w) for w in chunk)
                pad = tokenizer.pad_token_id
                input_ids = torch.full((len(chunk), maxlen), pad, dtype=torch.long)
                attention = torch.zeros((len(chunk), maxlen), dtype=torch.long)
                for b, window in enumerate(chunk):
                    input_ids[b, :len(window)] = torch.tensor(window, dtype=torch.long)
                    attention[b, :len(window)] = 1
                input_ids = input_ids.to(device)
                attention = attention.to(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    logits = model(input_ids=input_ids, attention_mask=attention)
                probs.append(torch.sigmoid(logits.float()).cpu().numpy())
            paper_probs[paper_idx] = np.concatenate(probs, axis=0).max(axis=0)
    return paper_probs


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
    """Per-label P/R/F1 + thresholds for a paper-level score matrix (diagnostics)."""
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
    global EPOCHS, BATCH_SIZE, MODEL_ID, MAX_CHARS
    parser = argparse.ArgumentParser(description="V3b window-level fine-tuned habitat detector.")
    parser.add_argument("--data-root", default="data/habitat_bundle")
    parser.add_argument("--out-root", default="out/habitat_detectors")
    parser.add_argument("--model-id", default="hab_v3b_e5_ft_window_union_firstpages")
    parser.add_argument("--route", choices=["firstpages", "grobid"], default="firstpages",
                        help="Text route for train AND dev (default firstpages).")
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS,
                        help="Per-paper text char cap (8k default; grobid route allows more).")
    parser.add_argument("--backbone", default=MODEL_ID,
                        help="HF backbone id (e.g. intfloat/multilingual-e5-base for V3c).")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    EPOCHS, BATCH_SIZE = args.epochs, args.batch_size
    MODEL_ID = args.backbone
    MAX_CHARS = args.max_chars

    import torch
    from transformers import AutoTokenizer

    data_root = Path(args.data_root).expanduser()
    out_dir = Path(args.out_root).expanduser() / args.model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    print(f"[v3b] torch {torch.__version__} | cuda {torch.cuda.is_available()} | "
          f"GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    # ----- gold + texts
    train_gold = load_jsonl(data_root / "gold" / "train.jsonl")
    dev_gold = load_jsonl(data_root / "gold" / "dev.jsonl")
    dev_ids = [l.strip() for l in (data_root / "gold" / "dev_100_ids.txt")
               .read_text(encoding="utf-8").splitlines() if l.strip()]
    train_ids = sorted(train_gold.keys())
    Y_train = paper_label_matrix(train_gold, train_ids)
    train_texts, train_sources = load_train_texts(data_root, train_ids, route=args.route)
    dev_texts, dev_sources = load_dev_texts(data_root, dev_ids, route=args.route)
    print(f"[v3b] train {len(train_ids)} papers (label sum {int(Y_train.sum())}) | "
          f"dev {len(dev_ids)} papers", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # ----- 5 OOF fold models for threshold calibration (train-only information)
    oof = np.zeros_like(Y_train)
    for fold, (tr_idx, va_idx) in enumerate(kfold_indices(len(train_ids))):
        t0 = time.time()
        print(f"[v3b] fold {fold + 1}/{N_FOLDS}: train {len(tr_idx)}, val {len(va_idx)}", flush=True)
        _, va_paper_probs = train_one_model(
            tokenizer, [train_texts[i] for i in tr_idx], Y_train[tr_idx],
            val_texts=[train_texts[i] for i in va_idx],
        )
        oof[va_idx] = va_paper_probs
        print(f"[v3b] fold {fold + 1} done in {time.time() - t0:.1f}s", flush=True)

    thresholds = best_thresholds(oof, Y_train)
    oof_label = per_label_prf(oof, Y_train, thresholds)
    print(f"[v3b] OOF thresholds: {dict(zip(HABITAT_LABELS, thresholds))}", flush=True)
    print(f"[v3b] OOF per-label F1: {[oof_label[l]['f1'] for l in HABITAT_LABELS]}", flush=True)

    # ----- final model on all 908 papers -> dev paper scores (max-union)
    t0 = time.time()
    print("[v3b] training final model on all train papers", flush=True)
    model, _ = train_one_model(tokenizer, train_texts, Y_train)
    print(f"[v3b] final model trained in {time.time() - t0:.1f}s", flush=True)
    dev_scores = predict_paper_probs(model, tokenizer, dev_texts)

    pred_lists = [[HABITAT_LABELS[j] for j in range(len(HABITAT_LABELS))
                   if dev_scores[i, j] >= thresholds[j]] for i in range(len(dev_ids))]
    gold_sets = [habitat_set(dev_gold.get(z, {})) for z in dev_ids]
    p, r, f1 = habitat_prf(pred_lists, gold_sets)
    print(f"[v3b] DEV habitat P={p:.4f} R={r:.4f} F1={f1:.4f}", flush=True)

    # ----- official evaluator (bundled copy) for the habitat field + report
    try:
        sys.path.insert(0, str(data_root / "evaluator"))
        from evaluator import evaluate_predictions, format_report

        pred_records = {z: {"zotitem_ptr_id": z, "habitat": pred_lists[i]}
                        for i, z in enumerate(dev_ids)}
        results = evaluate_predictions(dev_gold, pred_records, filter_ids=set(dev_ids))
        report = format_report("V3b window-level fine-tuned e5-small habitat detector", results)
        (out_dir / f"{args.model_id}_report.txt").write_text(report, encoding="utf-8")
        print(report, flush=True)
    except Exception as exc:
        results = {"fields": {"habitat": {"precision": round(p, 4), "recall": round(r, 4),
                                          "f1": round(f1, 4), "tp": -1, "fp": -1, "fn": -1}}}
        print(f"[v3b] bundled evaluator not usable ({exc}) -> inline metrics only", flush=True)

    # ----- precision-tuned companion (+0.05 on every threshold)
    tuned = [min(0.95, t + 0.05) for t in thresholds]
    pred_tuned = [[HABITAT_LABELS[j] for j in range(len(HABITAT_LABELS))
                   if dev_scores[i, j] >= tuned[j]] for i in range(len(dev_ids))]
    p_t, r_t, f1_t = habitat_prf(pred_tuned, gold_sets)
    print(f"[v3b] DEV ptuned  P={p_t:.4f} R={r_t:.4f} F1={f1_t:.4f}", flush=True)

    # ----- artifacts
    runtime = time.time() - t_start
    model_id = args.model_id

    def write_variant(mid, lists, prf_tuple, thr):
        with open(out_dir / f"{mid}_predictions.jsonl", "w", encoding="utf-8") as fh:
            for i, z in enumerate(dev_ids):
                fh.write(json.dumps({"zotitem_ptr_id": z, "habitat": lists[i]},
                                    ensure_ascii=False) + "\n")
        with open(out_dir / f"{mid}_per_paper.jsonl", "w", encoding="utf-8") as fh:
            for i, z in enumerate(dev_ids):
                fh.write(json.dumps({
                    "zotitem_ptr_id": z, "field": "habitat",
                    "correct": sorted(lists[i]) == sorted(gold_sets[i]),
                    "gold": sorted(gold_sets[i]), "pred": sorted(lists[i]),
                    "scores": {l: round(float(dev_scores[i, j]), 4)
                               for j, l in enumerate(HABITAT_LABELS)},
                    "text_source": dev_sources.get(z, "unknown"),
                    "pipeline": {"parser": "firstpages", "model_id": mid,
                                 "trained_on": "908 train papers (token windows), gruenau A100"},
                }, ensure_ascii=False) + "\n")
        (out_dir / f"{mid}_metrics.json").write_text(json.dumps({
            "model_id": mid,
            "habitat": {"precision": round(prf_tuple[0], 4), "recall": round(prf_tuple[1], 4),
                        "f1": round(prf_tuple[2], 4)},
            "thresholds": {l: t for l, t in zip(HABITAT_LABELS, thr)},
            "note": ("habitat-only run: other fields empty by construction, C1/C2b macro "
                     "not meaningful for this model."),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_variant(model_id, pred_lists, (p, r, f1), thresholds)
    write_variant(f"{model_id}_ptuned", pred_tuned, (p_t, r_t, f1_t), tuned)

    np.savez(out_dir / f"{model_id}_dev_scores.npz", dev_scores=dev_scores, oof=oof)
    (out_dir / f"{model_id}_run_info.json").write_text(json.dumps({
        "model_id": model_id,
        "backbone": MODEL_ID, "head": "mean-pool + linear(384->6) + BCE(pos_weight)",
        "windowing": f"token windows {MAX_TOKENS} stride {WINDOW_STRIDE_TOKENS}, paper score = max",
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
        "warmup_ratio": WARMUP_RATIO, "max_chars": MAX_CHARS,
        "seed": SEED, "folds": N_FOLDS,
        "threshold_selection": "max label-F1 on 5-fold train-OOF (paper-level max-union)",
        "runtime_seconds": round(runtime, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "host": platform.node(),
        "train_papers": len(train_ids), "route": args.route,
        "provider": "local GPU gruenau (A100)",
        "dev_ptuned": {"precision": round(p_t, 4), "recall": round(r_t, 4), "f1": round(f1_t, 4)},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Model weights (backbone via save_pretrained, full module state for the head)
    model_dir = out_dir / "model"
    model.backbone.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    torch.save(model.state_dict(), model_dir / "full_model_state.pt")

    print(f"[v3b] DONE in {runtime:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
