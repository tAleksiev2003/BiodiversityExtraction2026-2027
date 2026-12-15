#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: C1 Multi-Field Fine-Tuned Window-Level e5-base Encoder Suite
========================================================================================
- Concept & Goal:
    Generalizes our winning V3d window-level fine-tuned habitat detector
    (`scripts/habitat_detector_v3b_window_ft.py`, habitat F1 = 0.7863, 0 API calls)
    to the remaining three C1 enum fields:
      1. `species_group` (`taxa.species_group`, GROBID/Marker route, 12k chars)
      2. `ecosystem_type` (joint `category` + support>=5 `term` head, GROBID route, 12k chars)
      3. `biodiversity_level` (`firstpages` route, 8k chars, honoring our 1 Dec
         signal-dilution finding that level scope lives in Abstract/Intro)

    Together with `hab_v3d_e5_base_wu_5ep`, this produces a complete 0-API-call C1
    neural encoder suite trained strictly on the 908 train papers. Its outputs power:
      (a) a zero-LLM neural C1 baseline,
      (b) targeted specialist fusion for weaker/mid LLMs (Qwen3.6-27B -> close the
          species_group & eco_term gap to Minh-DS), and
      (c) an inverted neuro-symbolic pipeline where small 8B LLMs act as binary
          verifiers over encoder probability candidates instead of free generators.

- How It Works:
    * Backbone: `intfloat/multilingual-e5-base` (cached offline on gruenau9) with
      e5-native mean pooling -> dropout(0.1) -> multi-label linear head.
    * Input formatting: prepends `passage: [bibtex_type: <type>] <text>` so every
      window sees document-regime context (critical for book/misc/incollection).
    * Windowing: overlapping 512-token windows (stride 256) covering up to `--max-chars`;
      paper-level score = MAX sigmoid probability across windows (union semantics).
    * Loss: BCEWithLogitsLoss with clamped per-label pos_weight = min(20, neg/pos).
    * Threshold calibration (strict zero-Dev-leakage): per-label thresholds maximize
      label-F1 on 5-fold Train-OOF paper probabilities only. Dev-100 is evaluated
      once at the very end. Also exports a precision-tuned companion (`+0.05` shift)
      plus full raw probability matrices (`dev_scores.npz`, `oof`, `labels`).

- Usage (on gruenau9, from $HOME/sft):
    CUDA_VISIBLE_DEVICES=1 ./venv/bin/python code/c1_encoder_suite_finetune.py \
        --field species_group --route grobid --max-chars 12000 \
        --backbone intfloat/multilingual-e5-base --epochs 5 \
        --data-root data/habitat_bundle --out-root out/c1_encoders
========================================================================================
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
import platform
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SEED = 42
E5_PASSAGE_PREFIX = "passage: "
N_FOLDS = 5
MAX_TOKENS = 512
WINDOW_STRIDE_TOKENS = 256
LR = 3e-5
WARMUP_RATIO = 0.1
POS_WEIGHT_CAP = 20.0
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}

DEV_FALLBACK_DIRS = {
    "firstpages": [
        ("parsed_text/dev", ("_p2.txt", ".txt")),
        ("parsed_text/marker_dev", (".md",)),
        ("parsed_text/dev_full", ("_full.txt", ".txt")),
    ],
    "grobid": [
        ("parsed_text/grobid_dev", (".tei.xml",)),
        ("parsed_text/marker_dev", (".md",)),
        ("parsed_text/dev_full", ("_full.txt", ".txt")),
    ],
}
TRAIN_DIRS = {
    "firstpages": [
        ("parsed_text/train", ("_p2.txt", ".txt")),
        ("parsed_text/grobid_train", (".tei.xml", ".txt")),
    ],
    "grobid": [
        ("parsed_text/grobid_train", (".tei.xml", ".txt")),
        ("parsed_text/train", ("_p2.txt", ".txt")),
    ],
}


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


def read_paper_text(directory: Path, zid: str, suffixes: tuple[str, ...]) -> str | None:
    """Loads one paper's text (first matching suffix with non-empty content)."""
    for suffix in suffixes:
        path = directory / f"{zid}{suffix}"
        if not path.exists():
            continue
        text = tei_to_text(path) if suffix == ".tei.xml" else path.read_text(encoding="utf-8", errors="ignore")
        if text and text.strip():
            return text.strip()
    return None


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    """Loads a gold JSONL keyed by zotitem_ptr_id."""
    data: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                data[obj["zotitem_ptr_id"]] = obj
    return data


def single_char_ratio(text: str, sample_chars: int = 15000) -> float:
    """Fraction of whitespace-separated tokens that are single alphabetic characters (detects broken OCR kerning)."""
    toks = text[:sample_chars].split()
    if not toks:
        return 0.0
    return sum(1 for t in toks if len(t) == 1 and t.isalpha()) / len(toks)


def dekernel_ocr(text: str) -> str:
    """Deterministic OCR de-kerning for letter-spaced PDFs (e.g., 'D a s  W is s e n' -> 'Das Wissen')."""
    out_lines: list[str] = []
    for line in text.splitlines():
        toks = line.split()
        if len(toks) >= 6 and (sum(1 for t in toks if len(t) == 1 and t.isalpha()) / len(toks)) > 0.15:
            if "  " in line:
                words = [re.sub(r"\s+", "", w) for w in re.split(r" {2,}", line.strip())]
                line = " ".join(w for w in words if w)
            else:
                line = re.sub(
                    r"\b(?:[A-Za-zÄÖÜäöüß] ){2,}[A-Za-zÄÖÜäöüß]\b",
                    lambda m: m.group(0).replace(" ", ""),
                    line,
                )
        out_lines.append(line)
    res = "\n".join(out_lines)
    res = re.sub(r"([A-Za-zÄÖÜäöüß])-\s+([a-zäöüß])", r"\1\2", res)
    return res


def extract_chapter_outline(text: str, max_outline_chars: int = 2400) -> str:
    """Extracts compact chapter/section headings (TOC) for long documents (>60k chars, books/reports)."""
    if len(text) < 60000:
        return ""
    headings: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        s = line.strip()
        if not s or len(s) < 5 or len(s) > 110:
            continue
        if re.match(r"^(?:#{1,3}\s+\S|\d+(?:\.\d+){0,2}\s+[A-ZÄÖÜ][A-Za-zÄÖÜäöüß\-\s,/()]{4,}|(?:chapter|kapitel|section|teil)\s+\d+)", s, flags=re.IGNORECASE):
            norm = re.sub(r"\s+", " ", s)
            if norm.lower() not in seen:
                seen.add(norm.lower())
                headings.append(norm)
        if sum(len(h) + 1 for h in headings) >= max_outline_chars:
            break
    if len(headings) < 4:
        return ""
    return "[CHAPTER OUTLINE]\n" + "\n".join(headings[:50]) + "\n[/OUTLINE]\n"


def strip_references_and_sample(text: str, max_chars: int, hmt_sampling: bool = False) -> str:
    """Optionally strips trailing reference sections, prepends chapter outline for books, and applies Head+Mid+Tail (40/35/25%)."""
    if not hmt_sampling:
        return text[:max_chars]
    # Strip trailing References / Literaturverzeichnis / Bibliography if found past 55% of document
    cutoff_start = int(len(text) * 0.55)
    m = re.search(
        r"\n\s*(?:references|literatur(?:verzeichnis)?|bibliography|quellenverzeichnis|danksagung)\s*\n",
        text[cutoff_start:],
        flags=re.IGNORECASE,
    )
    body = text[: cutoff_start + m.start()] if m else text
    outline = extract_chapter_outline(body)
    budget = max(8000, max_chars - len(outline))
    if len(body) <= budget:
        return outline + body
    h_n = int(budget * 0.40)
    m_n = int(budget * 0.35)
    t_n = budget - h_n - m_n
    mid_start = max(h_n, (len(body) - m_n) // 2)
    return outline + body[:h_n] + "\n...\n" + body[mid_start : mid_start + m_n] + "\n...\n" + body[-t_n:]


def load_routed_texts(
    data_root: Path,
    gold: dict[str, dict[str, Any]],
    ids: list[str],
    route: str,
    max_chars: int,
    is_train: bool,
    quality_fallback: bool = False,
    hmt_sampling: bool = False,
    min_content_chars: int = 1200,
    max_single_char_ratio: float = 0.12,
) -> tuple[list[str], dict[str, str]]:
    """Loads routed text per paper and prepends compact metadata header (bibtex_type + title).

    When `quality_fallback=True`, rejects cover-page-only / empty parser outputs (< `min_content_chars`)
    and OCR-kerning-corrupted outputs (`single_char_ratio > max_single_char_ratio`) in favor of cleaner
    fallback parsers (e.g. Marker OCR / full text), and applies `dekernel_ocr` if all candidates are spaced.
    When `hmt_sampling=True`, strips trailing reference sections and samples Head (40%) + Mid (35%) + Tail (25%).
    """
    dir_list = TRAIN_DIRS[route] if is_train else DEV_FALLBACK_DIRS[route]
    texts: list[str] = []
    sources: dict[str, str] = {}
    for zid in ids:
        rec = gold.get(zid) or {}
        btype = str(rec.get("bibtex_type") or "unknown").strip()
        title = str(rec.get("bibtex_title") or "").strip()[:240]
        header = f"[bibtex_type: {btype}] {title}\n"
        found = None
        candidates: list[tuple[str, str, float]] = []
        for dir_spec, suffixes in dir_list:
            hit = read_paper_text(data_root / dir_spec, zid, suffixes)
            if not hit:
                continue
            src_name = Path(dir_spec).name
            if not quality_fallback:
                found = (strip_references_and_sample(hit, max_chars, hmt_sampling), src_name)
                break
            scr = single_char_ratio(hit)
            if len(hit) >= min_content_chars and scr <= max_single_char_ratio:
                found = (strip_references_and_sample(hit, max_chars, hmt_sampling), src_name)
                break
            candidates.append((hit, src_name, scr))
        if found is None and candidates:
            # Prefer candidates meeting min_content_chars, then lowest OCR single_char_ratio, then longest text
            candidates.sort(key=lambda c: (len(c[0]) >= min_content_chars, -c[2], len(c[0])), reverse=True)
            best_hit, best_src, best_scr = candidates[0]
            if best_scr > max_single_char_ratio:
                best_hit = dekernel_ocr(best_hit)
                best_src = f"{best_src}+dekernel"
            found = (strip_references_and_sample(best_hit, max_chars, hmt_sampling), best_src)
        if found is None:
            abstract = str(rec.get("bibtex_abstractNote") or "").strip()
            texts.append((header + abstract)[:max_chars])
            sources[zid] = "metadata_only"
        else:
            texts.append(header + found[0])
            sources[zid] = found[1]
    return texts, sources


def extract_field_labels(
    train_gold: dict[str, dict[str, Any]],
    field: str,
    min_support: int = 5,
) -> tuple[list[str], dict[str, str]]:
    """Determines target label vocabulary strictly from Train-908 (plus term->cat map for eco_type)."""
    counts: Counter[str] = Counter()
    term_cats: dict[str, Counter[str]] = defaultdict(Counter)

    for rec in train_gold.values():
        if field == "habitat":
            vals = {str(v).strip() for v in (rec.get("habitat") or []) if str(v).strip()}
        elif field == "species_group":
            vals = {str(t.get("species_group")).strip() for t in (rec.get("taxa") or []) if isinstance(t, dict) and t.get("species_group")}
        elif field == "biodiversity_level":
            vals = {str(v).strip() for v in (rec.get("biodiversity_level") or []) if str(v).strip()}
        elif field == "biodiversity_variable":
            vals = {str(v).strip() for v in (rec.get("biodiversity_variable") or []) if str(v).strip()}
        elif field == "ecosystem_type":
            vals = set()
            for e in rec.get("ecosystem_type") or []:
                if not isinstance(e, dict):
                    continue
                c = str(e.get("category") or "").strip()
                t = str(e.get("term") or "").strip()
                if c:
                    vals.add(f"CAT::{c}")
                if t:
                    vals.add(f"TERM::{t}")
                    if c:
                        term_cats[t][c] += 1
        elif field == "ecosystem_service":
            vals = set()
            for s in rec.get("ecosystem_service") or []:
                if not isinstance(s, dict):
                    continue
                c = str(s.get("category") or "").strip()
                t = str(s.get("term") or "").strip()
                if c:
                    vals.add(f"CAT::{c}")
                if t:
                    vals.add(f"TERM::{t}")
                    if c:
                        term_cats[t][c] += 1
        else:
            raise ValueError(f"Unsupported field: {field}")
        for v in vals:
            counts[v] += 1

    labels = sorted(k for k, cnt in counts.items() if cnt >= min_support)
    term_to_cat = {t: cnt.most_common(1)[0][0] for t, cnt in term_cats.items()}
    return labels, term_to_cat


def record_label_set(rec: dict[str, Any], field: str) -> set[str]:
    """Extracts the ground-truth label set for a single record in internal head notation."""
    if field == "habitat":
        return {str(v).strip() for v in (rec.get("habitat") or []) if str(v).strip()}
    if field == "species_group":
        return {str(t.get("species_group")).strip() for t in (rec.get("taxa") or []) if isinstance(t, dict) and t.get("species_group")}
    if field == "biodiversity_level":
        return {str(v).strip() for v in (rec.get("biodiversity_level") or []) if str(v).strip()}
    if field == "biodiversity_variable":
        return {str(v).strip() for v in (rec.get("biodiversity_variable") or []) if str(v).strip()}
    if field == "ecosystem_type":
        vals: set[str] = set()
        for e in rec.get("ecosystem_type") or []:
            if not isinstance(e, dict):
                continue
            if e.get("category"):
                vals.add(f"CAT::{str(e['category']).strip()}")
            if e.get("term"):
                vals.add(f"TERM::{str(e['term']).strip()}")
        return vals
    if field == "ecosystem_service":
        vals_s: set[str] = set()
        for s in rec.get("ecosystem_service") or []:
            if not isinstance(s, dict):
                continue
            if s.get("category"):
                vals_s.add(f"CAT::{str(s['category']).strip()}")
            if s.get("term"):
                vals_s.add(f"TERM::{str(s['term']).strip()}")
        return vals_s
    raise ValueError(f"Unsupported field: {field}")


def paper_label_matrix(gold: dict[str, dict[str, Any]], ids: list[str], field: str, labels: list[str]) -> np.ndarray:
    """Builds (n_papers, n_labels) float32 binary target matrix."""
    mat = np.zeros((len(ids), len(labels)), dtype=np.float32)
    idx = {v: i for i, v in enumerate(labels)}
    for row, zid in enumerate(ids):
        for v in record_label_set(gold.get(zid, {}), field):
            if v in idx:
                mat[row, idx[v]] = 1.0
    return mat


def kfold_indices(n: int, k: int = N_FOLDS, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic 5-fold split matching habitat_detector_v3b_window_ft.py."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    return [(np.concatenate([folds[j] for j in range(k) if j != i]), folds[i]) for i in range(k)]


def best_thresholds(scores: np.ndarray, labels: np.ndarray, grid: np.ndarray = THRESHOLD_GRID) -> list[float]:
    """Per-label threshold maximizing label-F1 strictly on Train-OOF probabilities."""
    thresholds: list[float] = []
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


def build_model(backbone_id: str, num_labels: int):
    """e5 backbone with mean pooling + dropout + linear multi-label head."""
    import torch.nn as nn
    from transformers import AutoModel

    class E5MultiLabel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = AutoModel.from_pretrained(backbone_id)
            hidden = self.backbone.config.hidden_size
            self.dropout = nn.Dropout(0.1)
            self.classifier = nn.Linear(hidden, num_labels)

        def forward(self, input_ids, attention_mask):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return self.classifier(self.dropout(pooled))

    return E5MultiLabel()


def make_token_windows(tokenizer, text: str, prefix: str = E5_PASSAGE_PREFIX) -> list[list[int]]:
    """Splits one paper into overlapping 512-token windows (stride 256)."""
    if not text.strip():
        return []
    ids = tokenizer(
        f"{prefix}{text}",
        add_special_tokens=True,
        truncation=True,
        max_length=4096,
    )["input_ids"]
    windows: list[list[int]] = []
    step = MAX_TOKENS - WINDOW_STRIDE_TOKENS
    for start in range(0, len(ids), step):
        chunk = ids[start : start + MAX_TOKENS]
        if len(chunk) < 16 and windows:
            windows[-1] = windows[-1] + chunk
        else:
            windows.append(chunk)
        if start + MAX_TOKENS >= len(ids):
            break
    return windows


class WindowDataset:
    """Flattened (window_input_ids, paper_label_vector) pairs."""

    def __init__(self, tokenizer, texts: list[str], labels: np.ndarray, prefix: str = E5_PASSAGE_PREFIX):
        self.rows: list[tuple[list[int], np.ndarray]] = []
        for text, label in zip(texts, labels):
            for window in make_token_windows(tokenizer, text, prefix=prefix):
                self.rows.append((window, label))

    def __len__(self) -> int:
        return len(self.rows)


def predict_paper_probs(
    model, tokenizer, texts: list[str], num_labels: int, batch_size: int = 32, prefix: str = E5_PASSAGE_PREFIX
) -> np.ndarray:
    """Window-level inference with paper-level MAX aggregation per label."""
    import torch

    device = next(model.parameters()).device
    model.eval()
    paper_probs = np.zeros((len(texts), num_labels), dtype=np.float32)
    with torch.no_grad():
        for paper_idx, text in enumerate(texts):
            windows = make_token_windows(tokenizer, text, prefix=prefix)
            if not windows:
                continue
            probs = []
            for start in range(0, len(windows), batch_size):
                chunk = windows[start : start + batch_size]
                maxlen = max(len(w) for w in chunk)
                pad = tokenizer.pad_token_id
                input_ids = torch.full((len(chunk), maxlen), pad, dtype=torch.long)
                attention = torch.zeros((len(chunk), maxlen), dtype=torch.long)
                for b, window in enumerate(chunk):
                    input_ids[b, : len(window)] = torch.tensor(window, dtype=torch.long)
                    attention[b, : len(window)] = 1
                input_ids = input_ids.to(device)
                attention = attention.to(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(input_ids=input_ids, attention_mask=attention)
                probs.append(torch.sigmoid(logits.float()).cpu().numpy())
            paper_probs[paper_idx] = np.concatenate(probs, axis=0).max(axis=0)
    return paper_probs


def train_one_model(
    backbone_id: str,
    tokenizer,
    texts: list[str],
    labels_np: np.ndarray,
    epochs: int,
    batch_size: int,
    val_texts: list[str] | None = None,
):
    """Trains one window-level multi-label e5 model with clamped pos_weight BCE."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_labels = labels_np.shape[1]
    model = build_model(backbone_id, num_labels).to(device)

    pos = labels_np.sum(axis=0)
    neg = len(labels_np) - pos
    pw = np.clip(neg / np.clip(pos, 1.0, None), 1.0, POS_WEIGHT_CAP)
    pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    prefix = E5_PASSAGE_PREFIX if "e5" in backbone_id.lower() else ""
    dataset = WindowDataset(tokenizer, texts, labels_np, prefix=prefix)
    print(f"    windows: {len(dataset)}", flush=True)

    def collate(indices):
        pad = tokenizer.pad_token_id
        batch = [dataset.rows[i] for i in indices]
        maxlen = max(len(r[0]) for r in batch)
        input_ids = torch.full((len(batch), maxlen), pad, dtype=torch.long)
        attention = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for b, (window, _) in enumerate(batch):
            input_ids[b, : len(window)] = torch.tensor(window, dtype=torch.long)
            attention[b, : len(window)] = 1
        y = torch.from_numpy(np.stack([r[1] for r in batch])).float()
        return input_ids, attention, y

    loader = DataLoader(list(range(len(dataset))), batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(1, len(loader) * epochs)
    warmup = max(1, int(total_steps * WARMUP_RATIO))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_bf16 = device.type == "cuda" and "deberta" not in backbone_id.lower()
    model.train()
    for epoch in range(epochs):
        running = 0.0
        for input_ids, attention, y in loader:
            input_ids, attention, y = input_ids.to(device), attention.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids=input_ids, attention_mask=attention)
                loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
        print(f"    epoch {epoch + 1}/{epochs} avg loss {running / max(1, len(loader)):.4f}", flush=True)

    val_probs = (
        predict_paper_probs(model, tokenizer, val_texts, num_labels, batch_size, prefix=prefix)
        if val_texts is not None
        else None
    )
    return model, val_probs


def decode_predictions(
    field: str,
    ids: list[str],
    scores: np.ndarray,
    labels: list[str],
    thresholds: list[float],
    term_to_cat: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Converts thresholded probability rows into official BiodiversityExtraction JSON records."""
    records: dict[str, dict[str, Any]] = {}
    for i, zid in enumerate(ids):
        active = [labels[j] for j in range(len(labels)) if scores[i, j] >= thresholds[j]]
        rec: dict[str, Any] = {"zotitem_ptr_id": zid}
        if field == "habitat":
            rec["habitat"] = active
        elif field == "species_group":
            rec["taxa"] = [
                {"species_group": sg, "scientific_name": None, "german_name": None, "collective_term": False}
                for sg in active
            ]
        elif field == "biodiversity_level":
            rec["biodiversity_level"] = active
        elif field == "biodiversity_variable":
            rec["biodiversity_variable"] = active
        elif field == "ecosystem_type":
            cats = {x[len("CAT::") :] for x in active if x.startswith("CAT::")}
            terms = [x[len("TERM::") :] for x in active if x.startswith("TERM::")]
            entries: list[dict[str, Any]] = []
            used_cats: set[str] = set()
            for t in terms:
                c = term_to_cat.get(t)
                entries.append({"category": c, "term": t})
                if c:
                    used_cats.add(c)
            for c in sorted(cats - used_cats):
                entries.append({"category": c, "term": None})
            rec["ecosystem_type"] = entries
        elif field == "ecosystem_service":
            cats = {x[len("CAT::") :] for x in active if x.startswith("CAT::")}
            terms = [x[len("TERM::") :] for x in active if x.startswith("TERM::")]
            entries_s: list[dict[str, Any]] = []
            used_cats_s: set[str] = set()
            for t in terms:
                c = term_to_cat.get(t)
                entries_s.append({"category": c, "term": t})
                if c:
                    used_cats_s.add(c)
            for c in sorted(cats - used_cats_s):
                entries_s.append({"category": c, "term": None})
            rec["ecosystem_service"] = entries_s
        records[zid] = rec
    return records


class _GpuPowerMonitor:
    """Lightweight background nvidia-smi power monitor for compute & CO2eq logging."""

    def __init__(self, interval_s: float = 5.0) -> None:
        self.interval_s = interval_s
        self.samples_w: list[float] = []
        self._stop = False
        self._thread = None
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        self.gpu_idx = cvd if cvd.isdigit() else "0"

    def _poll(self) -> None:
        import subprocess
        while not self._stop:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", f"--id={self.gpu_idx}", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                ).decode("utf-8").strip()
                val = float(out.splitlines()[0].strip())
                if val > 0:
                    self.samples_w.append(val)
            except Exception:
                pass
            for _ in range(int(self.interval_s * 5)):
                if self._stop:
                    break
                time.sleep(0.2)

    def start(self) -> None:
        import threading
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self, runtime_seconds: float, fallback_watts: float = 250.0) -> dict[str, Any]:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        avg_w = float(np.mean(self.samples_w)) if self.samples_w else fallback_watts
        peak_w = float(np.max(self.samples_w)) if self.samples_w else fallback_watts
        gpu_kwh = (avg_w * runtime_seconds) / 3_600_000.0
        # German electricity grid intensity (UBA 2024): ~380 g CO2eq/kWh
        co2_g_de = gpu_kwh * 380.0
        return {
            "gpu_power_samples": len(self.samples_w),
            "avg_power_watts": round(avg_w, 2),
            "peak_power_watts": round(peak_w, 2),
            "gpu_energy_kwh": round(gpu_kwh, 6),
            "est_co2_grams_de": round(co2_g_de, 3),
            "grid_intensity_g_per_kwh": 380.0,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune window-level encoder detector for one C1/C2b field.")
    parser.add_argument(
        "--field",
        choices=["habitat", "species_group", "ecosystem_type", "biodiversity_level", "ecosystem_service", "biodiversity_variable"],
        required=True,
    )
    parser.add_argument("--route", choices=["firstpages", "grobid"], default="grobid")
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--backbone", default="intfloat/multilingual-e5-base")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--quality-fallback", action="store_true", help="Enable OCR kerning/empty-text fallback to Marker/full-text.")
    parser.add_argument("--hmt-sampling", action="store_true", help="Strip trailing reference section and use Head(40%)+Mid(35%)+Tail(25%) sampling.")
    parser.add_argument("--train-gold-path", default=None, help="Optional custom train JSONL (e.g., Train-908 Gold U Silver); strictly verified zero Dev overlap.")
    parser.add_argument("--data-root", default="data/habitat_bundle")
    parser.add_argument("--out-root", default="out/c1_encoders")
    parser.add_argument("--model-id", default=None)
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer

    model_id = args.model_id or f"c1_{args.field}_e5_base_{args.route}_{args.epochs}ep"
    data_root = Path(args.data_root).expanduser()
    out_dir = Path(args.out_root).expanduser() / model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    power_mon = _GpuPowerMonitor(interval_s=5.0)
    if torch.cuda.is_available():
        power_mon.start()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"[{model_id}] torch {torch.__version__} | GPU={gpu_name} | field={args.field} | route={args.route} | "
        f"max_chars={args.max_chars} | qfallback={args.quality_fallback}",
        flush=True,
    )

    train_gold_path = Path(args.train_gold_path).expanduser() if args.train_gold_path else (data_root / "gold" / "train.jsonl")
    train_gold = load_jsonl(train_gold_path)
    dev_gold = load_jsonl(data_root / "gold" / "dev.jsonl")
    dev_new_path = data_root / "gold" / "dev_new.jsonl"
    dev_new_gold = load_jsonl(dev_new_path) if dev_new_path.exists() else None
    dev_ids = [l.strip() for l in (data_root / "gold" / "dev_100_ids.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_ids = sorted(train_gold.keys())
    assert not (set(train_ids) & set(dev_ids)), "ZERO-LEAKAGE VIOLATION: train_ids overlaps dev_ids!"

    labels, term_to_cat = extract_field_labels(train_gold, args.field, min_support=args.min_support)
    Y_train = paper_label_matrix(train_gold, train_ids, args.field, labels)
    train_texts, train_sources = load_routed_texts(
        data_root, train_gold, train_ids, args.route, args.max_chars, is_train=True,
        quality_fallback=args.quality_fallback, hmt_sampling=args.hmt_sampling,
    )
    dev_texts, dev_sources = load_routed_texts(
        data_root, dev_gold, dev_ids, args.route, args.max_chars, is_train=False,
        quality_fallback=args.quality_fallback, hmt_sampling=args.hmt_sampling,
    )
    print(f"[{model_id}] labels={len(labels)} | train={len(train_ids)} (pos sum={int(Y_train.sum())}) | dev={len(dev_ids)}", flush=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    except Exception:
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.backbone, use_fast=False)
        except Exception:
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
            from tokenizers.models import WordPiece
            from tokenizers.normalizers import BertNormalizer
            from tokenizers.pre_tokenizers import BertPreTokenizer
            from tokenizers.processors import TemplateProcessing
            from transformers import PreTrainedTokenizerFast

            vocab_path = hf_hub_download(args.backbone, "vocab.txt", local_files_only=True)
            tok_backend = Tokenizer(WordPiece.from_file(vocab_path, unk_token="[UNK]"))
            tok_backend.normalizer = BertNormalizer(lowercase=False, strip_accents=False)
            tok_backend.pre_tokenizer = BertPreTokenizer()
            tok_backend.post_processor = TemplateProcessing(
                single="[CLS] $A [SEP]",
                pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                special_tokens=[("[CLS]", tok_backend.token_to_id("[CLS]")), ("[SEP]", tok_backend.token_to_id("[SEP]"))],
            )
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=tok_backend,
                unk_token="[UNK]",
                sep_token="[SEP]",
                pad_token="[PAD]",
                cls_token="[CLS]",
                mask_token="[MASK]",
            )

    # 5-fold OOF for strictly train-only threshold calibration
    oof = np.zeros_like(Y_train)
    for fold, (tr_idx, va_idx) in enumerate(kfold_indices(len(train_ids))):
        t0 = time.time()
        print(f"[{model_id}] fold {fold + 1}/{N_FOLDS}: train={len(tr_idx)}, val={len(va_idx)}", flush=True)
        _, va_probs = train_one_model(
            args.backbone,
            tokenizer,
            [train_texts[i] for i in tr_idx],
            Y_train[tr_idx],
            epochs=args.epochs,
            batch_size=args.batch_size,
            val_texts=[train_texts[i] for i in va_idx],
        )
        oof[va_idx] = va_probs
        print(f"[{model_id}] fold {fold + 1} done in {time.time() - t0:.1f}s", flush=True)

    thresholds = best_thresholds(oof, Y_train)
    tuned_thresholds = [min(0.95, t + 0.05) for t in thresholds]
    print(f"[{model_id}] OOF thresholds computed ({len(thresholds)} labels)", flush=True)

    # Final model trained on all 908 train papers
    t0_final = time.time()
    print(f"[{model_id}] training final model on all {len(train_ids)} train papers", flush=True)
    model, _ = train_one_model(args.backbone, tokenizer, train_texts, Y_train, epochs=args.epochs, batch_size=args.batch_size)
    final_train_s = round(time.time() - t0_final, 1)
    print(f"[{model_id}] final model done in {final_train_s:.1f}s", flush=True)
    prefix = E5_PASSAGE_PREFIX if "e5" in args.backbone.lower() else ""
    t0_inf = time.time()
    dev_scores = predict_paper_probs(model, tokenizer, dev_texts, len(labels), args.batch_size, prefix=prefix)
    dev_inf_s = round(time.time() - t0_inf, 2)

    preds_def = decode_predictions(args.field, dev_ids, dev_scores, labels, thresholds, term_to_cat)
    preds_pt = decode_predictions(args.field, dev_ids, dev_scores, labels, tuned_thresholds, term_to_cat)

    sys.path.insert(0, str(data_root / "evaluator"))
    from evaluator import evaluate_predictions, format_report

    res_def = evaluate_predictions(dev_gold, preds_def, filter_ids=set(dev_ids))
    res_pt = evaluate_predictions(dev_gold, preds_pt, filter_ids=set(dev_ids))
    report_def = format_report(f"{model_id} [v1_old] (default OOF thresholds)", res_def)
    report_pt = format_report(f"{model_id} [v1_old] (ptuned +0.05)", res_pt)
    print(report_def, flush=True)
    print(report_pt, flush=True)

    if dev_new_gold is not None:
        res_new_def = evaluate_predictions(dev_new_gold, preds_def, filter_ids=set(dev_ids))
        res_new_pt = evaluate_predictions(dev_new_gold, preds_pt, filter_ids=set(dev_ids))
        rep_new_def = format_report(f"{model_id} [v2_new] (default OOF thresholds)", res_new_def)
        rep_new_pt = format_report(f"{model_id} [v2_new] (ptuned +0.05)", res_new_pt)
        print(rep_new_def, flush=True)
        print(rep_new_pt, flush=True)
        (out_dir / f"{model_id}_dev_new_report.txt").write_text(rep_new_def + "\n" + rep_new_pt, encoding="utf-8")
        (out_dir / f"{model_id}_dev_new_metrics.json").write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "field": args.field,
                    "default": res_new_def,
                    "ptuned": res_new_pt,
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    (out_dir / f"{model_id}_report.txt").write_text(report_def + "\n" + report_pt, encoding="utf-8")
    for suffix, preds_obj, res_obj, thrs in (
        ("", preds_def, res_def, thresholds),
        ("_ptuned", preds_pt, res_pt, tuned_thresholds),
    ):
        with open(out_dir / f"{model_id}{suffix}_predictions.jsonl", "w", encoding="utf-8") as fh:
            for z in dev_ids:
                fh.write(json.dumps(preds_obj[z], ensure_ascii=False) + "\n")
        (out_dir / f"{model_id}{suffix}_metrics.json").write_text(
            json.dumps(
                {"model_id": f"{model_id}{suffix}", "field": args.field, "metrics": res_obj, "thresholds": dict(zip(labels, thrs))},
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    np.savez(
        out_dir / f"{model_id}_dev_scores.npz",
        dev_scores=dev_scores,
        oof=oof,
        labels=np.array(labels, dtype=object),
        thresholds=np.array(thresholds, dtype=np.float32),
        dev_ids=np.array(dev_ids, dtype=object),
    )

    total_runtime_s = round(time.time() - t_start, 1)
    energy_info = power_mon.stop(total_runtime_s) if torch.cuda.is_available() else {}
    param_count = int(sum(p.numel() for p in model.parameters()))
    run_info = {
        "model_id": model_id,
        "field": args.field,
        "backbone": args.backbone,
        "param_count": param_count,
        "route": args.route,
        "quality_fallback": args.quality_fallback,
        "max_chars": args.max_chars,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_labels": len(labels),
        "labels": labels,
        "term_to_cat": term_to_cat,
        "seed": SEED,
        "runtime_seconds": total_runtime_s,
        "final_model_train_seconds": final_train_s,
        "dev100_inference_seconds": dev_inf_s,
        "gpu": gpu_name,
        "host": platform.node(),
        "energy": energy_info,
        "train_sources_summary": dict(Counter(train_sources.values())),
        "dev_sources_summary": dict(Counter(dev_sources.values())),
    }
    (out_dir / f"{model_id}_run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    # Append compute & carbon entry to shared out_root log for Teodor's carbon report
    carbon_log = Path(args.out_root).expanduser() / "compute_carbon_log.jsonl"
    with open(carbon_log, "a", encoding="utf-8") as cf:
        cf.write(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "model_id": model_id,
                    "field": args.field,
                    "backbone": args.backbone,
                    "param_count": param_count,
                    "quality_fallback": args.quality_fallback,
                    "epochs": args.epochs,
                    "total_runtime_s": total_runtime_s,
                    "final_train_s": final_train_s,
                    "dev100_inf_s": dev_inf_s,
                    "gpu": gpu_name,
                    "host": platform.node(),
                    **energy_info,
                },
                ensure_ascii=False,
            ) + "\n"
        )

    model_dir = out_dir / "model"
    # Save config + tokenizer + complete full_model_state.pt (skip duplicate model.safetensors; saves ~50% disk/cloud)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.config.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    torch.save({"state_dict": model.state_dict(), "labels": labels, "term_to_cat": term_to_cat}, model_dir / "full_model_state.pt")
    print(
        f"[{model_id}] DONE in {total_runtime_s:.1f}s | params={param_count/1e6:.1f}M | "
        f"energy={energy_info.get('gpu_energy_kwh', 0):.5f} kWh (~{energy_info.get('est_co2_grams_de', 0):.2f} g CO2eq) -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
