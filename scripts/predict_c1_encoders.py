#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Independent End-to-End Inference for Trained C1 Small Encoders
========================================================================================
- Purpose:
    Allows teammates to independently verify our 12 trained `multilingual-e5-base` /
    `multilingual-e5-small` checkpoints (`full_model_state.pt`) from scratch on Dev-100
    (Stage-2 verification) OR score any new unseen PDFs (e.g. Test-500) without needing
    HuggingFace downloads or retraining!

- Compute & Runtime:
    - GPU (A100 / consumer CUDA / Apple Silicon MPS): ~5-10s per encoder (~1-2 min total
      for all 12 encoders on 100 papers; ~5-8 min for 500 papers).
    - CPU only: ~1 min per encoder (~10-15 min total for all 12 encoders on 100 papers).

- Usage:
    # Verify all 12 encoders independently on Dev-100 (compares against saved .npz if present):
    .venv/bin/python -u scripts/predict_c1_encoders.py --split dev

    # Score a new split (e.g. Test-500):
    .venv/bin/python -u scripts/predict_c1_encoders.py \
        --split test --ids-file data/gold/test_500_ids.txt --gold-jsonl data/gold/test.jsonl
========================================================================================
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.c1_encoder_suite_finetune import (
    decode_predictions,
    load_jsonl,
    load_routed_texts,
    predict_paper_probs,
)

DEFAULT_MODELS = [
    "outputs/habitat_detectors/hab_v3d_e5_base_wu_5ep",
    "outputs/c1_encoders/c1_habitat_e5_small_grobid_5ep",
    "outputs/c1_encoders/c1_habitat_e5_base_firstpages_5ep",
    "outputs/c1_encoders/c1_biodiversity_level_e5_base_firstpages_5ep",
    "outputs/c1_encoders/c1_biodiversity_level_e5_small_firstpages_5ep",
    "outputs/c1_encoders/c1_biodiversity_level_e5_base_grobid_5ep",
    "outputs/c1_encoders/c1_ecosystem_type_e5_base_grobid_5ep",
    "outputs/c1_encoders/c1_ecosystem_type_e5_small_grobid_5ep",
    "outputs/c1_encoders/c1_ecosystem_type_e5_base_firstpages_5ep",
    "outputs/c1_encoders/c1_species_group_e5_base_grobid_5ep",
    "outputs/c1_encoders/c1_species_group_e5_small_grobid_5ep",
    "outputs/c1_encoders/c1_species_group_e5_base_firstpages_5ep",
    "outputs/c1_encoders/c1_habitat_gbert_base_firstpages_5ep",
    "outputs/c1_encoders/c1_biodiversity_level_gbert_base_grobid_5ep",
    "outputs/c1_encoders/c1_ecosystem_type_gbert_base_grobid_5ep",
    "outputs/c1_encoders/c1_species_group_gbert_base_grobid_5ep",
]


def _pick_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


HABITAT_LABELS_DEFAULT = [
    "Agrar- und Offenland",
    "Binnengewässer und Auen",
    "Boden",
    "Küsten und Küstengewässer",
    "Urbane Räume",
    "Wald",
]


def load_offline_encoder(model_dir: Path, device, fallback_labels: list[str] | None = None):
    """Loads E5MultiLabel strictly from local config.json + full_model_state.pt (no internet needed)."""
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    state_bundle = torch.load(model_dir / "full_model_state.pt", map_location="cpu", weights_only=False)
    if isinstance(state_bundle, dict) and "state_dict" in state_bundle:
        state_dict = state_bundle["state_dict"]
        labels = list(state_bundle["labels"])
        term_to_cat = dict(state_bundle.get("term_to_cat") or {})
    else:
        state_dict = state_bundle
        labels = list(fallback_labels or HABITAT_LABELS_DEFAULT)
        term_to_cat = {}

    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    except Exception:
        from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast

        tok = Tokenizer(models.WordPiece.from_file(str(model_dir / "vocab.txt"), unk_token="[UNK]"))
        tok.normalizer = normalizers.BertNormalizer(lowercase=False, strip_accents=False)
        tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tok.decoder = decoders.WordPiece()
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            unk_token="[UNK]",
            sep_token="[SEP]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            mask_token="[MASK]",
            model_max_length=512,
        )

    class E5MultiLabel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = AutoModel.from_config(cfg)
            self.dropout = nn.Dropout(0.1)
            self.classifier = nn.Linear(cfg.hidden_size, len(labels))

        def forward(self, input_ids, attention_mask):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return self.classifier(self.dropout(pooled))

    model = E5MultiLabel()
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, tokenizer, labels, term_to_cat


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent inference for trained C1 small encoders.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--ids-file", default="data/gold/dev_100_ids.txt")
    parser.add_argument("--gold-jsonl", default="data/gold/dev.jsonl")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--models", nargs="*", default=None, help="Specific model directories to run (default: all 12)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite-npz", action="store_true", help="Overwrite *_dev_scores.npz dev_scores with fresh inference")
    parser.add_argument("--quality-fallback", action="store_true", help="Enable OCR de-kerning & empty/cover-page parser fallback")
    parser.add_argument("--weights-root", default=None, help="Optional root dir containing <model_name>/model/full_model_state.pt")
    parser.add_argument("--out-npz-dir", default=None, help="Optional directory to write fresh <model_name>_dev_scores.npz without touching originals")
    args = parser.parse_args()

    t_all = time.time()
    device = _pick_device()
    print(f"Independent C1 Encoder Inference | device={device} | split={args.split} | quality_fallback={args.quality_fallback}", flush=True)

    ids = [l.strip() for l in (REPO_ROOT / args.ids_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    meta_records = load_jsonl(REPO_ROOT / args.gold_jsonl) if (REPO_ROOT / args.gold_jsonl).exists() else {z: {"zotitem_ptr_id": z} for z in ids}
    model_dirs = [REPO_ROOT / m for m in (args.models or DEFAULT_MODELS)]
    out_npz_dir = Path(args.out_npz_dir) if args.out_npz_dir else None
    if out_npz_dir:
        out_npz_dir.mkdir(parents=True, exist_ok=True)

    for mdir in model_dirs:
        if args.weights_root:
            wdir = Path(args.weights_root) / mdir.parent.name / mdir.name / "model"
            if not (wdir / "full_model_state.pt").exists():
                wdir = Path(args.weights_root) / mdir.name / "model"
        else:
            wdir = mdir / "model"
        wpath = wdir / "full_model_state.pt"
        if not wpath.exists():
            print(f"  [SKIP] {mdir.name}: missing {wpath}", flush=True)
            continue
        t0 = time.time()
        run_infos = list(mdir.glob("*_run_info.json"))
        ri = json.loads(run_infos[0].read_text(encoding="utf-8")) if run_infos else {}
        field = ri.get("field") or ("habitat" if "hab" in mdir.name else "unknown")
        route = ri.get("route") or ("firstpages" if "firstpages" in mdir.name else "grobid")
        max_chars = int(ri.get("max_chars") or (8000 if route == "firstpages" else 12000))

        texts, srcs = load_routed_texts(
            REPO_ROOT / args.data_root,
            meta_records,
            ids,
            route,
            max_chars,
            is_train=False,
            quality_fallback=args.quality_fallback,
        )
        model, tokenizer, labels, term_to_cat = load_offline_encoder(wdir, device)
        probs = predict_paper_probs(model, tokenizer, texts, len(labels), batch_size=args.batch_size)

        # Verify against existing dev_scores.npz if present on dev split
        verify_msg = ""
        existing_npzs = list(mdir.glob("*_dev_scores.npz"))
        if out_npz_dir is not None and existing_npzs:
            old = np.load(existing_npzs[0], allow_pickle=True)
            out_path = out_npz_dir / existing_npzs[0].name
            payload = {k: old[k] for k in old.files}
            payload["dev_scores"] = probs
            payload["dev_ids"] = np.array(ids, dtype=object)
            if "labels" not in payload:
                payload["labels"] = np.array(labels, dtype=object)
            np.savez(out_path, **payload)
            if "dev_scores" in old and old["dev_scores"].shape == probs.shape:
                diff = float(np.max(np.abs(old["dev_scores"].astype(np.float32) - probs)))
                verify_msg = f" | max_abs_diff_vs_saved={diff:.5f} -> {out_path.name}"
        elif args.split == "dev" and existing_npzs:
            old = np.load(existing_npzs[0], allow_pickle=True)
            if "dev_scores" in old and old["dev_scores"].shape == probs.shape:
                diff = float(np.max(np.abs(old["dev_scores"].astype(np.float32) - probs)))
                verify_msg = f" | max_abs_diff_vs_saved={diff:.5f}"
            if args.overwrite_npz:
                np.savez(
                    existing_npzs[0],
                    dev_scores=probs,
                    oof=old["oof"],
                    labels=old["labels"],
                    thresholds=old["thresholds"],
                    dev_ids=np.array(ids, dtype=object),
                )
        else:
            out_npz = mdir / f"{mdir.name}_{args.split}_scores.npz"
            thrs = np.load(existing_npzs[0], allow_pickle=True)["thresholds"] if existing_npzs else np.full(len(labels), 0.5, dtype=np.float32)
            np.savez(out_npz, scores=probs, labels=np.array(labels, dtype=object), thresholds=thrs, ids=np.array(ids, dtype=object))
            preds = decode_predictions(field, ids, probs, labels, [float(x) for x in thrs], term_to_cat)
            out_jsonl = mdir / f"{mdir.name}_{args.split}_predictions.jsonl"
            with open(out_jsonl, "w", encoding="utf-8") as fh:
                for z in ids:
                    fh.write(json.dumps(preds[z], ensure_ascii=False) + "\n")

        print(f"  [OK] {mdir.name:48s} | {len(ids)} papers in {time.time() - t0:5.1f}s{verify_msg}", flush=True)

    print(f"Done in {time.time() - t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
