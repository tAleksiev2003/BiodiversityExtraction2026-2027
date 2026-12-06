# Reproduction Guide for Teammates (`lennard_testing`)

This guide explains how to reproduce our **3 flagship pipelines** on `Dev-100` (`data/gold/dev_100_ids.txt`) and how to place the optional trained encoder artifacts shared via TU Nextcloud.

> **Data hygiene:** Never upload course PDFs (`data/raw_pdfs/`) or gold labels (`data/gold/`) to any cloud folder or git repository. The TU Nextcloud share contains **only** our self-trained encoder weights / `.npz` score matrices.

---

## Overview: Which Recipe to Run?

| Recipe | Model & Requirements | Dev-100 C1 | C1+C2b | Micro | Needs Cloud Weights? |
|---|---|---:|---:|---:|---|
| **0. Phase-9 #1 Overall (Single-Provider)** | DeepSeek-4.1 + 16-Enc `qfallback` + OOF Service Gate + 90k Megabook HMT + 3× SC `eco_term` | **0.7013** | **0.5518** | **0.5533** | **Yes** (`<1 MB` scores or 12 GB weights) |
| **1. 1-Call CPU-Only** *(simplest)* | DeepSeek-4.1 (1 call/paper, CPU only) | **0.6504** *(0.6548 w/ R2d)* | 0.5017 | 0.5079 | **No** (0 MB) |
| **2. Zero-LLM Meta-Stacker** *(0 API calls)* | 16 small encoders (`12× e5` + `4× gbert-base`, `--quality-fallback`) + OOF LogReg | **0.6635** | 0.3686 *(0.4063 w/ S1)* | 0.4357 | **Yes** (`<1 MB` scores or 12 GB weights) |
| **3a. 1-Call DS + 16-Enc OOF-Meta** | DeepSeek-4.1 (1 call) + 16-Enc OOF-Meta (`hab+eco+lvl`) | **0.6764** | 0.5168 | 0.5236 | **Yes** (`<1 MB` scores) |
| **3b. Open-Weights #1 (No DeepSeek!)** | Qwen3.6-27B (~1.51 calls) + OOF-Meta + Hier. `eco_term` | **0.6738** | **0.5612** | 0.5089 | **Yes** (`<1 MB` scores) |
| *Reference: Minh-DS (Pipeline F)* | *DeepSeek-4.1 (2 calls, full-doc, GPU-OCR)* | *0.6508* | *0.5389* | *0.5032* | — |

---

## 0. Prerequisites (One-Time Setup)

```bash
git clone git@github.com:tAleksiev2003/BiodiversityExtraction2026-2027.git
cd BiodiversityExtraction2026-2027
git checkout lennard_testing

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. **Course data (local only, gitignored):** Place `data/gold/{train.jsonl,dev.jsonl,dev_100_ids.txt}` and `data/raw_pdfs/{train,dev}/` from the course distribution.
2. **API key (only for Recipes 1 & 3):**
   - For **SAIA** (`deepseek-v4.1-flash-1017`, `meta-llama-3.1-8b-instruct`): export `SAIA_API_KEY` (or put it in `.env`).
   - For **HU** (`hu-reasoning` / Qwen3.6-27B): connect to the HU bridge / VPN as configured in `src/models/architectures/llm_sections_pipeline.py`.
3. **Optional GROBID Docker (recommended for best section parsing; otherwise falls back automatically to PyMuPDF/Marker):**
   ```bash
   docker run -d --name grobid -p 127.0.0.1:8070:8070 grobid/grobid:0.9.1-crf
   ```

---

## Shared TU Nextcloud Weights Layout

**Nextcloud Share Link:** https://tubcloud.tu-berlin.de/s/ZrAWnLabEnJJ53w *(password shared in team chat)*

Two packages are provided so teammates do not have to download unused models:

1. **`dev_scores_bundle.zip` (`< 3 MB`) — Fast Dev-100 Reproduction (recommended first):**
   Unzip directly into the repo root. It populates only the `.npz` OOF/dev probability matrices and run metadata (`*_dev_scores.npz`, `*_run_info.json`, `*_metrics.json`) under:
   ```text
   outputs/
   ├── habitat_detectors/
   │   └── hab_v3d_e5_base_wu_5ep/
   ├── c1_encoders/
   │   ├── c1_habitat_e5_small_grobid_5ep/
   │   ├── c1_habitat_e5_base_firstpages_5ep/
   │   ├── c1_biodiversity_level_e5_base_firstpages_5ep/
   │   ├── c1_biodiversity_level_e5_small_firstpages_5ep/
   │   ├── c1_biodiversity_level_e5_base_grobid_5ep/
   │   ├── c1_ecosystem_type_e5_base_grobid_5ep/
   │   ├── c1_ecosystem_type_e5_small_grobid_5ep/
   │   ├── c1_ecosystem_type_e5_base_firstpages_5ep/
   │   ├── c1_species_group_e5_base_grobid_5ep/
   │   ├── c1_species_group_e5_small_grobid_5ep/
   │   ├── c1_species_group_e5_base_firstpages_5ep/
   │   ├── c1_habitat_gbert_base_firstpages_5ep/
   │   ├── c1_biodiversity_level_gbert_base_grobid_5ep/
   │   ├── c1_ecosystem_type_gbert_base_grobid_5ep/
   │   └── c1_species_group_gbert_base_grobid_5ep/
   └── service_detectors/
       └── best_predictions.jsonl
   ```
2. **`phase9_dev_scores_bundle.zip` (`0.55 MB`) — Phase-9 Flagship (`C1 = 0.7013`) Scores & Megabook Checkpoint:**
   Unzip directly into the repo root to populate `outputs/phase9_sanitized_npz/`, `c1_zero_llm_multismall_oof_stacker_qfallback` (`0.6635`), `mbhmt90k` (23 Megabooks), and `ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm` (`0.7013`). Re-assemble in ~12s via `.venv/bin/python -u scripts/phase9_generalizable_assembly.py`.
3. **`parsed_text_marker_cache.zip` (`10.9 MB`, 146 files) & `parsed_text_grobid_cache.zip` (`42.0 MB`, 1,053 files) — Pre-Parsed Text Caches (University TU Cloud only):**
   Unzip directly into the repo root to populate `data/parsed_text/{marker_dev,marker_train,grobid_dev,grobid_train}/` without needing to run Marker GPU OCR or a local GROBID Docker server. Required for `--quality-fallback` (OCR de-kerning & Marker fallback on scanned PDFs).
4. **`encoder_weights_12models/` (`~12 GB` total for all 16 deduplicated models: 12× `e5` + 4× `110M gbert-base`):**
   Contains each encoder's `model/` directory (`full_model_state.pt`, tokenizer, config) for running independent Stage-2 inference on `Dev-100` (`--quality-fallback`) or **new unseen PDFs** (`Test-500`). Excluded: rejected `e5-large` and `ecosystem_service` models.

---

## Recipe 1 — 1-Call CPU-Only DeepSeek-4.1 (`0.6504` / `0.6548` C1)

Requires **no GPU** and **no Nextcloud download**. Runs via our unified production CLI (`scripts/run_production_pipeline.py`):

```bash
# Default (Holdout-50 verified generalization stack, without R2d -> 0.6504 CPU-only / 0.6546 w/ hab_v3d):
.venv/bin/python -u scripts/run_production_pipeline.py --mode shared_task --execute

# Optional: include --with-r2d (0.6548 CPU-only / 0.6590 w/ hab_v3d on Dev-100):
.venv/bin/python -u scripts/run_production_pipeline.py --mode shared_task --with-r2d --execute

# Domain-neutral mode (zero DB-specific post-processing quirks, for general real-world papers):
.venv/bin/python -u scripts/run_production_pipeline.py --mode real_world --execute
```

*(If `outputs/habitat_detectors/hab_v3d_e5_base_wu_5ep/hab_v3d_e5_base_wu_5ep_ptuned_predictions.jsonl` is present from the Nextcloud `<3 MB` bundle, `run_production_pipeline.py` automatically attaches it; otherwise it runs 100% CPU-only.)*

---

## Recipe 2 — Zero-LLM 12-Encoder OOF Meta-Stacker (`0.6559` C1, 0 API Calls)

### Recommended for Teammates: Stage-2 Independent Inference Verification (~1–2 min GPU / ~10–15 min CPU)

To independently verify that our trained weights actually reproduce our exact Dev-100 probabilities (no hidden bugs or leakage in the pre-computed `.npz` files), download `encoder_weights_12models/` (~10.3 GB, deduplicated) from the TU Nextcloud share into `outputs/` and run:

```bash
# 1. Independently re-score all 100 Dev papers from the saved full_model_state.pt weights
#    (auto-detects CUDA / Apple MPS / CPU; prints max_abs_diff vs. saved .npz!):
.venv/bin/python -u scripts/predict_c1_encoders.py --split dev --overwrite-npz

# 2. Run the 5-fold Train-OOF Meta-Stacker on CPU (~10 min, 0 API calls):
.venv/bin/python -u scripts/c1_oof_meta_stacker.py --save-winner
```

*(For **Test-500**, pass `--split test --ids-file data/gold/test_500_ids.txt --gold-jsonl data/gold/test.jsonl` to `predict_c1_encoders.py`.)*

### Quick Check Only: Using the `401 KB` Score Bundle (~10 min CPU, 0 API calls)

If you only want to verify the Meta-Stacker & combo evaluation without downloading the 10 GB weights, unzip `dev_scores_bundle.zip` (`401 KB`) into the repo root and run step 2 above (`c1_oof_meta_stacker.py --save-winner`).

Outputs a validated CodaBench ZIP at:
`outputs/architectures/c1_zero_llm_multismall_oof_stacker/c1_zero_llm_multismall_oof_stacker_submission.zip`

### Compute Cost Reference (Why Stage-3 Full Retraining Is Optional)

| Verification Stage | What It Verifies | Compute & Runtime |
|---|---|---|
| **Stage 1 (`dev_scores_bundle.zip`, 401 KB)** | Meta-Stacker, post-processing, combos, evaluator | CPU only, **~10 min** |
| **Stage 2 (`encoder_weights_12models/`, ~10.3 GB) *(Recommended)*** | **End-to-end independent inference** from our trained weights on Dev-100 (or Test-500) + Meta-Stacker | GPU / Apple MPS: **~1–2 min** (+10 min CPU stacker); CPU-only: **~10–15 min** (+10 min stacker) |
| **Stage 3 (Full retraining from scratch, optional)** | Training code (`c1_encoder_suite_finetune.py`, 5-fold OOF + final model × 12 encoders) | **~2 hours** on an NVIDIA A100 GPU (not required for routine verification) |

```bash
# Optional Stage-3 retraining command (repeat per field/route/backbone if ever needed):
.venv/bin/python -u scripts/c1_encoder_suite_finetune.py \
  --field ecosystem_type --route grobid --max-chars 12000 \
  --backbone intfloat/multilingual-e5-base --epochs 5 --batch-size 32
```

---

## Recipe 3 — Top Hybrid Pipelines (`0.6718` 1-Call DS / `0.6738` Open-Weights #1)

1. **Run the 1-Call LLM base** (DeepSeek-4.1 via Recipe 1 above, or Qwen3.6-27B on HU):
   ```bash
   # Qwen3.6-27B base run on HU:
   .venv/bin/python -u src/models/architectures/llm_rag_sections.py \
     --provider hu --model hu-reasoning --rpm 15 \
     --auto-parser --clean-taxa --v4-prompt --bilingual-knn \
     --service-gate --eco-type-land-rule --service-sharpen --habitat-all --level-systematics-v2
   ```
2. **Run the 0-Call OOF Meta-Stacker** (Recipe 2 above) to produce `c1_zero_llm_multismall_oof_stacker` and `outputs/specialists/taxa_lexicon_candidates_dev100.json`.
3. **Run the 51-Call Hierarchical `eco_term` Drill-Down Specialist** (for our `0.6738` Qwen-27B #1):
   ```bash
   .venv/bin/python -u scripts/weak_llm_multicall_specialists.py \
     --provider hu --model hu-reasoning --rpm 15 --fields eco_term
   ```
   *(To also run the `Llama-3.1-8B` 1-call Taxa Specialist for the `0.6559 / 0.4607` 8B combo, pass `--provider saia --model meta-llama-3.1-8b-instruct --fields taxa`.)*
4. **Assemble & save all hybrid combos (0 extra API calls):**
   ```bash
   .venv/bin/python -u scripts/phase6_combo_eval.py --save-winners
   ```

---

## Validating Any CodaBench Submission ZIP

Before uploading any ZIP to CodaBench, verify exact ID coverage, valid JSONL, and 100% schema enum compliance:

```bash
.venv/bin/python scripts/run_production_pipeline.py \
  --validate-zip outputs/architectures/<run_id>/<run_id>_submission.zip \
  --expected-ids data/gold/dev_100_ids.txt
```

Expected output: `Validation PASSED ... (100 records, 0 errors)`.
