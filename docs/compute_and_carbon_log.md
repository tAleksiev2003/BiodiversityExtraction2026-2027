# Compute & Carbon Log — Small Transformer Encoder Suite (`v2_new_encoders`, 20 Models)

> **Measurement Methodology:** Every training run sampled live GPU power draw via `nvidia-smi --query-gpu=power.draw` every 5 seconds on `gruenau9` (`NVIDIA A100 80GB PCIe`).
> Energy is computed as `kWh = (avg_power_watts * runtime_seconds) / 3,600,000`, and German electricity grid intensity uses **380 g CO₂eq/kWh** (UBA 2024).
> Training costs are reported **separately** from per-paper inference costs following Green AI / CodeCarbon standards: `E_total(N) = E_train + N * e_inf`.
> **Weight Storage Note (TU Cloud `NLP-Weights/v2_new/`):** Redundant backbone-only `model.safetensors` files are omitted; each model stores `model/full_model_state.pt` (complete backbone + head `state_dict` + label map) + `config.json` + tokenizer (~50% smaller, 100% offline-loadable via `scripts/predict_c1_encoders.py`).

---

## 1. Executive Totals (All 20 New Small Models, `--quality-fallback`, 5 Epochs)

| Cost Category | Total Time | GPU Energy (kWh) | Est. CO₂eq (DE, 380 g/kWh) | Amortizes? |
|---|---:|---:|---:|---|
| **One-Time Development (5-Fold CV + Final = 120 models)** | 5.74 h (20651 s) | **1.5956 kWh** | **606.3 g CO₂eq** | One-time R&D cost |
| **One-Time Production Re-Training (1× Final = 20 models)** | 65.4 min (3925 s) | **0.3034 kWh** | **115.3 g CO₂eq** | One-time deployment cost |
| **Ongoing Inference (All 20 Models on Dev-100)** | **56.2 s** (0.56 s/paper) | **0.00434 kWh** | **1.65 g CO₂eq** | Scales linearly (`~0.0165 g / paper`, €0 API) |
| **Local `GLiNER-small` (166M, Mac MPS, 0 training)** | **67.9 s** (Dev-100) | ~0.0005 kWh | ~0.19 g CO₂eq | Zero training, €0 API |

---

## 2. Per-Model Breakdown (`outputs/v2_new_encoders/compute_carbon_log.jsonl`)

| Model ID | Field | Backbone | Params | 5-Fold+Final (s) | Final Only (s) | Dev-100 Inf (s) | Avg W | Energy (kWh) | CO₂eq (g) | `v1_old` F1 | `v2_new` F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_habitat_scibert_firstpages_qf_5ep` | `habitat` | `allenai/scibert_scivocab_uncased` | 109.9M | 608.9 | 108.7 | 2.26 | 259 W | 0.0438 | 16.6 | 0.787 | 0.699 |
| `c1_biodiversity_variable_gbert_base_grobid_qf_5ep` | `biodiversity_variable` | `deepset/gbert-base` | 109.9M | 1130.3 | 206.0 | 2.54 | 275 W | 0.0863 | 32.8 | 0.384 (exact) | C2b BERTScore |
| `c1_ecosystem_type_scibert_grobid_qf_5ep` | `ecosystem_type` | `allenai/scibert_scivocab_uncased` | 109.9M | 1003.0 | 167.5 | 2.62 | 281 W | 0.0784 | 29.8 | 0.741/0.597 | 0.570/0.320 |
| `c1_biodiversity_variable_e5_base_grobid_qf_5ep` | `biodiversity_variable` | `intfloat/multilingual-e5-base` | 278.1M | 1070.3 | 198.1 | 2.83 | 266 W | 0.0792 | 30.1 | 0.318 (exact) | C2b BERTScore |
| `c1_species_group_scibert_grobid_qf_5ep` | `species_group` | `allenai/scibert_scivocab_uncased` | 109.9M | 880.1 | 172.5 | 2.57 | 280 W | 0.0684 | 26.0 | 0.610 | 0.460 |
| `c1_ecosystem_service_gbert_base_grobid_qf_5ep` | `ecosystem_service` | `deepset/gbert-base` | 110.0M | 1114.9 | 205.9 | 2.52 | 282 W | 0.0873 | 33.2 | 0.185/0.000 | n/a |
| `c1_biodiversity_level_scibert_grobid_qf_5ep` | `biodiversity_level` | `allenai/scibert_scivocab_uncased` | 109.9M | 875.8 | 168.0 | 2.67 | 279 W | 0.0679 | 25.8 | 0.468 | 0.528 |
| `c1_habitat_gottbert_base_firstpages_qf_5ep` | `habitat` | `uklfr/gottbert-base` | 126.0M | 721.4 | 132.6 | 2.24 | 281 W | 0.0564 | 21.4 | 0.766 | 0.681 |
| `c1_biodiversity_variable_scibert_grobid_qf_5ep` | `biodiversity_variable` | `allenai/scibert_scivocab_uncased` | 109.9M | 880.8 | 167.3 | 2.52 | 277 W | 0.0678 | 25.8 | 0.372 (exact) | C2b BERTScore |
| `c1_ecosystem_type_gottbert_base_grobid_qf_5ep` | `ecosystem_type` | `uklfr/gottbert-base` | 126.0M | 1078.4 | 228.0 | 2.65 | 281 W | 0.0841 | 32.0 | 0.655/0.452 | 0.563/0.325 |
| `c1_biodiversity_level_gbert_base_grobid_qf_5ep` | `biodiversity_level` | `deepset/gbert-base` | 109.9M | 1135.0 | 215.7 | 2.51 | 285 W | 0.0899 | 34.2 | 0.422 | 0.446 |
| `c1_species_group_gottbert_base_grobid_qf_5ep` | `species_group` | `uklfr/gottbert-base` | 126.0M | 1088.7 | 227.2 | 2.55 | 287 W | 0.0868 | 33.0 | 0.472 | 0.427 |
| `c1_ecosystem_type_gbert_base_grobid_qf_5ep` | `ecosystem_type` | `deepset/gbert-base` | 109.9M | 1143.6 | 215.3 | 2.52 | 286 W | 0.0908 | 34.5 | 0.678/0.494 | 0.636/0.387 |
| `c1_biodiversity_level_gottbert_base_grobid_qf_5ep` | `biodiversity_level` | `uklfr/gottbert-base` | 126.0M | 1117.3 | 210.7 | 2.59 | 282 W | 0.0874 | 33.2 | 0.425 | 0.437 |
| `c1_habitat_gbert_base_grobid24k_qf_5ep` | `habitat` | `deepset/gbert-base` | 109.9M | 1108.6 | 207.6 | 3.36 | 279 W | 0.0860 | 32.7 | 0.770 | 0.746 |
| `c1_habitat_scibert_grobid24k_qf_5ep` | `habitat` | `allenai/scibert_scivocab_uncased` | 109.9M | 1149.8 | 230.4 | 3.35 | 278 W | 0.0888 | 33.7 | 0.765 | 0.713 |
| `c1_species_group_gbert_base_grobid24k_qf_5ep` | `species_group` | `deepset/gbert-base` | 109.9M | 1134.1 | 209.1 | 3.61 | 274 W | 0.0862 | 32.8 | 0.539 | 0.486 |
| `c1_species_group_scibert_grobid24k_qf_5ep` | `species_group` | `allenai/scibert_scivocab_uncased` | 109.9M | 1151.8 | 211.3 | 3.61 | 273 W | 0.0875 | 33.2 | 0.556 | 0.505 |
| `c1_ecosystem_type_gbert_base_grobid24k_qf_5ep` | `ecosystem_type` | `deepset/gbert-base` | 109.9M | 1089.8 | 207.1 | 3.17 | 276 W | 0.0835 | 31.7 | 0.684/0.514 | 0.590/0.329 |
| `c1_ecosystem_type_scibert_grobid24k_qf_5ep` | `ecosystem_type` | `allenai/scibert_scivocab_uncased` | 109.9M | 1168.0 | 236.0 | 3.56 | 274 W | 0.0890 | 33.8 | 0.701/0.545 | 0.576/0.316 |

---

## 3. Distilled 908-Train Suite (`v2_distilled908_encoders`, 16 Models, 2026-12-17)

Same 16-model layout as the 673-label distilled suite (`4 backbones x 4 C1 fields`, `48k HMT + TOC`, 5 epochs), but the teachers cover all **908/908** Train papers (673 HU-Qwen-27B silver + 235 SAIA `deepseek-v4.1-flash-1017` silver, 0 dev overlap; union file `data/gold/train_908_silver_union_full.jsonl`). Trained in parallel on `gruenau9` (3x A100 80GB, tmux lanes `d908_gpu0/1/2`, 6+5+5 models).

| Cost Category | Total Time | GPU Energy (kWh) | Est. CO2eq (DE, 380 g/kWh) | Avg / Peak Power |
|---|---:|---:|---:|---:|
| **One-Time Training (16 models)** | 5.62 h (20,231 s) | **1.4602 kWh** | **554.9 g CO2eq** | 260.2 W / 354.3 W |
| Ongoing Inference (16 models on Dev-100) | ~50-60 s (0.5-0.6 s/paper) | ~0.004 kWh | ~1.5 g CO2eq | 0 API calls |

Raw log: `outputs/v2_distilled908_encoders/compute_carbon_log.jsonl` (also uploaded as `v2_new/compute_carbon_log_d908.jsonl` on the TU Cloud share).

Ensemble result (official builder `scripts/build_distilled_local_ensemble.py`, genus mapper on, 0 API calls):

| Encoder suite | `v2_new` C1 | `v1_old` C1 | hab | lvl | eco cat/term | spg |
|---|---:|---:|---:|---:|---:|---:|
| d1 (673, `v2_distilled_encoders`) | 0.6283 | 0.5124 | .764 | .557 | .755/.473 | .592 |
| **d908 (908, `v2_distilled908_encoders`)** | **0.6473** | 0.5036 | .787 | .590 | .756/.514 | .590 |

Delta: **+0.0190** on `v2_new` (goal 0.65+ nearly reached), **-0.0088** on `v1_old` (eco term and spg regress there). The d908 `eco_cat` encoders do **not** improve the 0.7503 flagship: replacing its eco category costs -0.026 to -0.041 C1, an additive union costs -0.0019 -> flagship unchanged.


---

## `d908` 5th Backbone Extension: `intfloat/multilingual-e5-large` (560M, 2026-12-25)

Trained 4× `intfloat/multilingual-e5-large` (`559.9M` params, `48k HMT + TOC`, 5-fold CV + final model, `gruenau9` 2× A100 80GB in parallel) on `train_908_silver_union_full.jsonl` (0 Dev overlap), lifting the 100%-Local ensemble from `0.6473 -> 0.6501` C1 (`v2_new`) and `0.5036 -> 0.5372` (`v1_old`, **+3.36 PP**).

| Model ID | Field | Runtime (CV+Final) | Final-Only | Dev-100 Inf | Avg Power | Energy (kWh) | CO2eq (380 g/kWh) |
|---|---|---:|---:|---:|---:|---:|---:|
| `d908_habitat_e5_large_48k_hmt_5ep` | `habitat` | 7,810.2 s | 1,512.9 s | 13.90 s | 296.8 W | 0.6438 | 244.7 g |
| `d908_species_group_e5_large_48k_hmt_5ep` | `species_group` | 7,734.2 s | 1,541.4 s | 14.02 s | 297.7 W | 0.6395 | 243.0 g |
| `d908_ecosystem_type_e5_large_48k_hmt_5ep` | `ecosystem_type` | 7,235.3 s | 1,087.4 s | 11.47 s | 295.3 W | 0.5934 | 225.5 g |
| `d908_biodiversity_level_e5_large_48k_hmt_5ep` | `biodiversity_level` | 5,949.7 s | 714.6 s | 8.27 s | 290.5 W | 0.4802 | 182.5 g |
| **Total (`4× e5-large`)** | **All 4 C1** | **7.98 h** | **1.35 h** | **47.66 s** | **295.1 W** | **2.3569 kWh** | **895.6 g** |

- **Combined 20-Model `d908` 5-Backbone Suite (`16× base` + `4× e5-large`):** `13.60 h` CV+Final (`3.82 kWh`, `1,450.5 g CO2eq` total; production-only final training ~`250 g CO2eq`; Dev-100 inference **~`1.5 g CO2eq`** at **0 API calls**).

---

## Phase 3 C2b Local Encoder Extensions (`gottbert-base` + `e5-large`, `48k HMT + TOC`, 2026-12-26)

Trained 4 new C2b encoders on `gruenau9` GPU 2 (`A100 80GB`, `train.jsonl`, 0 Dev overlap, 5-fold CV + final model) to expand `biodiversity_variable` (3 → 5 backbones) and `ecosystem_service` (1 → 3 backbones):

| Model ID | Field | Runtime (CV+Final) | Final-Only | Dev-100 Inf | Avg Power | Energy (kWh) | CO2eq (380 g/kWh) |
|---|---|---:|---:|---:|---:|---:|---:|
| `c2b_biodiversity_variable_gottbert_48k_hmt_5ep` | `biodiversity_variable` | 1,196.0 s | 222.0 s | 4.73 s | 260.5 W | 0.08655 | 32.89 g |
| `c2b_biodiversity_variable_e5_large_48k_hmt_5ep` | `biodiversity_variable` | 3,647.4 s | 711.9 s | 8.23 s | 280.8 W | 0.28447 | 108.10 g |
| `c2b_ecosystem_service_gottbert_48k_hmt_5ep` | `ecosystem_service` | 1,165.6 s | 221.2 s | 4.66 s | 265.9 W | 0.08611 | 32.72 g |
| `c2b_ecosystem_service_e5_large_48k_hmt_5ep` | `ecosystem_service` | 5,127.9 s | 1,050.5 s | 11.21 s | 283.1 W | 0.40328 | 153.25 g |
| **Total (4× C2b models)** | **`bio_var` + `eco_svc`** | **3.09 h** | **0.61 h** | **28.83 s** | **272.6 W** | **0.86041 kWh** | **326.96 g** |

---

## Phase 4: `d908v2` 3-Family Consensus Teacher Suite (20 Models, 5 Backbones, 2026-12-28)

Trained 20× distilled encoders (`gbert-base`, `gottbert-base`, `scibert`, `e5-base`, `e5-large` × 4 C1 fields, `48k HMT + TOC`, 5-fold CV + final model) on `train_908_3fam_consensus_v2.jsonl` (`human_gold ∪ (≥ 2/3 across Qwen/DS, Gemma-4-31B, Mistral-Large-4)`, 0% Dev overlap) in parallel across `gruenau9` GPU 1 + GPU 2 (`2× NVIDIA A100 80GB`).

| Suite | Models | Runtime (CV+Final) | Final-Only | Dev-100 Inf | Energy (kWh) | CO2eq (380 g/kWh) |
|---|---:|---:|---:|---:|---:|---:|
| **`d908v2` (3-Fam 2/3 Teacher)** | **20** | **11.99 h** | **2.33 h** | **126.0 s** | **3.3178 kWh** | **1,260.8 g** |


