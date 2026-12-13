# Compute & Carbon Log — Small Transformer Encoder Suite (`v2_new_encoders`)

> **Measurement Methodology:** Every training run sampled live GPU power draw via `nvidia-smi --query-gpu=power.draw` every 5 seconds on `gruenau9` (`NVIDIA A100 80GB PCIe`).
> Energy is computed as `kWh = (avg_power_watts * runtime_seconds) / 3,600,000`, and German electricity grid intensity uses **380 g CO₂eq/kWh** (UBA 2024).
> Training costs are reported **separately** from per-paper inference costs following Green AI / CodeCarbon standards: `E_total(N) = E_train + N * e_inf`.

---

## 1. Executive Totals (All 14 New Small Models, `--quality-fallback`, 5 Epochs)

| Cost Category | Total Time | GPU Energy (kWh) | Est. CO₂eq (DE, 380 g/kWh) | Amortizes? |
|---|---:|---:|---:|---|
| **One-Time Development (5-Fold CV + Final = 84 models)** | 3.85 h (13848 s) | **1.0746 kWh** | **408.3 g CO₂eq** | One-time R&D cost (~2.4 km driving) |
| **One-Time Production Re-Training (1× Final = 14 models)** | 43.7 min (2624 s) | **0.2037 kWh** | **77.4 g CO₂eq** | One-time deployment cost (~0.4 km driving) |
| **Ongoing Inference (All 14 Models on Dev-100)** | **35.6 s** (0.36 s/paper) | **0.00276 kWh** | **1.05 g CO₂eq** | Scales linearly (`~0.0105 g / paper`, €0 API) |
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
