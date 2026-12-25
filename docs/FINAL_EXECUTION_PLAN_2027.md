# Final Execution Plan — BiodiversityExtraction2026-2027 (Target: Jan 26, 2027)

**Date:** 2026-12-25  
**Branch:** `lennard_testing`  
**Active Worker Host:** `lenserver-hp` (`100.69.68.23`, `~/Code/BiodiversityExtraction2026-2027`, HU-VPN split-tunnel active)  
**GPU Host:** `gruenau9` (`ssh gruenau9` via `ProxyJump lenserver-hp`, 3× A100 80GB, `~/sft`)

---

## Current Verified Baselines (Dual-Regime Discipline)

Every major pipeline must maintain an optimal, non-overfitted configuration for **BOTH** possible Test-500 annotation regimes (`dense` = `dev_new.jsonl`, `sparse` = `dev.jsonl`):

| Track | `v2_new` (Dense / CodaBench) | `v1_old` (Sparse) | Status / Artifact |
|---|---:|---:|---|
| **Flagship Dense** (2-Prov + Arch1 `lvl` 2/3 + Hier `eco` + `spg` 2/4) | **`0.7560` C1** | `0.5282` C1 | `g10_v2new_flagship_07560.zip` (Mac & TU Cloud) |
| **Flagship Sparse** (`g10_9` / precision-filtered intersection preset) | `0.5767` C1 | **`0.7090` C1** | Existing sparse preset + new `Inter(DS41, Qwen27B)` precision filters |
| **100% Local Dense** (`d908` 5-BB + GLiNER + Genus, 0 API) | **`0.6501` C1** | `0.5372` C1 | `g10_v2new_local_20distill908_5bb_06501.zip` (Mac & TU Cloud) |
| **100% Local Robust (OOF Soft-Mean)** (0% Dev tuning, 0 API) | `0.6370` C1 | **`0.5801` C1** | Best dual-regime average (`0.6086`) at 0 API calls |

---

## Locked Execution Roadmap (In Exact Priority Order)

### Phase 1 — Documentation & Baseline Freeze ✅ (Done 2026-12-25)
- Updated `docs/experiment_log.md` and `docs/compute_and_carbon_log.md` through `0.7560` Flagship & `0.6501` 100% Local (including 4× `e5-large` carbon log).
- Verified live SAIA model catalog (`SAIA_API_KEY`, €0 extra cost) — **top 3rd independent LLM families available right now:**
  1. **`mistral-large-4-1t-a52b`** (Mistral Large 4, 1T/52B MoE — European frontier model, independent family from DeepSeek & Qwen, strong German ecological terminology)
  2. **`glm-5.3`** (Zhipu GLM-5.3 frontier model — independent family)
  3. **`qwen3.5-397b-a17b`** (397B MoE upgrade over Qwen-27B) & **`gemma-4-31b-it`** (Google family)

### Phase 2 — Flagship Perfection (3rd Independent LLM Family, BOTH Dense & Sparse)
- **Goal:** Push Flagship Dense **`0.7560 → 0.765+`** AND strengthen Flagship Sparse (`v1_old`) via true **3-family consensus (`DeepSeek-4.1` + `Qwen` + `Mistral Large 4`)** without any Dev-specific rules.
- **Concrete Runs on `lenserver-hp` (SAIA):**
  1. Run **`llm_zeroshot_guidelines`** (full PDF text + official guidelines) with **`mistral-large-4-1t-a52b`** (100 calls) -> clean 3-family vote (`DeepSeek`, `Qwen`, `Mistral Large 4`) on `biodiversity_level`, `habitat`, `ecosystem_type`, `species_group`!
  2. Run **`hierarchical_ecoterm_and_level_refiner.py`** with **`mistral-large-4-1t-a52b`** (100 calls) -> true **3-family `2/3` consensus** on `ecosystem_type.term` (`DeepSeek-4.1`, `Qwen3.8-27B`, `Mistral Large 4`), targeting `eco_term: 0.667 -> 0.70+` AND `v1_old` precision!
  3. Optional: Run **`species_group_taxonomy_refiner.py`** with **`mistral-large-4-1t-a52b`** (100 calls) -> 3-family consensus on `taxa.species_group`.
  4. Produce **two frozen Flagship presets**:
     - `flagship_dense`: optimized for `v2_new` (`>= 0.76+`, regime-safe)
     - `flagship_sparse`: strict `3/3` / `2/3` high-precision consensus optimized for `v1_old` (`>= 0.71+`).

### Phase 3 — C2b (`biodiversity_variable`, `taxa.scientific_name`, `ecosystem_service`) + C2a / C2c Check
- **Goal:** Lift `C1+C2b` (`0.6195` on `v2_merged`) and verify whether Phase 2 / Test-500 scores C2a (Environment), C2b Free-Text (BERTScore), or C2c (Drivers).
- **Concrete Steps:**
  1. Train `gottbert-base` + `e5-large` on `biodiversity_variable` on `gruenau9` (expanding from 2 → 4 local encoders).
  2. Evaluate `name_normalizer_e5` + 3-family consensus on `taxa.scientific_name` / `german_name` and `ecosystem_service`.
  3. If C2a/C2c become scored on CodaBench, wire a clean guideline-anchored extraction pass on top of the same `GROBID -> Marker + 48k HMT + TOC` text loader.

### Phase 4 — Flagship-Teacher Distillation on `Train-908` (`100% Local 0.6501 → 0.68+`)
- **Goal:** Replace the noisy Single-Run (`~0.67`) `Train-908` silver labels with our perfected **Phase-2 Multi-Family Consensus Teacher (`~0.76+` quality)** strictly on `Train-908` (hard-assert `train_ids ∩ dev_ids == ∅`).
- **Concrete Steps:**
  1. Run `mistral-large-4-1t-a52b` + `deepseek-v4.1-flash-1017` consensus teacher on `Train-908` on `lenserver-hp` (checkpointed).
  2. Build `data/gold/train_908_flagship_teacher_v2.jsonl` (both **dense union** and **consensus-filtered** versions!).
  3. Retrain our 5-backbone local suite (`gbert`, `gottbert`, `scibert`, `e5-base`, `e5-large`) on `gruenau9` 3× A100 -> evaluate BOTH:
     - `local_dense` (5-BB Hard-Vote, target **`0.67–0.69+` C1**, 0 API calls)
     - `local_oof_robust` (5-BB 100% OOF Soft-Mean, target **`>= 0.65` dense & `>= 0.60` sparse**).

### Phase 5 — One-Command `Test-500` Production Pipeline (Before Jan 20, 2027)
- **Goal:** Zero-stress, reproducible single-command execution when Test-500 PDFs drop.
- Build & dry-run `scripts/run_final_test_pipeline.py --split test --preset {flagship_dense,flagship_sparse,local_dense,local_oof_robust}`:
  - Automatic `GROBID -> Marker` OCR quality-fallback + TOC extraction
  - Checkpointed API & local inference with automatic JSONL schema validation + CodaBench ZIP packaging + CO2 logging.
  - Empty TU Cloud Trashbin and archive final deduplicated weights (`full_model_state.pt` only).
