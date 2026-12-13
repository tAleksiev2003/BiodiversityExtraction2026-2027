# Benchmark on Re-Annotated Denser Dev Set (`dev_new.jsonl` & `dev_merged.jsonl`)

> **Important Context:** All models below were trained/prompted strictly on the **OLD** `Train-908` (sparse labels) and evaluated **zero-shot (0 API calls, 0 retraining)** against the new re-annotated `data/gold/dev_new.jsonl` (`C1` re-annotated) and `data/gold/dev_merged.jsonl` (`C1` new + `C2b` preserved), `N = 100` papers.

---

## 1. Label Density Shift: Old Dev-100 vs. New `dev_new.jsonl`

| Field | Old Dev-100 (avg/paper) | New `dev_new` (avg/paper) | Multiplier |
|---|---:|---:|---:|
| `habitat` | 1.38 | **1.89** | **1.4×** |
| `biodiversity_level` | 0.67 | **1.32** | **2.0×** |
| `ecosystem_type.category` | 0.46 | **1.40** | **3.0×** |
| `ecosystem_type.term` | 0.53 | **2.40** | **4.5×** |
| `taxa.species_group` | 1.06 | **2.13** | **2.0×** |
| `Äcker und Ackerbrachen` count | 2 papers | **35 papers** | **17.5×** |

---

## 2. Zero-Shot Performance on `dev_new.jsonl` & `dev_merged.jsonl` (No Retraining Yet!)

| Pipeline / Approach | `dev_new` C1 | `dev_merged` C1+C2b | `hab` | `lvl` | `eco` (Cat/Term) | `spg` | Key Takeaway on New Labels |
|---|---:|---:|---:|---:|---:|---:|---|
| **New: DS-4.1 + `lvlsys2` (1 call, NO `ectl`)** | **0.5841** | 0.4649 | 0.709 | 0.536 | **0.641 / 0.441** | 0.594 | **#1 C1 on `dev_new` (+2.38 over Minh F!)** — `lvlsys2` generalizes cleanly (`+8.5` pts `lvl`). |
| **Milestone P2: Lennard Base (1 call, NO `ectl`)** | **0.5712** | 0.4498 | 0.713 | 0.451 | **0.641 / 0.446** | 0.605 | **Beats Minh F (`0.5603`) by `+1.09` C1** because it has no `ectl` land-only rule! |
| **New: Phase-9 DS + Qwen Svc (2-Provider)** | 0.5604 | **0.5144** | 0.716 | **0.592** | 0.520 / 0.378 | 0.596 | **#1 C1+C2b (`+2.58` over Minh F!)**; `Megabook-90k` lifts `lvl` to `0.592` (`+14.1` over P2!). |
| New: Phase-9 DS-4.1 Flagship | 0.5604 | 0.4735 | 0.716 | **0.592** | 0.520 / 0.378 | 0.596 | Held back ONLY by old-train `eco` encoders (`0.520/0.378` vs. LLM `0.641/0.441`). |
| Milestone P1: Minh F (DS-4.1 + `ectl`) | 0.5603 | 0.4886 | 0.702 | **0.662** | 0.470 / 0.307 | **0.661** | Hurt severely on `eco` (`0.470/0.307`) by `ectl`; strong on `lvl` (`0.662`) & `spg` (`0.661`) due to full-doc recall. |
| New: DS-4.1 + `ectl` + `lvlsys2` (1 call) | 0.5440 | 0.4426 | **0.750** | 0.515 | 0.526 / 0.364 | 0.565 | **Direct proof `ectl` is dead:** adding `ectl` drops `0.5841 -> 0.5440` (`-4.01` C1!). |
| New: Phase-8 DS-4.1 Flagship | 0.5357 | 0.4386 | 0.711 | 0.536 | 0.505 / 0.361 | 0.565 | Old-train encoder thresholds too conservative for 3×–4.5× denser `eco` labels. |
| New: Phase-8 Qwen-27B Hybrid | 0.5200 | 0.4757 | 0.711 | 0.520 | 0.505 / 0.330 | 0.534 | Strong C2b services, but old-train `eco` encoders drag C1 down. |
| New: 0-LLM 16-Enc `qfallback` (old train) | 0.4568 | 0.2538 | 0.716 | 0.398 | 0.467 / 0.270 | 0.433 | Pure prior-shift: trained on sparse old Train-908 (`term = 0.53` vs. `2.40/paper`). |

---

## 3. Four Immediate Engineering Takeaways for the New Test-500 Regime

1. **DELETE `ectl` (Land-Only Rule) immediately:** `Äcker und Ackerbrachen` jumped `2 → 35` papers (`17.5×`). Keeping `ectl` costs **`-4.01` C1 points** (`-11.5` on `eco_cat`, `-7.7` on `eco_term`).
2. **KEEP `lvlsys2` + `Megabook-90k HMT` + `hab_v3d` Union:**
   - `lvlsys2` lifts `biodiversity_level` `+8.5` pts on `dev_new` (`0.451 → 0.536`) with 0 retraining.
   - `Megabook-90k HMT` lifts `biodiversity_level` another `+5.6` pts (`0.536 → 0.592`, **`+14.1` pts over Milestone P2!**).
   - `DS-4.1 ∪ hab_v3d` hits **`habitat = 0.750`** (highest of all systems on `dev_new`!).
3. **Why Old Encoders Lagged on `eco_type` (and How to Fix):** Our 16 encoders were calibrated on the *old* sparse Train-908 (`50%` empty `eco`, `0.53` terms/paper). On `dev_new` (`2.40` terms/paper), they under-fire. Either retrain/re-threshold them on the new denser Train set OR keep the LLM (`0.641/0.441`) for `eco_type` until new Train labels arrive!
4. **Already Beating Minh F on BOTH Metrics on `dev_merged`:** Without a single new API call, `DS-4.1 + lvlsys2 (NO ectl)` leads C1 (`0.5841` vs `0.5603`, **`+2.38`**) and `Phase-9 DS + Qwen Svc` leads C1+C2b (`0.5144` vs `0.4886`, **`+2.58`**)!

---

## 4. Wave 1A & 1B: 160-Run Re-Scoring Bombshell & Zero-Call `v2_new` Assembly

Re-scoring all 160 historical runs on `dev_new.jsonl` uncovered a massive paradigm shift: **recall-oriented runs that had previously been rejected on old sparse Dev-100 jumped to `+11` to `+12` C1 points above Minh F (`0.5603`)!** Why? The `v4` prompt's `R4` anchors (`usually 1 habitat`, `ecosystem_type ~50%, usually <=1 pair`) were tuned for old sparse DB conventions, whereas `--full-text --focus-prompt --evidence-gates --clean-taxa` and `--habitat-appendix` have no artificial sparsity cap.

| Run / Wave 1 Assembly (`outputs/v2_new/`) | `dev_new` C1 | `dev_merged` C1+C2b | `hab` | `lvl` | `eco` (Cat/Term) | `spg` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Wave 1B (2-Provider): `DS full_focus ∪ habapp` + Qwen Svc** | **0.6791** | **0.5451** | **0.865** | 0.614 | **0.753 / 0.583** | 0.581 | **+11.88 C1 / +5.65 C1+C2b over Minh F (`0.5603 / 0.4886`)!** (0 new calls) |
| **Wave 1B (Single-Prov DS): `DS full_focus ∪ habapp` + OOF Svc Gate** | **0.6763** | 0.5027 | 0.851 | 0.614 | **0.753 / 0.583** | 0.581 | **+11.60 C1 over Minh F** — pure DeepSeek-4.1 + 0-call OOF service gate. |
| **Single Run: `DS full_focus_ev_ctaxa`** (previously rejected!) | **0.6704** | 0.4793 | 0.822 | 0.614 | **0.753 / 0.583** | 0.581 | Single 1-call DeepSeek-4.1 run (`--full-text --focus-prompt --evidence-gates --clean-taxa`)! |
| **Single Run: `Qwen-27B autoparser_full_focus`** (Open-Weights!) | **0.6473** | — | 0.808 | 0.586 | 0.728 / 0.549 | 0.565 | Open-weights `Qwen-27B` beats Minh F (`0.5603`) by **`+8.70` C1**! |
| Wave 1A (2-Provider): `DS lvlsys2` + `hab_v3d` + `lvl_union` + Qwen Svc | 0.6144 | 0.5438 | 0.752 | 0.625 | 0.641 / 0.441 | 0.613 | First zero-call `v2_new` assembly (prior to 160-run re-score). |
| Milestone P1: Minh F (DS-4.1 + `ectl`) | 0.5603 | 0.4886 | 0.702 | 0.662 | 0.470 / 0.307 | 0.661 | Reference baseline on `dev_new` / `dev_merged`. |

### Best Single Existing Run per Field on `dev_new.jsonl`
- `habitat`: **`0.8508`** (`habapp` single run; **`0.865`** with `full_focus ∪ habapp`!)
- `biodiversity_level`: **`0.6667`** (`llm_parallel_chunks`)
- `ecosystem_type.category`: **`0.7973`** (`llm_parallel_chunks`)
- `ecosystem_type.term`: **`0.5829`** (`full_focus_ev_ctaxa`)
- `taxa.species_group`: **`0.6859`** (`hu-reasoning_docling_full_ctaxa_v4`)

---

## 5. Wave 3A: 100% Local Small-Model Taxa Discovery (`GLiNER-small`, 166M)

- **Script:** `scripts/local_gliner_taxa_scanner.py` (`urchade/gliner_small-v2.1`, 166M, Mac MPS, **67.9 s total for 100 papers**, 0 cloud API calls, 0 fine-tuning).
- **Results on Dev-100:**
  - `taxa.scientific_name` F1 = **`0.2305`** (`37` TP) — **beats our 8B Llama Taxa Specialist (`0.205`)** with zero LLM calls!
  - `taxa.species_group` Precision = **`0.893`** (`25` TP, only `3` FP) — high-precision local union signal.
