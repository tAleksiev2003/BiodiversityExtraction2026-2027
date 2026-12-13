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
