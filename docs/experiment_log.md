# Experiment Log — Architecture Axis & Prompt Optimization

Lab notebook with grouped experiment tables (variant × delta vs. baseline). Story: `README.md`.
Single-run numbers: `docs/experiment_matrix.md`.

Central, committed record of every model/prompt change and its measured result
(course requirement: document how predictions perform). Companion artifacts:
`outputs/<category>/<model_id>/` per run (run_info.json logs the full config incl.
all experiment flags; metrics.json the scores; predictions.jsonl the raw output)
and `outputs/all_models_comparison.md` (auto-updated leaderboard).

## Context

- Task: Shared Task C1 (5 core fields) + C2b (Biodiversity), 100-paper Dev benchmark.
- Providers: `hu-reasoning` (Qwen3.6-27B, HU bridge) — fast comparison base;
  `mistral-large-4-1t-a52b` (SAIA) — second provider.
- Compute: all benchmark runs on the `lenlenovo` home server since 2026-11-12.

## Architecture Axis (monolithic vs. chunking)

| Run | Model | C1 Macro-F1 | C1+C2b | Micro | Note |
|---|---|---|---|---|---|
| Architecture 1 (monolithic full-text prompt) | hu-reasoning | **0.5754** | 0.4149 | 0.4515 | current best overall |
| Architecture 1 (monolithic full-text prompt) | mistral-large (SAIA) | 0.5143 | 0.3751 | 0.3834 | — |
| Architecture 2 / Pipeline B v1 (4 chunks, quote gate, vote merge) | hu-reasoning | 0.4318 | 0.2885 | 0.3152 | term F1 = 0.000 (see E1) |
| Pipeline B v1 | mistral-large (SAIA) | pending | — | — | stuck at 45/100 on GWDG 504 outage |

Finding: chunking trades recall for the quote gate. `ecosystem_type.term` collapses
to 0.000 in B (free-text term quotes die in strict enum normalization) while A1
reaches 0.49 there — that single field explains most of B's gap to A1.

## Prompt-Optimization Experiments (Pipeline B on hu-reasoning)

| Variant | Change vs. v1 | C1 Macro-F1 | C1+C2b | Micro | Status |
|---|---|---|---|---|---|
| v1 | baseline | 0.4318 | 0.2885 | 0.3152 | done |
| v2 `--field-guidelines` | thorough per-field requirement descriptions (guideline-paper insight) | **0.4565** | **0.3339** | **0.3566** | done — FPs halved: taxa.species_group 144→76, biodiversity_level 49→23, habitat 43→23 |
| E1 `--term-enum` | full 46+67 term enums in prompt + relaxed term matching (substring/fuzzy 0.60) | **0.5593** | **0.4144** | **0.3923** | done — term F1 0.000→0.46 (24 FP), species_group 0.598; B ≈ A1 (0.5754) |
| E2 `--clean-text` | strip URLs/DOIs/emails + truncate at references heading | 0.4463 | 0.3321 | 0.3633 | done — neutral/slightly negative vs v2; noise reduction alone doesn't help |
| E3 `--translate-hint` | English-internal reasoning, German quotes/labels | pending | — | — | running (34/100 at 2026-11-14 00:00 CET) |
| SAIA Mistral v1 | baseline on mistral-large-4-1t-a52b | 0.4056 | 0.2740 | 0.3112 | done — B also below A1-SAIA (0.5143); term 0.06 |
| SAIA v2 `--field-guidelines` | on mistral-large | pending | — | — | launched 2026-11-14 00:50 CET after watchdog fix (stale tmux client masked the dead process — patterns now anchored to real python cmdlines) |

**Conclusion so far:** E1 (term enums + relaxed matching) is the single biggest lever
(+12.8 C1 points over v2, +2.5 over A1-HU would follow if combined — pending E3 and
combo runs). E2 (text cleaning) alone is not a win.

## New-Architecture runs: English-first Sections Pipeline (`llm_sections_pipeline.py`, other session `a0da88e`)

English-first extraction + quote gate + deterministic EN→DE mapping; both architectures
(`--architecture parallel|sequential`), `--language en|de`, robust retry client.
Runs on lenlenovo (GROBID Docker `grobid/grobid:0.9.1-crf` on 127.0.0.1:8070):

| Run | Model | Status |
|---|---|---|
| sections parallel/en | hu-reasoning | done (other session, metrics in its artifacts) |
| sections parallel/de | hu-reasoning | running (62/100 at 00:00 CET) |
| sections parallel/en | glm-5.3 (SAIA, full model — user chose NOT flash) | running (8/100), self-healing tmux `bio_glm`, GROBID sections |
| DeepSeek DS1: parallel chunking E1-config (`--field-guidelines --term-enum`) | deepseek-v4.1-flash-1017 via SAIA | **running since 2026-11-14 00:56 CET** (tmux `bio_ds`, self-healing; no extra key — SAIA covers it) |
| DeepSeek DS2: sections parallel/en | deepseek-v4.1-flash-1017 via SAIA | queued after DS1, same chain |

Runner: `scripts/run_hu_experiments.sh` (sequential, checkpoint-resumable).
Each variant gets its own model_id suffix (e.g. `..._fg_term`) → separate
checkpoint, artifacts, and leaderboard row.

## Gold-Label Audit (2026-11-12, 50 Dev papers manually reviewed)

76% clean / 24% questionable. Key patterns → optimization backlog:
1. ~10-15% "breadth documents" (strategies, lists, books) carry all-habitat/all-level
   labels — effectively unwinnable; natural score ceiling, not a model error.
2. Systematic annotator convention: floodplain (Aue) studies → ecosystem_type
   II/"Fließende Gewässer" even for forest biota (v3 guideline candidate).
3. Gold format noise under exact string matching: author epithets
   ("Adonis aestivalis L."), "Fucus spp" w/o period, combined German names —
   prediction-side micro-normalization is a cheap lever.
Full report: `outputs/error_analysis/gold_audit_report.md` (+ per-batch files).

## Full-Corpus Base-Model Comparison (2026-11-12)

All 9 base models on Dev-100 AND Train-908 (in-sample caveat documented).
Dev columns reproduce the official leaderboard (sanity check passed).
kNN shows the largest overfitting gap (0.479 dev vs 0.759 train); ensemble stays
Dev-best (0.526). Full table: `src/models/base_models/full_corpus_comparison.py`
(EXECUTIVE SUMMARY) and `outputs/base_models/full_corpus_comparison/`.

## Operational Notes

- SAIA outage since 2026-11-12 ~20:00 UTC: 504 "Inference registry error";
  watchdog auto-retries every 10 min, then chains SAIA v1 → v2 automatically.
- All server runs: tmux (`bio_saia`, `bio_hu`, `bio_exp`) + cron watchdogs;
  VPN model-only routing; results artifacts under `outputs/architectures/`.

---

## Architecture 3: RAG-Anchored Sections & Parser Axis (2026-11-18 – 2026-11-21)

**Experiment Protocol (Strict OFAT — One Factor at a Time):**
Every optimization (parser, routing, chunking/summarization, prompt edit, post-processing) is tested **one change at a time** on the fixed 100-paper Dev split (`data/gold/dev_100_ids.txt`), compared directly against its immediate baseline, and logged here immediately for the final course report. No Dev-ID-specific heuristics or Dev-calibrated thresholds.

### 1. Parser Axis on Architecture 3 (`llm_rag_sections.py`)

| Variant (Parser) | Provider / Model | C1 Macro-F1 | C1+C2b Macro-F1 | Micro-F1 | Status / Delta vs. PyMuPDF |
|---|---|---|---|---|---|
| PyMuPDF (baseline) | `saia` / `deepseek-v4.1-flash-1017` | 0.5798 | 0.4273 | 0.4286 | done |
| GROBID (`--grobid-url`) | `saia` / `deepseek-v4.1-flash-1017` | 0.5957 | **0.4544** | **0.4390** | done (`+0.0159` C1, `+0.0271` C1+C2b) |
| Marker (`--marker`) | `saia` / `deepseek-v4.1-flash-1017` | **0.5985** | 0.4362 | 0.3784 | done (`+0.0187` C1, `-0.0502` Micro) |
| Docling (`--docling`) | `saia` / `deepseek-v4.1-flash-1017` | 0.5634 | 0.4221 | 0.4131 | done (`-0.0164` C1 vs. PyMuPDF; per-paper routing candidate) |
| PyMuPDF (baseline) | `hu` / `hu-reasoning` | 0.5539 | 0.4073 | 0.4126 | done |
| GROBID (`--grobid-url`) | `hu` / `hu-reasoning` | 0.5706 | 0.4353 | 0.4293 | done (`+0.0167` C1, `+0.0280` C1+C2b) |
| Marker (`--marker`) | `hu` / `hu-reasoning` | 0.5837 | 0.4197 | 0.4015 | done (`+0.0298` C1, `-0.0111` Micro) |
| Docling (`--docling`) | `hu` / `hu-reasoning` | 0.5613 | 0.4018 | 0.3748 | done (`+0.0074` C1 vs. PyMuPDF, below GROBID/Marker) |

### 2. Offline Consensus Replay (0 API Calls, 2026-11-21)

Fixed-vote consensus across the 4 completed GROBID + Marker runs (`saia_grobid`, `saia_marker`, `hu_grobid`, `hu_marker`) with `micronormalize_taxon_name`:
- **2-of-4 Consensus:** `C1 = 0.5902 | C1+C2b = 0.4382 | Micro = 0.4238`
- **3-of-4 Consensus:** `C1 = 0.5932 | C1+C2b = 0.4687 | Micro = 0.4496` (**+0.0143 C1+C2b / +0.0106 Micro** over best single model)

### 3. Queued OFAT Ablations (`bio_opt_saia` & `bio_opt_hu`, started 2026-11-21)

1. `SAIA GROBID + --detox-rag` (bilingual `char_wb` TF-IDF + species-stripped kNN anchors) — **done:** `C1 = 0.5399 | C1+C2b = 0.4153 | Micro = 0.4260` (**-0.0558 C1** vs. GROBID baseline `0.5957` — negative result: masking taxa in kNN anchors hurts domain/format grounding)
2. `SAIA GROBID + --detox-rag --role-budget` (28k section budget weighted 35%/35% Methods/Results) — **done:** `C1 = 0.5446 | C1+C2b = 0.4118 | Micro = 0.4279` (`+0.0047` C1 / `+0.0019` Micro vs. `--detox-rag` alone, still hurt by `--detox-rag`)
3. `SAIA GROBID + --detox-rag --role-budget --evidence-gates --clean-taxa` — **done:** `C1 = 0.5588 | C1+C2b = 0.4149 | Micro = 0.4282` (`+0.0142` C1 / `+0.0031` C1+C2b vs. step 2)
4. `SAIA Marker + --detox-rag --role-budget --evidence-gates --clean-taxa` — **done:** `C1 = 0.5676 | C1+C2b = 0.4112 | Micro = 0.4190` (`+0.0406` Micro vs. Marker baseline `0.3784`, but C1 hurt by `--detox-rag`)
5. `HU GROBID + --detox-rag --role-budget --evidence-gates --clean-taxa` — **done:** `C1 = 0.5654 | C1+C2b = 0.3898 | Micro = 0.3825` (`-0.0052` C1, `-0.0455` C1+C2b vs. HU GROBID baseline `0.5706 / 0.4353 / 0.4293`)
6. `HU Marker + --detox-rag --role-budget --evidence-gates --clean-taxa` — **done:** `C1 = 0.5520 | C1+C2b = 0.3731 | Micro = 0.3870` (`-0.0317` C1 vs. HU Marker baseline `0.5837`)

**OFAT Takeaway:** `--detox-rag` is a clear negative (`-0.0558` C1), whereas both `--role-budget` (`+0.0047` C1) and `--evidence-gates --clean-taxa` (`+0.0142` C1 on GROBID, `+0.0406` Micro on Marker) improved over their immediate predecessor. Next step: test `--role-budget` and `--evidence-gates --clean-taxa` cleanly **without** `--detox-rag` against the `0.5957`/`0.5985` baselines.

### 3b. Clean OFAT Ablations without `--detox-rag` (`bio_ofat_saia` & `bio_ofat_hu`, 2026-11-22)

| Variant | Provider / Model | C1 Macro-F1 | C1+C2b | Micro-F1 | Delta vs. Parser Baseline |
|---|---|---|---|---|---|
| `GROBID + --role-budget` | `saia` / `deepseek-v4.1-flash-1017` | 0.5815 | 0.4131 | 0.3736 | `-0.0142` C1, `-0.0413` C1+C2b (drop `--role-budget`) |
| `GROBID + --evidence-gates --clean-taxa` | `saia` / `deepseek-v4.1-flash-1017` | 0.5959 | 0.4530 | **0.4516** | `+0.0002` C1, **`+0.0126` Micro** (new single-model Micro best) |
| `Marker + --evidence-gates --clean-taxa` | `saia` / `deepseek-v4.1-flash-1017` | **0.6040** | 0.4487 | 0.4124 | **`+0.0055` C1, `+0.0125` C1+C2b, `+0.0340` Micro** (new single-model C1 best) |
| `Marker + --role-budget --evidence-gates --clean-taxa` | `saia` / `deepseek-v4.1-flash-1017` | 0.5953 | 0.4271 | 0.3924 | `-0.0087` C1 vs. step above (confirms `--role-budget` hurts) |
| `GROBID + --evidence-gates --clean-taxa` | `hu` / `hu-reasoning` | 0.5434 | 0.4228 | 0.4194 | `-0.0272` C1 vs. HU GROBID (`0.5706`) — gates hurt HU |
| `Marker + --evidence-gates --clean-taxa` | `hu` / `hu-reasoning` | 0.5625 | 0.3807 | 0.3694 | `-0.0212` C1 vs. HU Marker (`0.5837`) — gates hurt HU |

**Clean OFAT Decision:** Keep `--evidence-gates --clean-taxa` for **SAIA DeepSeek 4.1** (`0.6040` C1 on Marker, `0.4516` Micro on GROBID); drop both `--detox-rag` and `--role-budget`. Keep baseline (no gates) for HU-Reasoning.

### 3c. Phase 2 (`--full-text`) & Phase 3a (`--focus-prompt`) OFAT Runs (`bio_full_*` & `bio_night_*`, 2026-11-22 – 2026-11-23)

| Variant | Provider / Model | C1 Macro-F1 | C1+C2b | Micro-F1 | Delta vs. `AutoParser` Baseline |
|---|---|---|---|---|---|
| `AutoParser + --evidence-gates --clean-taxa` *(offline baseline)* | `saia` / `deepseek-v4.1-flash-1017` | **0.6056** | **0.4469** | **0.4424** | — |
| `+ --full-text` (untruncated / >80k split) | `saia` / `deepseek-v4.1-flash-1017` | 0.5615 | 0.4023 | 0.3622 | **`-0.0441` C1, `-0.0802` Micro** (noise/FP flood) |
| `+ --focus-prompt` (v2-style wording + train rates) | `saia` / `deepseek-v4.1-flash-1017` | 0.5703 | 0.4139 | 0.3955 | **`-0.0353` C1, `-0.0469` Micro** (over-extraction) |
| `+ --full-text --focus-prompt` | `saia` / `deepseek-v4.1-flash-1017` | 0.5651 | 0.3835 | 0.3485 | `-0.0405` C1, `-0.0939` Micro |
| `AutoParser` *(offline baseline)* | `hu` / `hu-reasoning` | **0.5839** | **0.4317** | **0.4237** | — |
| `+ --full-text` | `hu` / `hu-reasoning` | 0.5427 | 0.3620 | 0.3341 | **`-0.0412` C1, `-0.0896` Micro** |
| `+ --focus-prompt` | `hu` / `hu-reasoning` | 0.5588 | 0.3968 | 0.3864 | **`-0.0251` C1, `-0.0373` Micro** |
| `+ --full-text --focus-prompt` | `hu` / `hu-reasoning` | 0.5351 | 0.3609 | 0.3207 | `-0.0488` C1, `-0.1030` Micro |

**OFAT Conclusion:** Both `--full-text` and `--focus-prompt` consistently degrade precision & Micro-F1 on **both** providers when injected into Architecture 3's RAG-anchored section prompt (16k section selection remains superior to raw untruncated dumping). Both flags are rejected for Architecture 3.

### 3d. Phase 3b: Minh Anh Building Blocks (`--self-check-reasoning` & `--per-label-quotes`, 2026-11-23)

| Variant | Provider / Model | C1 Macro-F1 | C1+C2b | Micro-F1 | Delta vs. `AutoParser` Baseline |
|---|---|---|---|---|---|
| `AutoParser + --ev --ctaxa --self-check-reasoning` (`_s5`) | `saia` / `deepseek-4.1` | 0.5861 | **0.4489** | **0.4551** | `-0.0195` C1, `+0.0020` C1+C2b, **`+0.0127` Micro** (new single-model Micro best) |
| `AutoParser + --ctaxa --s5 --per-label-quotes` (`_plq`) | `saia` / `deepseek-4.1` | 0.5856 | 0.4404 | **0.4671** | `-0.0200` C1, **`+0.0247` Micro** vs. AutoParser base (all-time single-model Micro best!) |
| `AutoParser + --self-check-reasoning` (`_s5`) | `hu` / `hu-reasoning` | 0.5459 | 0.3998 | 0.3928 | `-0.0380` C1 vs. HU AutoParser (`0.5839`) |
| `AutoParser + --s5 --per-label-quotes` (`_plq`) | `hu` / `hu-reasoning` | 0.5304 | 0.3876 | 0.3910 | `-0.0535` C1 vs. HU AutoParser (`0.5839`) |
| `AutoParser + --ev --ctaxa --eco-category-map` (`_ecomap`) | `saia` / `deepseek-4.1` | 0.5766 | 0.4167 | 0.3937 | `-0.0290` C1 vs. AutoParser (`0.6056`) |
| `AutoParser + --ev --ctaxa --level-prompt` (`_lvl`) | `saia` / `deepseek-4.1` | 0.5770 | 0.4441 | 0.4385 | `-0.0286` C1 vs. AutoParser (`0.6056`) |
| `AutoParser + --eco-category-map` (`_ecomap`) | `hu` / `hu-reasoning` | 0.5689 | 0.4134 | 0.4196 | `-0.0150` C1 vs. HU AutoParser (`0.5839`) |
| `AutoParser + --level-prompt` (`_lvl`) | `hu` / `hu-reasoning` | 0.5474 | 0.4118 | 0.4238 | `-0.0365` C1 vs. HU AutoParser (`0.5839`) |

**Key Architectural Insight (2026-11-24):** Injecting individual pieces of Minh Anh's `v4` pipeline into Architecture 3's prompt consistently underperforms (`0.54–0.58` C1 vs. `0.6056`). Rather than running a heavy multi-model consensus ensemble, the clean efficient synthesis is: **our `--auto-parser` (GROBID + Marker fallback) + `--clean-taxa` preprocessing/postprocessing paired with Minh Anh's complete `v4` prompt + 3–60w quote check in 1 call/paper**.

### 3e. Cohesive `--v4-prompt` Matrix on SAIA & HU (`bio_v4_*`, 2026-11-24 – 2026-11-25)

| Variant | Provider / Model | C1 Macro-F1 | C1+C2b | Micro-F1 | Finding |
|---|---|---:|---:|---:|---|
| `AutoParser + --ctaxa --v4` (16k) | `saia` / `deepseek-4.1` | 0.5953 | **0.4744** | **0.5019** | **All-time best C1+C2b & first >0.50 Micro** (`c2b_macro_f1 = 0.3942`, beats Minh Anh's clean `v4` `0.3733`) |
| `AutoParser + --ctaxa --v4 --full-text` | `saia` / `deepseek-4.1` | **0.6026** | 0.4625 | 0.4874 | `+0.0073` C1 vs. 16k; beats `Docling + v4` by **`+0.0261` C1 / `+0.0347` Micro** |
| `AutoParser + --ctaxa --v4 --bilingual-knn` | `saia` / `deepseek-4.1` | 0.6010 | 0.4646 | 0.4920 | `+0.0057` C1 vs. English TF-IDF |
| `AutoParser + --ctaxa --v4 --full --biknn` | `saia` / `deepseek-4.1` | 0.6016 | 0.4634 | 0.4706 | stable `0.60+` C1 |
| `Docling + --ctaxa --v4 --full-text` | `saia` / `deepseek-4.1` | 0.5765 | 0.4421 | 0.4527 | **Proof:** `AutoParser` beats `Docling` by **`+2.61` C1** under identical `v4` prompt |
| `AutoParser + --ctaxa --v4` (16k) | `hu` / `hu-reasoning` | 0.5571 | 0.4176 | 0.4279 | baseline |
| `AutoParser + --ctaxa --v4 --full-text` | `hu` / `hu-reasoning` | 0.5773 | 0.4128 | 0.4182 | `+0.0202` C1 vs. 16k; beats `Docling + v4` by **`+0.0224` C1 / `+0.0549` Micro** |
| `AutoParser + --ctaxa --v4 --bilingual-knn` | `hu` / `hu-reasoning` | 0.5671 | **0.4214** | **0.4292** | `+0.0100` C1 vs. English TF-IDF |
| `AutoParser + --ctaxa --v4 --full --biknn` | `hu` / `hu-reasoning` | **0.5815** | 0.4188 | 0.4197 | best `v4` C1 on HU (`+0.0244` over 16k `v4`) |
| `Docling + --ctaxa --v4 --full-text` | `hu` / `hu-reasoning` | 0.5549 | 0.3816 | 0.3633 | **Proof:** `AutoParser` beats `Docling` by **`+2.24` C1** on HU too |

Full 44-run per-field table: `docs/experiment_matrix.md`.

### 3f. Catch-up on Complete Caches, Fair Docling Rerun & Minh Repro (2026-11-26 – 2026-11-27)

**Setup.** After the Grünau batch all Dev parser caches are complete on `lenlenovo`: Marker 100/100, Docling Light 100/100, Minh's full Docling JSON (OCR on) 100/100, GROBID 99/100 (V2BVMBPF has no text anywhere). Queue: `scripts/run_catchup_queue.sh` + `scripts/run_minj_after_catchup.sh` (tmux `bio_catchup` / `bio_minj`, logs in `outputs/catchup_queue/`). `--minh-json` reads her Docling JSON in reading order, starts a section at every `section_header`, adds `[page N]` markers and skips footers. Everything downstream (16k budget, `--clean-taxa`, `--v4-prompt`) stays identical to the AutoParser run, so the parser text is the only difference.

**Results (Dev-100, C1 / C1+C2b / Micro; Δ against the row's immediate baseline):**

| Variant | DeepSeek 4.1 (SAIA) | Qwen3.6-27B (HU) | Finding |
|---|---|---|---|
| AutoParser `--clean-taxa`, no v4 (new no-v4 reference) | 0.5883 / 0.4400 / 0.4426 | 0.5689 / 0.4047 / 0.4083 | isolated clean-taxa run (26 Nov) |
| `+ --v4-prompt` | 0.5953 / 0.4744 / 0.5019 (Δ +0.0070 / +0.0344 / +0.0593) | 0.5571 / 0.4176 / 0.4279 (Δ −0.0118 / +0.0129 / +0.0196) | v4 lifts C1+C2b and Micro on DeepSeek 4.1 only; no C1 gain on either model |
| `--clean-taxa --level-prompt` | 0.5841 / 0.4453 / 0.4402 (Δ −0.0042 / +0.0053 / −0.0024) | 0.5469 / 0.4084 / 0.4101 (Δ −0.0220 / +0.0037 / +0.0018) | **rejected**: a second call per paper, no C1 gain on either model (second test after 3d) |
| Minh's full Docling JSON `--clean-taxa --v4-prompt` (fair rerun, vs AutoParser `--clean-taxa --v4-prompt`) | 0.5883 / 0.4626 / 0.4804 (Δ −0.0070 / −0.0118 / −0.0215) | **0.5894** / 0.4233 / **0.4426** (Δ +0.0323 / +0.0057 / +0.0147) | Gap to AutoParser shrinks from 2.6 to 0.7 C1 points on DeepSeek 4.1; on Qwen3.6-27B full Docling is level or ahead (best C1 and Micro of any Qwen run) |
| `--raw-fulltext` instead of `--full-text` (both `--clean-taxa --v4-prompt`, 25 Nov) | **0.6102** / **0.4822** / 0.5006 (Δ +0.0076 / +0.0197 / +0.0132) | 0.5458 / 0.4029 / 0.4136 (Δ −0.0315 / −0.0099 / −0.0046) | Top single run on DeepSeek 4.1 at the time, but not production-ready: no token-limit fallback (1 paper empty at the 1,048,576-token limit, 3 papers empty on Qwen). **Rejected** on Qwen3.6-27B. **Superseded 28 Nov:** the redo gave 0.5917 — the 0.6102 was a high variance draw; rejected on DeepSeek too |

**Paired bootstrap over the 100 Dev papers** (4,000 resamples, seed 42, difference A − B with 95 % CI; measures paper sampling only, not run-to-run LLM noise — every run is a single run):

| Pair (A − B) | C1 | C1+C2b | Micro |
|---|---|---|---|
| v4 − no v4, DeepSeek 4.1 | +0.0062 [−0.0431, +0.0569] | +0.0333 [−0.0043, +0.0739] | **+0.0587 [+0.0116, +0.1063]** |
| v4 − no v4, Qwen3.6-27B | −0.0120 [−0.0556, +0.0338] | +0.0122 [−0.0225, +0.0491] | +0.0190 [−0.0249, +0.0647] |
| level prompt − none, DeepSeek 4.1 | −0.0042 [−0.0324, +0.0219] | +0.0050 [−0.0197, +0.0315] | −0.0024 [−0.0365, +0.0270] |
| level prompt − none, Qwen3.6-27B | −0.0214 [−0.0558, +0.0127] | +0.0042 [−0.0204, +0.0301] | +0.0020 [−0.0337, +0.0370] |
| full Docling − AutoParser, DeepSeek 4.1 | −0.0071 [−0.0382, +0.0257] | −0.0127 [−0.0498, +0.0254] | −0.0218 [−0.0726, +0.0303] |
| full Docling − AutoParser, Qwen3.6-27B | +0.0321 [−0.0050, +0.0696] | +0.0054 [−0.0297, +0.0392] | +0.0142 [−0.0215, +0.0499] |
| `--raw-fulltext` − `--full-text`, DeepSeek 4.1 | +0.0079 [−0.0322, +0.0484] | +0.0190 [−0.0142, +0.0512] | +0.0128 [−0.0352, +0.0576] |
| `--raw-fulltext` − `--full-text`, Qwen3.6-27B | −0.0318 [−0.0722, +0.0052] | −0.0103 [−0.0521, +0.0239] | −0.0049 [−0.0449, +0.0323] |

Only the v4 Micro gain on DeepSeek 4.1 has a CI that excludes zero. Within our own top variants (raw-fulltext vs. `--full-text` vs. 16k, `--bilingual-knn`, full Docling vs. AutoParser) no C1 difference is significant.

**The 26 Nov redos did not recompute.** The catch-up queue launched 8 redos (v4 family on AutoParser and `marker_ev_ctaxa`, both models). Each ended after 2–3 s with `Papers: 100 (resumed: 100)` and 0 papers processed: `llm_rag_sections.py` resumes from `<run_id>_checkpoint.jsonl`, and the queue never removed the finished checkpoints, so the runs reloaded their old predictions and re-saved the old scores (their `run_info.json` now also shows a 1–3 s runtime instead of the real one; the redos fix both). Consequence: the AutoParser v4 numbers from 24–25 Nov (`autoparser_ctaxa_v4`, `_full_ctaxa_v4`, both `_biknn`) and both Marker `ev_ctaxa` numbers are still from **before** the complete caches (same for the OFAT ablations in 3b–3d). Fix: `scripts/run_redo_queue.sh` archives each run directory to `outputs/redo_backup/`, deletes the completed checkpoint and requests all 100 papers again (a partial checkpoint from a crash is resumed, not deleted). Re-queued on 27 Nov 02:12 UTC in tmux `bio_redo_saia` / `bio_redo_hu`, 5 runs per model: v4 16k, `--full-text`, `--bilingual-knn`, `--full-text --bilingual-knn`, Marker `--ev --ctaxa`.

**Redo results (finished 27 Nov 04:31 UTC SAIA / 09:56 UTC HU, 10/10 done markers, 0 errors).** Δ against the pre-cache number of the identical config:

| Redo run | DeepSeek 4.1 (SAIA) Δ C1 / C2b / Micro | Qwen3.6-27B (HU) Δ C1 / C2b / Micro |
|---|---|---|
| `autoparser_ctaxa_v4` (16k) | 0.5847 (−1.1 / +0.4 / −0.3) | 0.5700 (+1.3 / −0.5 / ±0.0) |
| `autoparser_full_ctaxa_v4` | 0.5759 (−2.7 / −1.3 / −2.4) | 0.5602 (−1.7 / −0.8 / +0.8) |
| `autoparser_ctaxa_v4_biknn` | **0.6102** (+0.9 / +0.7 / −0.2) | 0.5604 (−0.7 / −0.5 / −0.3) |
| `autoparser_full_ctaxa_v4_biknn` | 0.5987 (−0.3 / −0.1 / +0.3) | 0.5562 (−2.5 / −1.7 / −1.4) |
| `marker_ev_ctaxa` | 0.5767 (−2.7 / −1.5 / −1.6) | 0.5484 (−1.4 / +1.6 / +2.8) |

*(values in points, e.g. −2.7 = −0.0267; absolute values: v4 16k `0.5847/0.4784/0.4994`, full `0.5759/0.4497/0.4632`, biknn `0.6102/0.4715/0.4901`, full+biknn `0.5987/0.4621/0.4733`, marker_ev `0.5767/0.4339/0.3967` on DeepSeek 4.1; HU: `0.5700/0.4122/0.4279`, `0.5602/0.4053/0.4257`, `0.5604/0.4166/0.4264`, `0.5562/0.4016/0.4059`, `0.5484/0.3966/0.3970`.)*

**Takeaways.** (1) **Run-to-run variance is the largest effect we have measured:** identical configs (only cache state and day changed) moved C1 by −2.7 to +0.9 points on DeepSeek 4.1 and −2.5 to +1.3 on Qwen3.6-27B. Single-run OFAT deltas below ~2 C1 points should not be interpreted as real effects — this retroactively weakens several small "wins/losses" logged in 3b–3e. A proper variance test with fresh requests stays on the roadmap. (2) The ranking changes materially: `--v4 --bilingual-knn` (16k) is now the best **confirmed** run at C1 0.6102 / 0.4715 / 0.4901, tying `--raw-fulltext` (0.6102) on C1 while keeping a split fallback; rawft keeps the best C1+C2b (0.4822) and Micro (0.5006) but stays unconfirmed (pre-cache + no token fallback). (3) `--full-text` loses its edge after the redo (0.5759) — its old +0.7 C1 over 16k was variance. (4) Still pre-cache (not redone): all parser baselines from 18–21 Nov, the OFAT ablations in 3b–3d, `--raw-fulltext`, and the `docling_full_ctaxa_v4` 1:1 proof pair — rerun the Docling side before quoting the "AutoParser beats Docling" gap again.

**Redo2 results (28 Nov, 4/4 runs done, 0 errors).** Delta vs pre-cache: DeepSeek Docling Light full-v4 **0.5945 (+1.8 / +0.8 / +0.8)** — now above the redone AutoParser 16k (0.5847), a near-tie with it within variance; DeepSeek `--raw-fulltext` **0.5917 (−1.9 / −1.1 / +0.0)** — the pre-cache 0.6102 was a high variance draw, so `--v4 --bilingual-knn` (0.6102, redo-confirmed) is the single best DeepSeek run outright, with rawft rejected (token-limit handicap, no upside left); Qwen Doc Light full-v4 0.5585 (+0.4) and rawft 0.5584 (+1.3) — both confirm the Qwen verdicts (Minh's OCR JSON 0.5894 leads; rawft rejected).

**Own-mechanism batch results (28 Nov, HU/Qwen, 3-parallel; deltas vs recipe 0.5604/0.4166/0.4264).** `--eco-type-land-rule` (ectl): **C1 0.5939 (+3.4, OUTSIDE variance)**, C2b +1.4, eco_type.category 0.692 — the counterfactual's +6.9 category F1 is confirmed live; adopted for Qwen. `--service-sharpen` (svs, OUR OWN prompt rule): **C2b 0.4872 (+7.1, biggest single C2b jump ever)**, service category 0.533 — now ABOVE Minh's 0.522 on the same evaluator; C1 +1.2 (at the variance edge); adopted for Qwen. `--doc-type-scale` (dtsc): C1 +1.1, C2b +0.6 — direction consistent, within noise; candidate. `--german-glossary` (ggl): +0.1 C1 — neutral, as predicted (+8 labels too small for corpus F1); kept only for the full-set run. `--field-retrieval` (fldr): pending. Emerging Qwen final recipe: router + clean-taxa(?) + v4 + biknn + service-gate + service-sharpen + eco-type-land-rule — needs ONE stacked confirmation run (interactions untested).

**Validation program COMPLETE (28 Nov, last run svs on DeepSeek).** `--service-sharpen` on DeepSeek: C1 0.5716 (**−3.9, outside variance** — rejected; service category improved 0.400 but the rule made the model overall conservative) — the Qwen keeper (+7.1 C2b) is Qwen-only. This closes the per-provider flag catalog: DeepSeek final recipe = AutoParser + clean-taxa + v4 + bilingual-knn (0.6102/0.4715/0.4901, nothing adopted on top); Qwen final recipe = same + service-gate + service-sharpen + eco-type-land-rule (0.6085/0.5030/0.4653, beats Minh's Qwen architecture on all three metrics). Total program: 52 done-markers across both providers.

**Stack2 + field-retrieval verdicts (28 Nov):** stack2 (stack1 + `--doc-type-scale`): C1 0.5964 / C2b 0.4640 — slightly below stack1 (−1.2 C1, within variance): dtsc adds nothing on top, stack1 stays the Qwen final recipe. `--field-retrieval`: C1 0.5464 (−1.4) / C2b 0.4044 (−1.2) — REJECTED on Qwen; the positive-example retrieval did not help (the document-level biknn few-shots already carry the signal).

**Per-paper failure report habitat/level (1 Dec, agent follow-up — the "which paper types fail and why" analysis).** **habitat:** Route-Text-Classifier verliert auf 10 Papers (gewinnt 19; Netto +0.017) — Verluste sind 9× grobid_dev, 0× gold-leer, 5/10 Breadth ≥4, und die gemeinsame Ursache ist messbar: **Habitat-Evidenz lebt hinter der 16k-Grenze** (2NJD9Y9T: „Küste" 0 Treffer in den ersten 16k von 38k uncapped; DFWI5DCP: Methoden-Teil spät im Dokument; V6SVVBUH: 822-Zeichen-TEI-Armut). **level:** Rückgang 0.393→0.342 ist Signal-Dilution, nicht Truncation — 13 Verlust-Papers alle grobid, 9/13 Multi-Label; Level-Phrasen stehen im Abstract/Intro, First-Pages-Texte sind konzentrierte Scope-Statements (tp 19→10 auf Multi-Label-Papers), während Route auf 59 gold-leeren Level-Papers 44→18 seltener falsch rät. **Hybrid-Verdict (a-priori-Regel, mechanistisch begründet, nicht Dev-getunt): „Route-Texte überall, außer biodiversity_level → First-Pages" = C1 0.5220** (+0.017 über Status quo, fängt 94 % des Per-Field-Oracles 0.5224). Übernommen als neue Classifier-Bestkonfiguration. **Nächster Classifier-OFAT: Cap 16k→30k** — die 22 DS-besseren habitat-Papers sind dieselbe „Evidenz-hinter-dem-Cap"-Klasse.

**Train-908 `biodiversity_level` Systematics + Deterministic Rule `R2d` COMPLETE (3 Dec, `scripts/offline_error_fixes_experiment.py --save-winners`, 0 extra API calls) & Live OFAT `--level-systematics` RUNNING (both providers): OWN PIPELINE CROSSES `0.65` C1 (`0.6503` single-provider DS / `0.6517` own 2-provider hybrid, `0.5230` Micro — BEATS Minh-DS `0.6508` / `0.5032`!).**
- *Train-908 Systematics Audit (why we predicted `Artenvielfalt` when gold was empty):* (a) `biodiversity_level` is strongly gated by quantitative measurement & document regime on Train-908: `article` 62.5% non-empty vs. **`book` 89.7% empty (N=29), `misc` 87.5% empty (N=16), `incollection` 81.8% empty (N=11)**; papers with no `biodiversity_variable` (N=351) are 75% empty; (b) `Artenzahl`/`species richness` → 82–93% `Artenvielfalt`, whereas `Abundanz`/`Biomasse`/`Presence-Absence` frequently map to `Zusammensetzung der Artengemeinschaft` alone (76 train papers); (c) `Habitatdiversität` jumps from 8.1% (1 hab) to 26–31% (3+ hab) and 20.4% on `techreport`, covering biotope state/decline/conservation beyond numeric indices.
- *Offline Benchmark of 3 Train-Derived Deterministic Rules (0 Dev tuning):*
  - **R2d (`bibtex_type` with ≥10 train papers & ≥80% empty `biodiversity_level` → `['book', 'incollection', 'misc']` → `biodiversity_level=[]`): ADOPTED FOR BOTH PROVIDERS.** **DS-biknn alone:** `0.6102 -> 0.6162` (+0.0060, CI `[+0.0021, +0.0111]`, **100.0% win rate!**, `level 0.4000 -> 0.4298`). **Stacked on DS-Best (`ectl + A2b + hab_v3d_ptuned + R2d`):** **`C1 0.6503` (+0.0401 vs `0.6102`, 95% Boot CI `[+0.0178, +0.0658]`, 100.0% win rate!) | `C1+C2b 0.4938` | `Micro 0.5112`**. **Qwen-Best + R2d:** `0.6232 -> 0.6237` (+0.0005, neutral-to-positive, zero harm).
  - **Own 2-Provider Hybrids with R2d (100% own pipeline, NO Minh predictions):** **Hybrid A (`DS-Best+R2d + Qwen Services`):** `C1 0.6503 | C1+C2b 0.5250 | Micro 0.5221`. **Hybrid B (`A-Priori Field Specialty`: DS `hab`/`lvl`/`taxa` + Qwen `eco`/`srv`):** **`C1 0.6517 | C1+C2b 0.5258 | Micro 0.5230`** — **beats Minh-DS (`0.6508` C1 / `0.5032` Micro) on both C1 and Micro-F1** using only our CPU-only AutoParser 16k pipelines! Reproducible CodaBench ZIPs saved under `outputs/architectures/*_r2d/` and `outputs/ensembles/*_r2d/`.
  - **Rejected deterministic candidates:** `R1` (`only-Boden -> eco=[]`, 0 fires on DS, −0.005 on Qwen), `R2b` (`book/misc -> eco=[]`, −0.0062 DS / −0.0069 Qwen), `R3` (`A2b-ext` case-insensitive + genus map, 0 extra edits over exact A2b).
- *Live LLM OFAT launched (3 Dec, `lenlenovo`, both providers):* `--level-systematics` (`_lvlsys`, commit `0705af6`) exposes target `bibtex_type` in the v4 header (matching the 3 few-shot examples) + concise 3-sentence `R13` encoding Causes A/B/C (`bio_lvlsys_ds` on SAIA, `bio_lvlsys_hu` on HU — testing whether LLM-side systematics also lift `article`/`techreport` `Zusammensetzung` & `Habitatdiversität`).

**Deterministic `ectl + A2b + hab_v3d_ptuned` on DS-biknn + Own 2-Provider Hybrids COMPLETE (3 Dec, `scripts/offline_error_fixes_experiment.py --save-winners`, report `outputs/offline_error_fixes/offline_error_fixes.md`, 0 extra API calls): NEW OVERALL BEST OWN SINGLE PIPELINE (`C1 0.6444`) & OWN 2-PROVIDER HYBRID (`C1 0.6457 / C1+C2b 0.5225 / Micro 0.5201`).**
- *Key Discovery (`ectl` on DS-biknn, 0 API calls):* Per-field error anatomy revealed `DS-biknn` still emitted 13 FPs on `Äcker und Ackerbrachen` because `--eco-type-land-rule` (`ectl`, adopted for Qwen on 28 Nov) had never been applied as post-processing to `DS-biknn`. Applying `ectl` alone (14 land-only eco-type entries dropped) jumps `DS-biknn` from `C1 0.6102` → **`0.6341`** (**+0.0239**, 95% boot CI `[+0.0056, +0.0448]`, **99.2% win rate**; `eco_cat 0.6250 -> 0.6939`, `eco_term 0.5512 -> 0.6018`).
- *Full Zero-API Post-Processing Stack on DS-biknn (`ectl + A2b Taxon-Map + A4 hab_v3d_ptuned`, strictly train-derived, zero Dev fitting):* **`C1 0.6444` (+0.0342 vs `0.6102`, 95% boot CI `[+0.0115, +0.0605]`, 99.9% win rate!) | `C1+C2b 0.4904` | `Micro 0.5084`** (`habitat 0.8321`, `level 0.4000`, `eco_cat 0.6939`, `eco_term 0.6018`, `sp_group 0.6941`). Closes to **0.64 C1 points** of Minh-DS (`0.6508`) while **beating Minh-DS on `habitat` (+4.2), `taxa.species_group` (+1.4), `taxa.scientific_name` (+2.8), and overall Micro-F1 (`0.5084` vs `0.5032`)** using 1 call/paper, 16k budget, and CPU-only preprocessing. Saved reproducibly (+ CodaBench ZIP) under `outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_ectl_tgm_habv3dpt/`.
- *Own 2-Provider Hybrids (pure Lennard subpipeline: DS-Best + Qwen-Best, NO external/Minh predictions, zero Dev thresholds):*
  - **Hybrid A (`DS-Best + Qwen calibrated services`):** **`C1 0.6444 | C1+C2b 0.5217 (+0.0313) | Micro 0.5192 (+0.0108)`** — replaces only DS's uncalibrated services (`0.316/0.186`) with Qwen's `svcg+svs` services (`0.533/0.250`), keeping C1 identical while eliminating 21 service FPs. Saved under `outputs/ensembles/hybrid_own_ds_qwen_ectl_tgm_habv3dpt_srv/`.
  - **Hybrid B (`A-Priori Field Specialty`: DS `hab`/`lvl`/`taxa` + Qwen `eco`/`srv`):** **`C1 0.6457 | C1+C2b 0.5225 | Micro 0.5201`** — **highest Micro-F1 ever measured across all project pipelines** (`+0.0169` above Minh-DS `0.5032`, `+0.0061` above the 4-way consensus `0.5140`); C1 vs Hybrid A is a statistical tie (`+0.0013`, CI `[−0.0221, +0.0241]`, 53.0% win). Saved under `outputs/ensembles/hybrid_own_ds_qwen_field_specialty_ectl_tgm_habv3dpt/`.
  - **Naive 2-of-2 Intersection (`C1 0.6256`) and 1-of-2 Union (`C1 0.6325`)** both underperform DS-Best (`0.6444`), confirming that field-level provider specialization dominates blind voting across two models.

**Live LLM OFATs COMPLETE — 5/5 runs finished (`rc=0`, 2/3 Dec, both providers): all three prompt/retrieval flags REJECTED on C1; deterministic zero-API post-processing (`A2b + A4pt`) beats every prompt tweak.**
- *`--index-enums` (`_idx`, SAIA `bio_idx_ds` — completes provider pair with Qwen's `0.6053`):* **DS-biknn:** `C1 0.6102 -> 0.6036` (−0.0066), **`C1+C2b 0.4715 -> 0.4837` (+0.0122)**, **`Micro 0.4901 -> 0.5012` (+0.0111)** (`eco_cat 0.6250 -> 0.6429`, `eco_term 0.5510 -> 0.5556`, `sci 0.3681`, `ger 0.3683`, `non-article C1 0.4675 -> 0.4844`, but `habitat 0.8112 -> 0.7809` and `sp_group 0.6636 -> 0.6355`). With `A2b + A4pt`: `C1 0.6173`, `Micro 0.5149` (still below `DS_base+A2b+A4pt 0.6205` on C1). **Verdict: NOT ADOPTED on C1 for either provider** (logged as a high-Micro/C2b DS variant).
- *A1 `--doctype-knn` (`_dtknn`, stratum-aware kNN: `k-1` same `article`/`non-article` + 1 global):* **DS-biknn:** `C1 0.6102 -> 0.6063` (−0.0039), **`C1+C2b 0.4715 -> 0.4828` (+0.0113)**, **`Micro 0.4901 -> 0.5028` (+0.0127)** — notable lift on `biodiversity_level` (`0.4000 -> 0.4375`, +0.0375 at P=0.459) and taxa names (`sci 0.3746`, `ger 0.3702`), but `non-article` C1 stays flat (`0.4675 -> 0.4691`) while `habitat` (−0.028) and `sp_group` (−0.035) drop (`+A2b+A4pt` reaches `C1 0.6158`, `Micro 0.5143`). **Qwen-Best:** `C1 0.6163 -> 0.5933` (−0.0230), `non-article` C1 drops (`0.4994 -> 0.4593`). **Verdict: REJECTED on C1 for both providers** — sacrificing topical similarity for document-type matching hurts `habitat`/`sp_group` more than it helps `non-article` calibration.
- *A2a `--taxa-group-rules` (`_tgrp`, `R12` schema disambiguation in v4 prompt):* **DS-biknn:** `C1 0.6102 -> 0.5896` (−0.0206, target `sp_group 0.6636 -> 0.6280` −0.0356). **Qwen-Best:** `C1 0.6163 -> 0.6056` (−0.0107, target `sp_group 0.6161 -> 0.5915` −0.0246). **Verdict: REJECTED on both providers.** Key scientific contrast: explaining biological taxonomy in the prompt (`R12`) *hurts* `sp_group` on both models because database conventions diverge from strict taxonomy (e.g. `Oribatida -> Insekten`, `Makrozoobenthos -> Andere`), whereas the deterministic train-derived map (`A2b --taxon-group-map`, 0 API calls) *gains* on both (`+0.0305` DS, `+0.0065` Qwen).

**Error-driven 4-approach wave COMPLETE (offline A2b/A3/A4) + LLM OFATs QUEUED (A1/A2a) (2 Dec, `scripts/offline_error_fixes_experiment.py`, report `outputs/offline_error_fixes/offline_error_fixes.md`, 0 API calls for offline part).**
- *Strata & Parser Audit (Scan/Marker vs. GROBID, 0 calls):* AutoParser routed **35/100** Dev papers to Marker (1 true scan `V2BVMBPF` with `py_len < 500` + 34 sparse-TEI/low-ratio fallbacks `g_divs<=3` or `g_ratio<0.65`) and **65/100** to GROBID. Marker-routed papers score **C1 0.6174 (Qwen) / 0.6141 (DS)** vs. Normal GROBID **0.6156 (Qwen) / 0.6085 (DS)** — Marker completely neutralizes the scan/sparse-TEI penalty. The real performance cliff is **document regime**: `article` (N=51) scores **0.7177 (DS) / 0.6941 (Qwen)** vs. `non-article` (`book`/`techreport`/`misc`, N=49) **0.4675 (DS) / 0.4994 (Qwen)** — a 20–25 C1 gap. Per-field FN analysis also identifies `taxa.species_group` misses concentrated on `Andere` (11–12 FN) and `Andere Pflanzen` (6–7 FN) alongside FPs on `Gefäßpflanzen` (8 FP) and `Andere Wirbellose` (7 FP).
- *A2b — Unambiguous Train Taxon → `species_group` Map (`--taxon-group-map` / `_tgm`, 100%-pure across ≥2 train papers: `sci_map=326`, `ger_map=349`, zero Dev tuning):* **ADOPTED FOR BOTH PROVIDERS.** **DS-biknn:** `C1 0.6102 -> 0.6163` (**+0.0061**, 95% boot CI `[−0.0019, +0.0142]`, **92.3% win rate**), `sp_group 0.6636 -> 0.6941` (**+0.0305!**), `Micro 0.4901 -> 0.4943` (11 edits). **Qwen-Best:** `C1 0.6163 -> 0.6176` (+0.0013, 58.6% win), `sp_group 0.6161 -> 0.6226` (+0.0065, 7 edits). Audit log confirms exact DB taxonomy conventions (`Makrozoobenthos`/`Wirbellose`/`Makrofauna` → `Andere`; `Oribatida`/`Raubmilben` → `Insekten`; `Zostera marina` → `Andere Pflanzen`).
- *A3 — Train-OOF `biodiversity_level` Paper-Level Abstention Gate (`char_wb` 3–5 TF-IDF + `bibtex_type` balanced LogReg; OOF-selected `tau=0.39` at OOF Recall `0.9279`, TNR `0.3255`):* **REJECTED.** Hurts Qwen-Best (`C1 0.6163 -> 0.6077`, −0.0086, 11.1% win rate; `level 0.3910 -> 0.3478`, 18 papers emptied) and gives only noisy gain on DS-biknn (`0.6102 -> 0.6116`, +0.0014, 61.6% win, 16 papers emptied).
- *A4 — Trained Mini-Transformer Habitat Union (`hab_v3d_e5_base_wu_5ep` default & precision-tuned `ptuned`):* **POSITIVE ON BOTH PROVIDERS (`ptuned` strictly dominates default).** **Qwen-Best + `hab_v3d_ptuned`:** `C1 0.6163 -> 0.6219` (**+0.0056**, 95% CI `[−0.0020, +0.0132]`, **91.7% win rate**), `habitat 0.7721 -> 0.8000` (+0.0279, +23 labels). **DS-biknn + `hab_v3d_ptuned`:** `C1 0.6102 -> 0.6144` (+0.0042, 79.2% win), `habitat 0.8112 -> 0.8321` (+0.0209, +25 labels).
- *Combined Zero-API Winners (`A2b + A4 ptuned`, 0 extra API calls):* **Qwen-Best:** **C1 0.6232 (+0.0069, 89.3% win) | C1+C2b 0.4984 | Micro 0.4895** (**NEW OVERALL BEST** single-LLM + zero-API post-processing stack). **DS-biknn:** **C1 0.6205 (+0.0103, 94.4% win rate!) | C1+C2b 0.4772 | Micro 0.5024** (first DS pipeline over 0.50 Micro).
- *Live LLM OFATs launched (2 Dec, `lenlenovo`, strict OFAT on both providers):* (1) `bio_idx_ds`: SAIA `--index-enums` (started 02:01 CET post quota reset); (2) `bio_a12_hu` (HU `stack1+haball`, running) & `bio_a12_saia` (SAIA `biknn`, queued behind `bio_idx_ds`): **A1 `--doctype-knn` (`_dtknn`)** (stratum-aware kNN: `k-1` same `article`/`non-article` regime + 1 global topical match) and **A2a `--taxa-group-rules` (`_tgrp`)** (`R12` schema disambiguation for `Andere` and `Andere Pflanzen`).

**Union matrix COMPLETE (2 Dec, offline, 0 calls; `scripts/union_matrix_experiment.py`, report `outputs/union_matrix/union_matrix.md`): union pays only on habitat, and only against the weaker DS base.** Base = Qwen stack1+haball (C1 0.6163). Raw union across 9 fields x 5 sources: **only habitat with the V3d detector is positive (+0.023 F1 / +0.005 C1 — still below the strict noise floors)**; every other combination is neutral or signal-negative: eco_type.category is precision-fragile (sb_firstpages -0.164, sb_route -0.121, vote_merge -0.274 with +88 FP for +7 TP), species_group vote -0.168, all service sources negative. Calibrated variants confirm: quorum (U2) gives habitat +0.028/level +0.028 but globally C1 -0.034; weak-field gate (U3) nothing; precision>=0.75 donor gate (U4) only habitat eligible, +0.007. **Interpretation: the famous DS∪V3d = 0.8256 was a weak-base effect — DS had a habitat recall deficit (0.73) that V3d filled; the Qwen base (R 0.76-0.80 after --habitat-all) leaves little union room, and in every other field the donor sources (P 0.14-0.53) are far below base precision (P 0.57-0.78), so union can only add FPs.** Fusion verdict: habitat∪V3d goes to the milestone-2 decision layer as the one viable pair; everything else needs different mechanisms (full-doc context for recall, calibrated abstention for level, glossary/index constraints for names — index decoding partially failed for eco_term, see above).

**Index-enums OFAT verdict — Qwen COMPLETE (1/2 Dec, `--index-enums` numbered-list output; DS still running): HYPOTHESIS FAILED ON ITS TARGET FIELD.** Qwen base stack1+haball C1 0.6163 -> **0.6053 (−0.011)**, C2b 0.4946 -> 0.4866, Micro 0.4791 -> 0.4710. Per-field: habitat **0.791 (+0.019!)**, species_group 0.612 (+0.029), level 0.383 (−0.008) — but **eco_type.category 0.679 (−0.039) and eco_type.term 0.561 (−0.023), the two fields the index format was supposed to fix**; names ~flat/slightly down. Interpretation: numbered lists help where the model benefits from a compact choice set (habitat, groups), but for the 46-term eco vocabulary the index rendering confused selection more than string-copying did — the model already handled German term strings well enough (eco_term was our best-in-class 0.584), and index errors became silent term errors. **Not adopted for Qwen.** DS run pending (provider-split check).

**Habitat OFAT verdicts (1 Dec, 4 runs complete — provider split confirms the core lesson again):** **`--habitat-all` (R4 recall wording) ADOPTED for Qwen only:** habitat F1 0.746→**0.772** (Recall 0.66→0.76, P 0.86→0.78), C1 0.6085→**0.6163 — NEW OVERALL BEST single pipeline** (also eco_term 0.584, new term-best). DS: rejected (habitat −0.037, the wording traded precision 0.91→0.75 for recall — DS's conservative base suffers more than it gains). **`--habitat-per-label` (user's per-label verdict idea, in-main-prompt): habitat-best Qwen variant (0.782 at P 0.83 — the most PRECISE habitat emission measured) but C1 −0.007 → logged as habitat-specialist variant, not adopted into the recipe.** DS rejected. Final Qwen recipe: AutoParser + clean-taxa + v4 + biknn + service-gate + service-sharpen + eco-type-land-rule + **habitat-all** = **C1 0.6163 / C1+C2b 0.4946 / Micro 0.4791** (vs Minh Qwen 0.5967/0.4553/0.4372 — sweeps her on all three; vs Minh DS 0.6508/0.5389/0.5032 still behind on C1). Meanwhile the habitat detector agent reported pre-timeout: **DS ∪ V3d (fine-tuned mini-transformer detector) union = habitat 0.8256** — beats our DS (0.8112) AND Minh DS (0.790) — a hybrid candidate for the submission stack, full verdict pending agent completion (usage-limit pause).

**Route-text classifier TESTED (1 Dec, agent run; GROBID-Route-Texte statt First-Pages als Classifier-Features): habitat-Fokus-Verdict — Kriterien verfehlt, Präzisions-Asset gewonnen.** GROBID-Abdeckung wurde dabei von 407 auf **874/908 (96.3%)** repariert (36 dauerhafte Fails = Scans/kaputte TEIs, bekannte Klasse). Ergebnis (classifier-only, dev_100): habitat F1 0.703→**0.7203** (P 0.71→**0.8673**! FP 37→13; R −0.08), C1 0.5046→0.5116, species_group +0.035, eco_type.category +0.037, **biodiversity_level 0.393→0.342 (−0.05, einziger echter Verlust** — Level-Scope lebt im Abstract-Rahmen, Ganztext verwässert). Kriterien (habitat >0.75, C1 >0.55) nicht erreicht. Konfundierung: 46/908 Papers ohne GROBID-Text wirken gegen die Variante, Gewinn eher unterschätzt. Bestes Merge (backfill/stack1) 0.5749. Verdict-Zeile: *„Route-Texts: habitat-precision asset (P 0.87) for the milestone-2 decision layer; level needs first-pages framing — hybrid per-field policy is the obvious follow-up."* Per-Paper-Failure-Analyse (welche Papierarten, warum) folgt als Nachtrag.

**Label-by-label field profiles (1 Dec, all systems on dev_100, exact P/R/F1 + emission volumes; the per-variable verdicts behind the strategy).** **habitat:** our DS best (0.811, P 0.91), Minh-Qwen 0.808 close via recall (0.75 vs 0.73) — differences are emission policy on breadth docs; 6 frequent enum values, pool is 83% single-habitat (hence R4's "usually 1" bias, now countered by --habitat-all). **biodiversity_level:** everything clusters 0.39-0.44 (Llama 0.148); Minh DS 0.444 = pure volume trick (131 labels vs 67 gold, P 0.34/R 0.66); our stack1 hits EXACT gold volume (67) at best precision (0.42); classifier emits on 84 papers vs 41 gold (paper-level abstention is its level weakness). **ecosystem_type:** category WON by stack1 (0.727 vs her 0.719, via ectl volume pruning 66->53); term is the gap (0.569 vs 0.620) — improvement stack queued (README 4j: candidate-menu from classifier probabilities, index decoding, ectl extensions). **ecosystem_service:** stack1 wins/ties both halves (category 0.533 vs 0.522, term 0.400=0.400 at better precision) at near-exact volume (7 vs 8 gold); field is noise-dominated (1 paper = ±0.125 F1) — verdict: no further investment. **taxa:** species_group Minh-DS leads by +0.016 (0.680 vs our 0.664, her recall 0.78 via over-emission 138 vs 111 labels, our precision 0.65 vs 0.60 — within variance); scientific_name WE lead (0.355 vs 0.327, precision 0.41 vs 0.35); german_name statistical tie (0.335 vs 0.347). Vote-merge names are chaos (600 sci + 661 german labels) but recall-heavy — candidate-source material. Cross-field pattern confirmed at every label: OUR systems win precision/volume discipline, Minh's recall comes from over-emission her evaluator score happily accepts; the exception is habitat/level breadth recall where her full-document input genuinely sees more.

**Vote-Merge chunks TESTED (30 Nov, hu, never-run architecture from commit 984ed8d): C1 0.4005 / C1+C2b 0.2776 / Micro 0.3108 — not adopted, but a documented recall asset.** The independent-chunk + verified-vote-union merge (old English-label chunk prompt) lands between Llama-8B (0.3671) and the TF-IDF classifier (0.5046), far below the recipes (0.61). Its profile is the mirror image of our prompted pipeline: extreme RECALL (eco_type.category recall 0.96! habitat 0.84, species_group 0.84) at low precision (0.29-0.59), and ecosystem_type.term = 0.000 (the old EN->DE term mapping fails completely). Verdict per protocol: architecture tested, not competitive standalone; the recall profile (a 0.96-recall eco-category engine) is recorded as input for the milestone-2 calibrated decision layer, where recall-heavy members are exactly what a precision-restoring fusion needs.

**Fine-tuning deep-dive (30 Nov, raw generations + per-paper analysis; artifacts now in outputs/sft/ft_eval/ on Mac+lenlenovo after the gruenau /vol/tmp scratch wipe).** (1) FORMAT IS LEARNED: 86/100 generations parseable, ZERO empty outputs (chat template), and all 14 failures are pure output-length truncations on species-heavy papers (raw starts as valid JSON, cut mid-record at the 2000-token cap) — fixable with a higher cap, not a format problem. (2) THE FAILURE IS PER-FIELD EMISSION CALIBRATION, split in BOTH directions: ecosystem_type OVER-emits (labels on 79 papers vs 45 in gold; 43 papers get eco entries where gold is empty vs only 9 missed) -> precision collapse to 0.136 is an abstention failure, not vocabulary; ecosystem_service UNDER-emits catastrophically (1 paper vs 8 gold — the model over-generalized "never" from the 78%-empty train rate); habitat volume is near-correct (86 vs 98 papers, only 2 FP-papers) and is its best field (0.569); biodiversity_level sprays 85 labels vs 67 gold with low precision; german_name sprays 290 names vs 231 gold, mostly ungrounded (F1 0.077). (3) Per-paper, DeepSeek wins nearly everywhere (FT wins only ~5 papers per field, loses 20-41); FT's rare wins are multi-label breadth papers where the prompted DS is too conservative (e.g. gold 6 habitats, FT hits 3/4 emitted, DS emitted 1) — and its habitat failures include hallucinated non-enum values ("Urböden", "Bodenstruktur"). Synthesis: fine-tuning taught the FORMAT but not the per-field ABSTENTION policies — and the needed corrections point in OPPOSITE directions per field (eco-type: emit less; services: emit more), which is exactly what 908 implicit examples could not encode and what a calibrated decision layer would have to do explicitly.

**Fine-tuning VERDICT (30 Nov, full 908 QLoRA, 100-dev eval): a clean negative result — 908 examples are not enough for this task.** With the chat-template fix the format is finally mostly right (83/100 parseable, 17 failures left), but the label quality is poor: **C1 0.2914 / C1+C2b 0.1831 / Micro 0.2134** (habitat 0.569, level 0.204, species_group 0.411, eco-type 0.136/0.137, services empty, sci names 0.115). That is BELOW Llama-8B prompted (0.3671) and far below the zero-call TF-IDF classifier (0.5046) and the prompted DeepSeek recipe (0.6102). Interpretation: 908 train papers with 12k-char first-page inputs and a 9-field JSON target is too little data to teach both format and decision conventions; the prompt+retrieval architecture and the statistical baseline both dominate. The external review's "use the 908 as training data" suggestion is therefore tested and refuted AT THIS SCALE — it would need a much larger corpus (thousands of papers), a bigger base model, and multi-epoch schedules to have a chance. Artifacts: gruenau `sft/out/full_908_adapter`, `sft/code/outputs/ft_eval/{metrics.json,predictions.jsonl,raw_generations.jsonl}`.

**Weak-model ladder completed (30 Nov): EuroLLM-22B via 4k chunking + the fine-tuning bug chain.** (1) **EuroLLM-22B-Instruct** (4096-token context, 16x smaller than Llama's) ran the full recipe with `--full-text --part-chars 4000` **without a single context overflow**: **C1 0.3943 / C1+C2b 0.2420 / Micro 0.2326** on the 25-paper subset. Field signature vs Llama-8B: habitat 0.711 (P 0.84, better precision than Llama's 0.76), biodiversity_level 0.302 vs 0.148 (**+0.154 — German/multilingual pretraining pays exactly where German enums are demanded**), species_group 0.340 vs 0.250; Llama still better on eco-type category (0.532 vs 0.438). Architecture point proven: the context window is irrelevant when the pipeline chunks correctly. The TF-IDF classifier (0.5046) still beats both weak LLMs. (2) **Fine-tuning bug chain (three real bugs, all found via raw-output inspection):** (a) 8192-token sequence budget truncated training targets (~long tail), (b) fixed with 12k-char input cap + 12288 seq (verified 0/908 rows over budget), and (c) **THE killer: inference never applied the chat template** — the model was trained with Qwen's `<|im_start|>user...` template but evaluated on raw prompts -> immediate EOS -> 0-char/empty predictions on 58-77% of papers. With `apply_chat_template` at inference the same adapter produces clean JSON (3/3 probe papers, real label volumes incl. scientific names). Full 100-paper re-eval running.

**Supervised TF-IDF baseline COMPLETE (29/30 Nov, `scripts/supervised_baseline.py`, 0 API calls) — strong standalone, naive fusion refuted.** Trained only on the 908 train papers (char_wb 3-5 TF-IDF + OneVsRest logistic regression, thresholds from 5-fold train OOF, dev untouched). After fixing two implementation bugs caught by per-field tp=0/fp=0 diagnostics (joblib WRITEBACKIFCOPY crash; a rebuilt-dict overwrite wiping habitat/level/taxa emissions): **C1 0.5046 / C1+C2b 0.3073 / Micro 0.3521** on dev_100. Per field: habitat 0.703 (P 0.71 / R 0.70), **biodiversity_level 0.393 — statistically indistinguishable from our DeepSeek LLM's 0.400, strong support for the "level is a convention/statistics signal" thesis**, ecosystem_type.category 0.563 (R 0.83!), eco_term 0.427, species_group 0.436; names and service-terms not modeled by design. **As a zero-cost CPU pipeline it beats llama-8B (0.3671) by +13.7 C1 points.** Naive fusion (label union / empty-field backfill) HURTS every base: llama 0.3671 -> 0.4839/0.4753 (still below classifier-only 0.5046 — the weak LLM's wrong labels drag the merged result below the classifier alone), stack1 0.6085 -> 0.5481/0.5533, biknn 0.6102 -> 0.5477/0.5595. Verdict: classifier = strong standalone baseline + weak-model REPLACEMENT (not union); GPT's warning that the classifier may reduce a strong model's score is confirmed; the calibrated decision layer (milestone-2) is the only fusion path left.

**External review round 3 (29 Nov, Claude analysis of the llama-8B per-field degradation) — worked through, adopted.** (1) **Robustness claim phrasing corrected** (README): "robust to model substitution WITHIN a capability range (DS->Qwen: -0.2 C1); degrades substantially with a much smaller model, field-dependently — habitat most resilient (P stays 0.76), taxonomic extraction and service identification most vulnerable." (2) Three capability regimes confirmed by the diagnostics: habitat = model-independent classification (100% coverage, P 0.76 intact); level/services = emission-policy + vocabulary problems (llama level coverage collapses to 41%, services 13% coverage with P 0.00 — RECALL collapse, not precision); taxa names = entity grounding failure (llama emits only 21 sci names vs DS ~100+, 62% of its German names outside the train vocabulary = INVENTED). (3) Adopted top priority: **supervised TF-IDF label-prior baseline** (char-n-gram + OneVsRest logistic regression on the 908 train papers, thresholds from 5-fold train OOF — never dev) as the CPU baseline + weak-model compensation experiment; merges (backfill/union) with llama/stack1/biknn reported. (4) Queued: taxon candidate dictionary from 908 (sci/german/synonym + species-group association) with retrieval instead of generative name emission — llama invented 62% of its German names, so vocabulary-grounded candidate selection is the direct fix.

**External review round 2 (29 Nov, GPT strategic response to the same brainstorming prompt) — worked through, adoption plan set.** GPT's diagnosis matches ours and adds a sharp frame: the benchmark hides TWO tasks — (A) scientific information extraction vs (B) annotation-policy prediction — and our precision collapse on policy/report/brochure papers is a Task-B problem, not an LLM problem. Adoption of its 9 proposals against our evidence:

| GPT proposal | Our verdict | Why / evidence |
|---|---|---|
| 1 Level specialist detector (7 hypotheses, evidence-type classification, global adjudication) | **ADOPT — milestone-2 experiment** | Level gap is DS-only residual (+0.9 C1, below noise on single runs) — needs per-field paired eval + 2 seeds to measure honestly. Claude flagged the same ceiling; GPT adds the objective/result evidence distinction (their L4-analog WITHOUT confidence over-firing) — that part is genuinely new vs our parked decision |
| 2 Document-regime classifier + per-regime abstention (learned from 908 train, OOF) | **ADOPT — next (cheap, offline-ish)** | Upgrades our dtsc (LLM-classified, hard rule, +1.1 in variance) to a learned, threshold-free version; directly targets error pattern #1 (breadth-docs, 5/10 error papers) |
| 3 OOF-trained field-specific decision layer (logistic regression on neighbor support / quote pass / section / regime) | **ADOPT — milestone-2** (needs LLM predictions on train subset = quota) | Generalizes our provider-dependent hand rules (the strongest meta-finding of the whole program) |
| 5 Supervised label priors (multilabel char-n-gram logistic regression on 908 texts, merged with LLM) | **ADOPT — immediate (0 API calls to build)** | Cheapest new lever; extends the model-robustness finding (complementary error profiles); uses our existing TF-IDF infra |
| 6 Evidence intermediate representation | AGREES with our rejection (GPT explicitly says do not repeat the mandatory bottleneck); optional feature layer parked |
| 7 Stability-aware selective inference | Engineering, after the experiments (needs 2x runs) |
| 8 Layered deterministic replay | Partially exists (checkpoints + run_info); 3-layer versioning noted for milestone-2 |
| 9 Coverage controller | Parked — risk of recreating the expensive pipeline; cap at 1 retrieval pass if ever tried |

GPT's methodology demand is adopted immediately: **dev-100 is now architecture-selection only; all learned thresholds/calibrations come from train or OOF-train** (our audit table's 33 flagged papers = the diagnostic subset GPT asks for; 67 clean papers = the healthy control group). Also adopted: per-field paired reporting per model-variant.

Llama per-field degradation (GPT §10 question answered, llama-8B vs DeepSeek, same recipe): habitat -0.172, level -0.252, eco_cat -0.093, eco_term -0.285, sp_grp -0.414, sci_name -0.300, ger_name -0.303, svc_cat -0.223, svc_term -0.186. Interpretation per GPT's rubric = "moderate-to-large degradation, model-dependent reasoning tasks hit hardest": the pipeline's structure holds (0 empty papers, habitat P 0.76), but conventional classification (species_group -0.41, German names -0.30, eco terms -0.29) collapses. This is the interesting scientific result GPT predicted: the architecture separates conventional classification (robust) from semantic reasoning (model-dependent).

**External review cross-check (28 Nov, brainstorming prompt sent to Claude/GPT).** (1) Claude's arithmetic confirms our parked decision: closing the biodiversity_level gap completely is worth only ~+0.9 C1 (0.400 -> 0.444, /5 fields) — below the ±2–3 variance floor. And the gap is already CLOSED on Qwen: our stack1 level F1 0.418 (P 0.42 / R 0.42) vs her Qwen 0.409 (P 0.32 / R 0.57) — the level issue is a DeepSeek-only residual. (2) Claude's big untried lever, endorsed: **use the 908 labeled train papers as TRAINING data** (LoRA/SFT on an open model instead of prompting). Genuinely new — we only ever used train labels as few-shot examples and post-rule statistics. Feasibility: university GPU server (Gruenau) + LoRA on an 8B-32B open model, dataset buildable from train.jsonl + parsed texts, serving via vLLM; train-only training (no dev fitting). Would also give the milestone a genuinely OWN trained model. Decision pending (new workstream, needs GPU access + Go).

**Fine-tuning pilot FAILED at 50-example scale, full 908 run launched (28/29 Nov, gruenau9 A100).** QLoRA (Qwen2.5-7B-Instruct, r16/alpha32, 3 epochs, 58 s train time) on only 50 train papers did NOT learn the output format: 20/25 dev generations were unparseable (JSON repair caught partials), all fields ~0 F1, train loss plateaued at 1.78 with token accuracy 0.64 — a clean underfit, exactly the small-data risk the external review flagged. Where it parsed (5 papers), scientific_name precision was 0.80 (4/5 correct) — the model CAN copy species names, it just needs the full data. **Full 908-paper run launched** on the gruenau A100 (GPU-only, zero SAIA quota; dataset `scripts/build_sft_dataset.py`, runner `scripts/gruenau_full_ft.sh`, JSON repair + 1500-token generation cap in the eval). Caveat per protocol: the 908 gold records are train-split labels used for training — dev stays untouched, so a dev-100 evaluation remains fair. Results pending (~2 h wall).

**Consensus replay (28 Nov, offline, `scripts/consensus_replay.py`): label-level voting across the 8 fresh member runs — NEW BEST SYSTEM.** Sweep over member sets x vote threshold k (label survives with >= k member votes, corpus-evaluated). Highlights: **MIX4 k=3** (Minh-DS + Minh-Qwen + our-stack-Qwen + our-biknn-DS, 3/4 votes): **C1 0.6354 / C1+C2b 0.5414 / Micro 0.4953** — beats Minh's best single pipeline on C1+C2b (+0.25), C1 −1.5 (tie-ish), Micro −0.8. **MIX4 k=2: C1 0.6551 / C2b 0.5207 / Micro 0.5140** — beats her on C1 (+0.4) and Micro (+1.1), C2b −1.8. MIX6 k=4: 0.6402 / 0.5301 / 0.5045 (adds stack2, ctaxa, minhjson). DeepSeek-only consensus (DS3 k=2): 0.6267 / 0.4953 / 0.5089 — beats every single DS run of ours. Caveats, per OFAT honesty rules: the k-threshold was swept on dev -> the chosen k is **dev-optimistic**; members are single runs (variance ±2–3); the ensemble includes her pipeline as a member. Still: the best measured system of the project is now the 4-pipeline consensus, and it needs 4 runs per evaluation instead of 2.

**QWEN MILESTONE (28 Nov, both runs healthy 100/100, same evaluator):**QWEN MILESTONE (28 Nov, both runs healthy 100/100, same evaluator): the stacked own recipe BEATS Minh's architecture on Qwen on all three metrics.** Stack1 (recipe + service-gate + service-sharpen + eco-type-land-rule, one combined run): **C1 0.6085 / C1+C2b 0.5030 / Micro 0.4653** vs her pipeline F on Qwen: C1 0.5967 / C1+C2b 0.4553 / Micro 0.4372 (her run: 0 failed, 100/100, lowered context windows 200k/180k — the earlier 26 overflow-400s are fixed). Field sweep: we win 7 of 9 fields (service category +0.149, term +0.124, eco_cat +0.068, sci_name +0.052, ger_name +0.045, eco_term +0.048, level +0.009); she keeps habitat (−0.062) and species_group tie (−0.004). Caveats: single runs — the C1 edge (+1.2) is within the ±2–3 variance band, the C1+C2b edge (+4.8) is at its edge; her run is her FULL default stack (level prompt + all rules), so the comparison is architecture-vs-architecture. The deeper finding: **our recipe is model-robust, hers is model-dependent** — on DeepSeek she leads C1 by 4.1 points, on Qwen we lead by 1.2 (stack) / tie (ectl single 0.5939 vs 0.5967). Her full-document architecture degrades 5.4 C1 points on the weak model; our sectioned recipe with convention post-rules degrades 0.2. Remaining open: DeepSeek-side runs of ectl/svs (quota), field-retrieval, stacked DeepSeek confirmation.

**Service-gate + pairing verdicts (28 Nov, provider split again).** `--service-gate`: Qwen 0.5715 C1 (+1.1) / C1+C2b 0.4265 (+1.0) — helps there; DeepSeek **0.5874 (−2.3 C1)** — hurts (service term gains slightly, but true services get dropped) — adopt for Qwen only, rejected for DeepSeek. `--german-pairing-names` on Qwen: 0.5675 (+0.7 C1), german_name 0.243 -> 0.282 (+4 points) — modest, within variance, kept as candidate. DeepSeek pairing + eco-type-land-rule runs queued. **Budget verdict final:** DeepSeek b64k 0.5881 (−2.2 C1) — budget x4 rejected on BOTH models (Qwen flat/negative) — Minh's edge is definitively not context volume with our structured sections. **SAIA daily quota exhausted 03:27 UTC** (trainverif grobid arm paused at 42/46, SAIA chain blocked ~20 h); HU parallel batch unaffected (ectl 52/100, svs, ggl running; fldr, dtsc queued).

**Level-fold verdict (28 Nov, both models): REJECTED.** Folding Minh's level rules into the main prompt did NOT lift level recall: Qwen 0.5521 C1 (−0.8 vs recipe) with level P 0.40 / R 0.37 / F1 0.385; DeepSeek 0.5908 (−1.9) with level 0.391 — slightly WORSE than the recipe's plain-prompt level (0.400) on both. The folded rules change nothing about the model's conservative emission behaviour: level recall stays at 0.37 vs Minh's 0.66, which her L4 confidence mechanism achieves by over-firing (P 0.34). Conclusion: prompt RULES do not move level recall — only a threshold/fire mechanism does. The parked `--level-confidence` (user decision, pipeline identity) is therefore the only proven lever for the remaining ~0.9 C1 points of the level gap; whether to un-park it stays open.

**Flag prices so far (28 Nov, single runs — deltas under ~2 points stay inconclusive).** `--clean-taxa` is **provider-specific**: recipe minus clean-taxa on DeepSeek costs **−3.9 C1 (0.6102 -> 0.5713, outside variance — clean-taxa is a real keeper there)** while on Qwen removing it changed +0.8/+1.0/+1.3 (slightly negative effect, within noise) — keep it for DeepSeek only, per the per-provider adoption rule. Budget x4 (b64k) on Qwen: C1 exactly flat, C2b/Micro −0.9 — the more-context hypothesis is not confirmed with our structured sections there; DeepSeek twin queued.
**Evidence-gates verdict (both providers done):** recipe plus gates on DeepSeek 0.6065 / 0.4704 / 0.4828 (−0.4 / −0.1 / −0.7) and on Qwen +1.1 C1 with the rest flat — **neutral on both, slightly negative tendency on DeepSeek**; not adopted (the v4 prompt already ships its own 3–60-word quote check, so the gates are redundant). `--clean-taxa` verdict: keeper on DeepSeek (−3.9 C1 without), inconclusive on Qwen (+0.8 without, within noise) — kept on both, DeepSeek adoption now variance-backed.

**First flag prices (validate queue, Qwen3.6-27B; DeepSeek side queued):** recipe redo baseline 0.5604 / 0.4166 / 0.4264. Recipe **minus** `--clean-taxa` → 0.5681 / 0.4265 / 0.4393 (**+0.8 / +1.0 / +1.3, all three up**) — clean-taxa hurts on Qwen; verdict pending the DeepSeek twin (per-provider adoption). Recipe **plus** `--evidence-gates` → 0.5713 / 0.4157 / 0.4269 (+1.1 C1, C2b/Micro flat) — neutral; both stay below the ±2–3 single-run variance, so neither is proven. **Done 28 Nov:** DeepSeek twins done — clean-taxa keeper DS-only (removal costs −3.9), evidence-gates neutral/rejected; budget 64k rejected on both; level-fold rejected on both.

**Second redo queue (queued 27 Nov 13:09 UTC, tmux `bio_redo2_saia` / `bio_redo2_hu`, `scripts/run_redo2_queue.sh`):** the remaining claim-anchoring pre-cache pairs, run order per model: `docling_full_ctaxa_v4` (`--docling --full-text --clean-taxa --v4-prompt`) then `autoparser_ctaxa_v4_rawft` (`--auto-parser --clean-taxa --v4-prompt --raw-fulltext`). The rawft redo keeps its known token-limit handicap on purpose (1 empty paper on DeepSeek 4.1, 3 on Qwen3.6-27B) — it is a same-config variance check and confirmation of 0.6102, not a production fix; the split fallback for over-limit papers stays a separate code task. **Done 28 Nov — results above: rawft = variance draw (0.5917), rejected.**

**Flag-pricing validation queue (queued 27 Nov 14:54 UTC, tmux `bio_validate_saia` / `bio_validate_hu`, `scripts/run_validate_queue.sh`, waits for redo2 on the same side):** `--clean-taxa` and `--evidence-gates` were only ever measured inside bundles. Two runs per provider price them against the confirmed recipe: (A) recipe **minus** `--clean-taxa` → run_id `autoparser_v4_biknn` (both providers, fresh dirs), (B) recipe **plus** `--evidence-gates` → `autoparser_ev_ctaxa_v4_biknn` (the gates are *not* part of the v4 recipe — v4 ships its own quote check — so B measures them as an addition). Baselines: DeepSeek 4.1 `0.6102 / 0.4715 / 0.4901`, Qwen3.6-27B `0.5604 / 0.4166 / 0.4264` (both redo-confirmed). Caveat from the redo variance finding: single-run deltas under ~2 C1 points stay inconclusive even so. **Done — verdicts above (clean-taxa keeper DS-only, evidence-gates rejected on both).**

**Budget + level-fold queue (queued 27 Nov, `scripts/run_validate2_queue.sh`, waits for the flag-pricing queue on the same side):** two new flags in `llm_rag_sections.py` (2026-11-27, backward compatible — defaults reproduce the old behavior and run_ids exactly): `--budget-chars N` (total prompt character budget across sections, default 16000) and `--level-fold` (injects a compact adaptation of Minh's level_v1 rules — enum definitions, base rates, main-subject rule, empty-list validity — into the v4 main prompt; no second call). Four runs, both providers, recipe + `--budget-chars 64000` (run_id suffix `_b64k`) and recipe + `--level-fold` (`_lvlf`). Rationale: Minh's repro feeds 3–4× more document content, and her field-level leads sit exactly where our budget cuts (eco_type +6 to +9 points, level 0.444 vs. 0.394); the second-call variant of the level prompt lost C1 twice; the fold was tested 28 Nov and REJECTED on both models (level recall unchanged 0.37, C1 −0.8/−1.9).

**Overfitting note for the planned neighbour-based service rule (from Minh's pipeline F).** The rule ("drop a paper's ecosystem services when none of its 3 similar training papers has any") is derived from TRAIN label statistics only — legitimate supervised signal, not dev overfitting. What uses dev is (a) the OFAT adoption decision and (b) any threshold tuning. We keep the rule threshold-free (0 of 3 neighbours) to limit that surface and log it as dev-optimistic-adopted per the OFAT protocol. Minh herself marks her post rules as "chosen after seeing dev" in her README, with her eco-type rule at bootstrap 95 % robustness and her level prompt at only 73 % — the level prompt rule is therefore NOT copied despite her higher level score, only the fold of equivalent rules into our main prompt is tested.

**Neighbour service rule implemented + queued (27 Nov, `scripts/run_validate3_queue.sh`, tmux `bio_v3_*`, waits for validate2 on the same side):** new flag `--service-gate` (run_id suffix `_svcg`, commit 2026-11-27): after normalization, drop the paper's `ecosystem_service` entries when none of the k=3 retrieved training neighbours (the same few-shot neighbours already used by the prompt) has any service labels. Two runs per provider, recipe + `--service-gate`. **Done — verdict above (Qwen +1.1 adopted, DeepSeek −2.3 rejected).**

**Housekeeping (27 Nov):** `.gitignore` now ignores all of `outputs/*` (previously only `base_models/` and `architectures/` were covered — run-log directories such as `outputs/catchup_queue/` were untracked-but-unprotected on the server clone).

### 4c. Router verification on the 908 train papers (started 2026-11-27)

The router rules were derived on Dev-100; the train split (labels never used for the rules) is the overfitting-free check. Two layers:

**Signal audit (done, 0 API calls).** Cheap PyMuPDF signals on all 908 train PDFs vs. the 100 dev papers (`~/router_train_signals.json` on lenlenovo):

| Route | Train (908) | Dev (100) |
|---|---|---|
| Scan / no text layer → Marker | **36 (4 %)** | 1 (1 %) |
| Pages ≥ 25 → Full Docling | **173 (19 %)** | 41 (41 %) |
| Pages ≥ 40 | 111 (12 %) | 31 (31 %) |
| Chars < 15 000 | 64 (7 %) | 6 (6 %) |

**Dev is not representative:** dev contains twice the share of long papers (41 % vs. 19 %), so router gains measured on dev shrink to roughly half on the full corpus in expectation; the scan rule becomes more relevant (4 % vs. 1 %). GROBID-shape signals (g_divs/g_ratio) for all 908 are being computed in a batch (`bio_grobid_train`, `data/parsed_text/grobid_train/`).

**Downstream check (queued, `bio_trainverif`, waits for validate3).** New flags in `llm_rag_sections.py` (commit `cc374e7`): `--split train`, `--ids-file`, `--knn-exclude-self` (mandatory on train — the paper itself must never appear as its own few-shot neighbour), run_id suffix `_tr`, split logged in run config. Stratified sample `scripts/train_router_sample_ids.txt` (seed 42): 20 long (≥ 25 pages), 10 medium (10–24), 10 short/clean, 6 scan → 46 papers. Three parser routes with identical baseline prompt flags, compared per-paper on train labels: GROBID vs. Docling Light (converts on the fly) vs. Marker (**note:** no Marker cache on lenlenovo → this arm currently falls back to PyMuPDF text; a real Marker arm needs the HP Marker conversions or a train Marker batch). Success criterion: the long-paper route must reproduce its dev per-paper advantage on the 20 long train papers; the scan papers must beat GROBID. **DONE 28/29 Nov (all three arms 46/46, 0 failed — evaluation: `scripts/train_router_eval.py`).** Per-group C1 on train labels (stratified sample: scan 6, short 10, med 10, long 20): **scan: Marker 0.504 > GROBID 0.403 (+10 — scan rule confirmed)**; **long: Docling 0.613 > GROBID 0.585 (+2.8 — long rule confirmed directionally, n=20)**; short: Docling 0.664 best; med: Marker 0.763 best (noise). Twist: Docling Light is competitive-to-best in EVERY group on this sample (corpus 0.6286 > GROBID 0.6103), and GROBID never wins a group — consistent with the dev finding that the old 'AutoParser beats Docling' gap was variance. Caveats: n=10-20 per group, single runs, baseline prompt (no v4/ctaxa) so absolute numbers are not leaderboard-comparable. Verdict: both router rules hold directionally on train labels; the deeper question (is GROBID-first routing still the right default, or is Docling-Light the better general parser?) moves to the milestone discussion with the dev-side evidence.

**Minh repro (0 extra requests, scored 27 Nov).** Her pipeline F (`minhanh_testing@ac98eac`) ran on `lenlenovo` in `~/Home/minhanh_repro/` with our PDFs, gold files and schemas (25 Nov, 217 fresh SAIA requests; 98 papers in one call, 2 in parts; verbatim checker 3–60 words; level prompt; eco-type rule dropped 10 entries; service rule dropped 13 entries in 12 papers). Her dev selection is exactly our `dev_100_ids`. Scored with our evaluator on the identical 100 papers: **C1 0.6508 / C1+C2b 0.5389 / Micro 0.5032** (her own scorer gives the same C1; her "c2b" 0.4534 is a different definition). Against the redo-confirmed best run (`autoparser_ctaxa_v4_biknn`, re-bootstrapped 28 Nov): C1 **+0.0402 [−0.0018, +0.0825]** (right at the significance edge), C1+C2b **+0.0668 [+0.0180, +0.1183], P = 1.00**, Micro +0.0130 [−0.0308, +0.0562].

| Field F1 | Minh's pipeline F | Our best (`autoparser_ctaxa_v4_biknn`, redo-confirmed) |
|---|---:|---:|
| habitat | 0.790 | 0.811 |
| biodiversity_level | 0.444 | 0.400 |
| ecosystem_type.category | 0.719 | 0.625 |
| ecosystem_type.term | 0.620 | 0.551 |
| taxa.species_group | 0.680 | 0.664 |
| taxa.scientific_name | 0.327 | 0.355 |
| taxa.german_name | 0.347 | 0.335 |
| ecosystem_service.category | 0.522 | 0.316 |
| ecosystem_service.term | 0.400 | 0.186 |

She wins on `ecosystem_service` and `ecosystem_type`; we are ahead only on taxa names. Two open points: (1) her README reports C1 0.6881 for the same defaults, the repro gives 0.6508 — unexplained, so ask for her original `predictions.jsonl` and score it before quoting either number; (2) her neighbour-based service rule (drop a paper's services when none of its similar training papers has any) was never tested in our pipeline — it is not implemented there, and our `ecosystem_service.term` precision is 0.125.

**Commands.**

```bash
# fair Docling rerun on Minh's JSON cache (26 Nov) and the real redos (27 Nov)
.venv/bin/python -u src/models/architectures/llm_rag_sections.py --provider saia --model deepseek-v4.1-flash-1017 --rpm 20 --minh-json --clean-taxa --v4-prompt
.venv/bin/python -u src/models/architectures/llm_rag_sections.py --provider hu --model hu-reasoning --rpm 15 --minh-json --clean-taxa --v4-prompt
ssh lenlenovo 'tmux new -d -s bio_redo_saia "bash /tmp/run_redo_queue.sh saia"'   # and ... hu
# offline scoring + paired bootstrap (read-only, 0 API calls), from the repo root on lenlenovo
.venv/bin/python scripts/paired_bootstrap.py \
  --pair llm_rag_sections_hu_hu-reasoning_minhjson_ctaxa_v4 llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4 \
  --external minh=$HOME/Home/minhanh_repro/runs/20261125-180748_full_text_dev \
  --pair minh llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn
```

### 3g. Exemplar error analysis: stratified random 10 wrong papers (0 API calls, 2026-11-27)

Random sample (seed 42, `scripts/error_sample_analysis.py`) from the confirmed best run (`autoparser_ctaxa_v4_biknn`, DeepSeek 4.1), stratified over the four weak fields (3 level / 3 service / 2 taxa / 2 ecotype errors). 83/100 papers have >=1 error on those fields; **all 10 drawn papers are flagged in `docs/dev_100_paper_audit_table.md`** — the 33 flagged (gold-problem) papers carry most of our errors, clean papers we mostly get right.

Failure patterns (papers can hit several):

| Pattern | Papers (of 10) | Mechanism | Addressed by |
|---|---|---|---|
| **Empty-gold breadth/policy docs: model reads real content and fires** (FP inflation) | 5/10 (`29Q84X7V`, `PMJGMLUG`, `4Z67G9T5`, `4FCS62W5`, `4BAX6GKK`) | DB convention: policy/report docs get empty level/service/ecotype labels; the model legitimately finds e.g. pollination in a plant-pollinator paper and labels it — exact-match punishes right answers | precision ceiling, partially: service-gate (queued), R3/R4 already in prompt |
| **Collective/plural taxa conventions** | 4/10 (`4Z67G9T5` "-" + group names, `3LGPK6BL` "Auenvegetation", `64C65W5I` "Seehunde" vs our "Seehund" (singular/plural exact-match miss!), `V2BVMBPF`) | DB uses collective German group names, the "-" rule, plurals; we output species/collectives in other forms | R7 partially; exact-match scatter (known) |
| **Eco-type convention mapping** | 5/10 | Floodplain studies -> DB "II Binnengewässer/Fließende Gewässer" (the Aue->II convention), marine state-reports -> empty; we choose ecologically reasonable terrestrial/marine categories instead | NOT addressed yet; candidate: train-derived convention note (same legitimacy class as the service gate) |
| **Level default-bias** | 3/10 (`3LGPK6BL`, `3Z5BFIBL`, `29Q84X7V`) | evidence for "Zusammensetzung der Artengemeinschaft" present in text (probe: DOC), we pick the frequent default "Artenvielfalt" | level-fold (running now) |
| **German names for English papers** | 2/10 (`4FCS62W5` Latin all correct, German names missing) | German names are translations, quote gate demands verbatim German | queued hypothesis "translated names + English evidence" |
| **Budget cuts** | 2/10 papers, ~5 label cases (`3Z5BFIBL` taxa list, `4Z67G9T5` "-", `V2BVMBPF` level probe was IN budget) | evidence beyond/borderline of the 16k window | budget-chars 64k (running now) |
| **Scan papers** | 1/10 (`V2BVMBPF`, 1975 scan) | OCR route works partially; several labels remain unrecoverable | router scan rule |

**Scan papers: Docling does NOT help (same day, `scan_paper_check.py`).** On the only dev scan `V2BVMBPF` (1975, no text layer): Docling Light extracts 0 chars (do_ocr=False -> blind, C1 0.333 = habitat fallback only); GROBID TEI missing (blind); PyMuPDF 0 chars. Marker's own OCR yields 23 KB and scores C1 0.684 (plain) / 0.760 (ev+ctaxa, pre-cache) — the best of every run. Full Docling with OCR (Minh JSON) extracts MORE text (27 KB) but scores LOWER (0.533, same as our AutoParser run that routes the scan to Marker). So the scan rule stands: **Marker OCR beats full Docling OCR on scans** at CPU cost, with n=1 on dev (more evidence: the 6 scan papers in the train verification sample; note the trainverif Docling-Light arm will be blind on those by design). Even the best scan result misses the level pair and the Aue->II eco-type convention — scan papers stay hard for convention reasons, not OCR reasons.

**Plural-convention check (same day, `german_plural_check.py` over all 908 train + 100 dev gold labels).** German taxa names are plural-dominant but NOT mechanically plural: Seehunde 11/0, Vögel 39/0, Insekten 14/0, Pflanzen 36/0, Bäume 9/0 (singular never in gold) — but **Kegelrobbe 10x singular, Kegelrobben 0x** and Fisch 9 vs Fische 61 (mixed). The convention follows the DB's per-name label history, not a grammar rule. A train-vocabulary-driven normaliser (map a predicted non-vocab form to a unique vocab variant, e.g. Seehund -> Seehunde) fixes exactly 1 label on dev (`64C65W5I`, FP->TP double effect, ~+0.0004 C1) — too small for its own OFAT. IMPLEMENTED 27 Nov as the opt-in flag `--german-plural-norm` (run_id suffix `_gpn`, unit-tested: 12 cases incl. single-vowel umlaut only — 'Baum'->'Baeume' via a->ae, 'Kegelrobbe' preserved, ambiguous forms untouched). It rides in the production full-set run instead of a dev OFAT; vocabulary comes from train only, no dev fitting.

**German-name mechanism (same day, `german_name_mechanism.py`).** Gold: 5057 taxa entries, 93 % paired sci+german, 342 german-only, 0 sci-only — German naming is obligatory in the DB. Dev: 63 papers carry German gold names; 41 have them literally in the document (German-language papers), 22 are English papers requiring translation. On those 22 the best run scores german F1 0.38 (P 0.42 / R 0.34) while emitting 45 German names whose quotes are English text spans passing the checker — the quote gate does NOT block translations (old hypothesis disproved). Misses: 19 of 56 missed German names pair to a Latin name we predicted right (a train-derived 1524-pair Latin->German glossary would fix 8); the remainder are undetected species or German-only collective terms. Plan: prompt pairing rule (sci => german, translate) + glossary post-normalisation in clean-taxa. Open check: do we emit German names on the 37 papers with no German gold (precision leakage)?

**Plural normaliser implemented (27 Nov, commit after `d6585c4`):** `--german-plural-norm` as opt-in flag; see the updated plural-convention paragraph above.

**Precision-leak check + pairing rule implemented (27 Nov, `german_leak_check.py`, flag `--german-pairing-names` / `_pgn`).** All 37 papers without gold German names have no gold taxa at all (consistent with the 0 latin-only convention). The best runs emit 24 (SAIA) / 32 (HU) German names there — pure FPs; the oracle counterfactual (emptying those papers) lifts german_name F1 by +2.1 / +2.3 points (0.335 -> 0.356 SAIA). The new `--german-pairing-names` prompt rule (R7 extension: every scientific_name must carry its German name, translated if needed) trades this leak against the 19 missed pairings, so it is queued as OFAT (validate4, `scripts/run_validate4_queue.sh`: SAIA waits for trainverif, HU waits for validate3) rather than adopted by assumption.

**Idea check: term/category consistency rule — dead (28 Nov, `term_category_check.py`).** Every gold term belongs to exactly one category, but the best run emits ZERO category-inconsistent terms (the v4 prompt already lists terms grouped under their category). Rule would touch nothing; not queued.

**Why Minh wins on level/service/eco-type — P/R decomposition (28 Nov, best run vs her repro, same papers).** The base v4 prompt is identical between both pipelines, and her input format adds nothing on DeepSeek (minh-json run ties ours) — so the edge is NOT the prompt. It splits into three named mechanisms: (1) **`biodiversity_level` is pure recall**: she scores P 0.34 / R 0.66 vs our P 0.41 / R 0.39 — her L4 confidence rule (keep levels with self-estimated P >= 0.2) over-fires (58 papers vs gold 41, we emit 52) and wins F1 through recall; we did NOT adopt that mechanism. (2) **`ecosystem_service` is pure precision**: identical recall (0.75/0.75 category) but she emits services on only 14 papers vs our 29 (gold: 8) — her neighbour service rule removes exactly the FP papers; our `--service-gate` (validate3) tests this. (3) **`ecosystem_type` is precision too**: recall equal or ours higher; her land-only rule supplies it — our `--eco-type-land-rule` (validate5) covers it (counterfactual +6.9 category F1). Remaining un-adopted piece: the level confidence threshold. **Deliberately parked (28 Nov, user decision):** it is Minh's mechanism, and after service-gate + eco-type-land-rule the label-level logic would otherwise converge with her pipeline. Our level approach stays `--level-fold` (rules folded into one call — hers is a second call + confidence). If level-fold closes the gap, done; if the milestone needs the last ~0.9 C1 points, revisit with a clearly credited `--level-confidence` OFAT.

**Batching idea (28 Nov, queued as OFAT 4e):** 10 papers per call (JSON array keyed by paper_id)
— context fits trivially; the failure mode is cross-paper label contamination, where each swapped
label counts as FP on one paper and FN on the other. Decisive test costs only ~10 requests. The
safer variant batches Evidence-Decoder Stage A (spans only), where misattribution is filtered by
similarity — noted in the decoder spec.

**Own prompt work (28 Nov):****Own prompt work (28 Nov):** routing distribution documented in the README (Dev 1 % scans / 41 % long / 88 % GROBID; Train 4 % / 19 % / pending; test prior follows train). Own prompt candidates grounded in our P/R analysis: `--service-sharpen` (R9: label a service only when the study itself examines/measures it — targets service precision 0.20/0.11 with our own wording, complementing Minh's post-rule approach) implemented and queued as validate6; own level-recall wording (recall-first folded guidance) planned after level-fold reads out. These keep prompt-side contributions ours while Minh's mechanisms enter as post-rules.

**Own architecture batch on HU (28 Nov, user decision: 3 concurrent HU runs, bridge raised to max_parallel_requests=3 / 30 RPM).** Three own-mechanism flags implemented and queued HU-only: `--german-glossary` (train-derived Latin->German fill, +8 dev labels measured), `--field-retrieval` (per-field positive-example retrieval for the sparse fields), `--doc-type-scale` (model classifies document type; services dropped on report/policy/brochure/book). Runner: `scripts/run_hu_parallel_batch.sh` (7 stages incl. the queued service-gate/pairing/ectl/sharpen, self-regulated to max 3 concurrent via running-process count; replaces the sequential HU waiters). SAIA side stays sequential until the approach proves out. The Evidence-Decoder (architecture idea 3) is prepared as an idle-time task.

**Runner incident (28 Nov 01:47-01:55, resolved).** The first `run_hu_parallel_batch.sh` version captured `$(start_job)` including the log()'s tee lines, so the multi-line "PID" broke `kill -0` bookkeeping: every job was declared finished after ~60 s, bogus done-markers cascaded through the old sequential waiters, and ~10 HU runs started (cap 3). Emergency stop: all runs except the furthest-along level-fold (57/100) were killed (all checkpoint-resume, 0 data loss), bogus markers removed, pid capture fixed (global LAST_PID, documented in the script), runner restarted. Lesson: never capture a function that tees; self-matching pkill over ssh needs bracket patterns.

Takeaway: our remaining error mass is dominated by gold-convention/gold-noise papers, not by parser or budget failures — the two running tests (budget, level-fold) hit the smaller patterns; the biggest single new lever is the eco-type convention (train-derived, like the service gate).

### 4. 4-Way Parser Diff & Objective Routing Analysis (0 API Calls, 2026-11-21)

### 4b. Cheap Pre-Filter Router — offline validation (0 API calls, 2026-11-27)

Question: can cheap, label-free signals (PyMuPDF text + PDF metadata + GROBID shape, all computable in seconds) reliably pick the best parser per paper? Script: `scripts/prefilter_router_analysis.py`; signals from `/tmp/pdf_signals.json` (pages, chars, chars_per_page, text_layer_ratio, headings, images, umlaut_ratio) plus `g_divs`/`g_ratio` recomputed from the TEI cache. Winner labels come from the available runs per parser — **caveat: flag sets differ across parser runs** (pymupdf/grobid/marker/docling baselines are plain pre-cache, `grobid_ev`/`marker_ev` are ev+ctaxa, `autoparser_v4`/`minhjson_v4` are ctaxa+v4), so winner labels mix parser and prompt effects.

**Findings.**
1. **Most papers don't need a choice:** 71/100 (DeepSeek) and 72/100 (Qwen) have no strict per-paper winner (per-paper C1 margin ≤ 0.02 across all six parsers).
2. **Long documents are the real Docling case:** strict Minh-Docling wins sit on long papers (Qwen: mean 95–135 pages vs. 92–96 overall). Routing papers with ≥ 25–40 pages to full Docling JSON gives routed corpus C1 **0.6141 vs. 0.5888** on DeepSeek (Δ +2.5, paired bootstrap 95 % CI **[+0.9, +4.2]** — the first router rule whose CI excludes zero) and +1.6 on Qwen (CI includes 0). CV mean: **0.6176 vs. 0.5862** (DeepSeek), **0.5704 vs. 0.5390** (Qwen).
3. **Thresholds are CV-stable:** fold-trains pick chars < 15 000, headings ≥ 1, pages ≥ 25 in 4/5 folds on both models — a good sign against threshold overfitting.
4. **Scan rule confirmed:** no text layer / < 500 chars → Marker (small but consistent gain on both models; the V2BVMBPF case).
5. **Short-clean → PyMuPDF helps DeepSeek (+1.0, CI [+0.1, +1.6]) but is neutral-to-negative on Qwen (−0.05)** — keep optional, provider-specific.

**Caveats.** Routed absolute values are not leaderboard-comparable (mixed prompt flags across parser runs); the long-doc route uses Minh's JSON cache, which for new papers means GPU OCR conversion of only the ~15–25 long papers. Next step: implement as stage 1 of `--auto-parser` (PyMuPDF signal → full Docling JSON for long papers, scan → Marker, then the current GROBID/Marker rules), then a live OFAT run on Dev-100 to confirm the offline replay.

Analyzed all 4 completed parser baselines (`PyMuPDF`, `GROBID`, `Marker`, `Docling`) across all 100 Dev papers on both `deepseek-v4.1-flash-1017` (SAIA) and `hu-reasoning` (HU):
- **Oracle Per-Paper Upper Bound:**
  - SAIA: `C1 = 0.6914 | C1+C2b = 0.5053 | Micro = 0.5025` (strict wins: `grobid 16, pymupdf 10, marker 8, docling 4`)
  - HU: `C1 = 0.6827 | C1+C2b = 0.4787 | Micro = 0.4479` (strict wins: `grobid 16, marker 11, docling 10, pymupdf 10`)
- **Strongest Objective Bucket Signal (zero label leakage, consistent on both models):**
  - When GROBID drops text (`g_ratio < 0.65`, N=9) or finds few sections (`g_divs <= 3`, N=12), **Marker** beats GROBID strongly on per-bucket C1 (`+0.0993` SAIA / `+0.2559` HU on `g_ratio < 0.65`; `+0.0506` SAIA / `+0.1741` HU on `g_divs <= 3`).
  - On structured papers (`g_ratio >= 0.65`, N=91; `g_divs > 10`, N=66), **GROBID** leads on C1+C2b (`0.4733` SAIA, `0.4572` HU).
- **Offline 2-Rule Router (`Marker` if `g_divs <= 3` or `g_ratio < 0.65` else `GROBID`, 12/88 split):**
  - HU: `0.5839 / 0.4317 / 0.4237` (improves C1 over GROBID `0.5706` while keeping Micro/C1+C2b near GROBID).
  - SAIA: `0.5938 / 0.4390 / 0.4149` (slightly below GROBID `0.5957 / 0.4544 / 0.4390` due to Marker's higher FP count on sparse fields hurting corpus-level Macro/Micro-F1).
- **4-Parser Consensus (SAIA only, 3-of-4):** `C1 = 0.5851 | C1+C2b = 0.4611 | Micro = 0.4615`.

### 5. Roadmap status (2026-11-27, see `notes/next_steps_preprocessing.md`)

1. **Phase 1 — Adaptive Parser Router (`--auto-parser`): done** (offline 2-rule router + live `--auto-parser` flag, Dev-100 tested).
2. **Phase 2 — Long-Paper Map-Reduce Summarization:** open (chunked evidence extraction + RAG consolidation for over-budget papers).
3. **Phase 3 — Stepwise Integration of `minhanh_testing` (`Pipeline F`): done** (single blocks rejected, cohesive v4 adopted; Minh repro scored, see 3f).
4. **Phase 4 — Final Cross-Parser / Cross-Model Consensus Ensemble & Full-Set Run:** open (waits for the true redos of 27 Nov, see 3f).
5. **Future hypotheses (updated 2026-11-27):** neighbour-based service rule from Minh's pipeline F (never tested in ours; our `ecosystem_service.term` precision is 0.125);
   level decision folded into one prompt instead of a second call (the second call lost C1 on both models, 3d and 3f); cheap PyMuPDF pre-filter router
   over all five parsers (PyMuPDF/GROBID/Marker/Docling Light/full Docling — agreement vs. oracle
   after the fair rerun); translated German taxa names accepted
   with English source quotes as evidence (ger_name 0.25, 45 papers never right).

**Trained ecosystem_service detectors S1-S4 COMPLETE (1 Dec, `scripts/service_detector_variants.py`, 0 API calls) — over-emission is a threshold problem and S1 fixes it; category OOF reaches stack1's dev level.** Four zero-API variants, PRIMARY signal = 5-fold stratified OOF over the 908 train papers (seed 42; 199 papers have any service; frequent terms = the 17 with >=10-paper support; Dev-100 with its 8 service papers only secondary, 1 paper = +/-0.125 F1). **S1** = paper-level char_wb TF-IDF + per-value balanced LogReg with per-value OOF-tuned thresholds (grobid route = the pipeline's texts): **category OOF macro-F1 0.5168 (micro 0.5281, emission 206 vs 199 gold papers = calibrated), term OOF macro 0.3784 (micro 0.3776)**; best terms: Bestaeubung 0.640, aktive Erholung 0.552, Temperatur/Feuchte 0.531. **S2** = 400-char window LogReg + paper-union: category OOF 0.5168 grobid / 0.5228 firstpages, but no term heads and heavier over-emission (250-309 papers). **S3** = hand-curated CICES stem gazetteer, no ML, min-hit count selected on OOF (h*=6): category 0.3035 / term 0.1864 — word presence is not service-of-study; keep only as an explainable candidate source (Regulierungs recall 0.788). **S4** = multilingual-e5-small paper embeddings (gruenau GPU, plain-transformers mean pooling) + LogReg: category OOF 0.4918 < S1 — embeddings add nothing over char n-grams at this data scale. Route check (one-factor): S1 firstpages 0.5165/0.3725 = S1 grobid 0.5168/0.3784, route barely matters. Dev-100 secondary: S1 cat 0.2353 / term 0.1951 with 19 predicted vs 8 gold papers — the detector reproduces the TRAIN service prior (22% of papers) while the dev subset carries only 8%, so calibrated emission still overshoots there; a prior correction would have to be tuned on train only. **Verdict: KEEP S1 (grobid) as the milestone-2 fusion candidate generator for service.category + service.term — stack1-level on the honest channel at zero API cost (stack1 DEV cat 0.533 / term 0.400 vs S1 OOF 0.517 / 0.378; channels not directly comparable, stack1 has no OOF); DISCARD S2/S4 as standalone; S3 candidates only.** Artifacts: `outputs/service_detectors/<variant>/` (OOF tables, per-paper records, 9-field dev predictions; `best_predictions.jsonl` = S1 grobid) and `outputs/service_detectors/COMPARISON.md`. Notes: 25 papers have no route text at all (empty-text handling, never fire); the grobid_fill job extended coverage 711 -> 862 texts between the first and the restored grobid run — the reported numbers are the restored, self-consistent set; S4/GROBID-era shared-leaderboard updates can crash on foreign malformed run_info files (habitat v3 custom format), the script now tolerates that and keeps its own artifacts complete.
