# BiodiversityExtraction2026-2027 — Compact Story & Field-by-Field Deep Dive

## Part 1: What We Built So Far (Milestone History, Phases 0–3)

1. **Data Inspection (`Train-908`):** Skewed German enums (top-3 habitats ~75%, top-2 biodiversity levels ~70%), mixed EN/DE scientific PDFs (5–400+ pages, some scanned), strict exact-match set F1 per field.
2. **Phase 0 — Classical Baselines (CPU, seconds, 0 LLMs):** `Random (0.101)` → `Majority (0.206)` → `Dictionary (0.344)` & `CRF (0.340)` → `TF-IDF LogReg/kNN/NB/SVM (0.468–0.490)` → `Classical Voting Ensemble (0.5260)`. Fast, but weak on semantic fields (`eco_term`, `biodiversity_level`) and open-vocab taxa names.
3. **Phase 1 — Architecture 1 (Monolithic Zero-Shot):** Whole paper in 1 prompt (`Qwen3.6-27B 0.5754`, `Mistral Large 0.5143`). Fails on long books / signal dilution.
4. **Phase 2 — Architecture 2 (Chunking):**
   - *Sequential (state-fold):* **rejected (`0.1629`)** — early errors cascade across chunks.
   - *Parallel (vote-merge):* `0.4318` → with full term enums (`E1`) jumped to **`0.5593–0.5622`**, but expensive (2–4 calls/paper) and still below Arch 1.
5. **Phase 3 — Architecture 3 → Milestone Pipeline 2 (`llm_rag_sections.py`, `autoparser_ctaxa_v4_biknn`):**
   - **Key sections (`≤ 16k` chars) + kNN few-shots (`k=3`) in 1 single call.**
   - **Parser axis (OFAT):** `Docling Light (0.563)` < `PyMuPDF (0.580)` < `GROBID (0.596)` ≈ `Marker (0.599)` → **`--auto-parser`** (CPU-only GROBID, Marker fallback only on sparse TEI).
   - **Prompt & Retrieval (OFAT):** `--clean-taxa` + cohesive **`--v4-prompt`** (hard enum rules, S1–S5 reasoning, Python 3–60w quote check `≥ 72%`) + **`--bilingual-knn`** (`char_wb` 3–5-gram TF-IDF bridging DE/EN & Latin stems).
   - **Rejected on redo:** `--raw-fulltext` (dropped `0.610 → 0.592` on redo, revealing ±2–3 pt LLM variance), 2nd-call `--level-prompt`.
   - **Milestone Pipeline 2 Result:** `C1 = 0.6102` confirmed base (`0.634–0.647` in local repros; `0.6467` old dev / `0.5311` new dev on Slides 4–5), 1 call/paper, ~45 g CO₂eq.

---

## Part 2: Post-Milestone Improvements & Field-by-Field Deep Dive (Old Dev-100)

### 2.1 `habitat` (C1 Core Field — 6 Fixed German Enum Classes)

#### Data Profile (Old Train-908 vs. Old Dev-100)
- **Structure:** Closed-set multi-label classification over **6 German habitat classes**.
- **Volume:** `Train-908`: avg `1.18` labels/paper (`52` empty, `731` single, `125` multi). `Dev-100`: avg `1.38` labels/paper (`2` empty, `82` single, `16` multi; `138` gold labels).
- **Class Skew (Train-908 / Dev-100):** `Agrar- und Offenland` (`33.1%` / `41.0%`), `Küsten und Küstengewässer` (`28.7%` / `38.0%`), `Binnengewässer und Auen` (`26.9%` / `25.0%`), `Wald` (`13.7%` / `14.0%`), `Boden` (`9.6%` / `13.0%`), `Urbane Räume` (`6.1%` / `7.0%`).
- **Core LLM Failure Mode:** High precision (`0.89–0.91`), low recall (`0.71–0.73`) — LLMs stop at the main habitat and miss secondary habitats in multi-habitat/overview papers.

#### Score Comparison on Old Dev-100

| Approach | Type / Calls | F1 | P | R | TP/FP/FN | What it is |
|---|---|---:|---:|---:|---|---|
| **Milestone P1: Minh F (DS-4.1)** | Full-Doc LLM (1–2) | 0.7903 | 0.891 | 0.710 | 98/12/40 | Minh's full-text Docling GPU-OCR pipeline with DeepSeek v4.1 and train post-rules. |
| **Milestone P2: Lennard Base (DS-4.1)** | Section LLM (1) | 0.8112 | **0.910** | 0.732 | 101/10/37 | Our 1-call CPU-only AutoParser + 16k sections + bilingual kNN + v4 prompt baseline. |
| Milestone P2 on Qwen-27B (stacked) | Section LLM (1) | 0.7721 | 0.784 | 0.761 | 105/29/33 | Same 1-call pipeline on open-weights Qwen3.6-27B plus `--habitat-all` and train rules. |
| New: `118M e5-small` GROBID | Encoder (**0 LLM**) | 0.7619 | 0.770 | 0.754 | 104/31/34 | Small multilingual 118M transformer fine-tuned on Train-908 GROBID windows (12k chars). |
| New: `278M e5-base` GROBID (`hab_v3d`) | Encoder (**0 LLM**) | 0.7863 | 0.831 | 0.746 | 103/21/35 | Mid-size multilingual 278M encoder fine-tuned on Train-908 GROBID windows (stronger precision). |
| New: `278M e5-base` FirstPages | Encoder (**0 LLM**) | 0.7879 | 0.825 | 0.754 | 104/22/34 | Same 278M `e5-base` trained on first ~2 PDF pages (8k chars) for input-route diversity. |
| **New: `110M gbert-base` FirstPages** | Encoder (**0 LLM**) | **0.8201** | 0.814 | **0.826** | 114/26/24 | German-only 110M BERT (different tokenizer & pretraining) — single tiny model beats both LLMs. |
| **New: Phase-8 Cross-Arch V2 Blend** | 4 Enc (**0 LLM**) | **0.8258** | 0.865 | 0.790 | 109/17/29 | Pure probability blend + 5-fold OOF thresholds across all 4 diverse encoders (`3× e5` + `gbert`). |
| **New: Phase-9 OOF-Meta `qfallback`** | 4 Enc+Meta (**0 LLM**) | **0.8205** | 0.830 | 0.812 | 112/23/26 | 4-encoder meta-stacker (TF-IDF/kNN/bibtex) with OCR de-kerning & Marker fallback. |
| **New: DS-4.1 1-Call ∪ `hab_v3d` ptuned** | Hybrid (1 call) | **0.8321** | 0.838 | **0.826** | 114/22/24 | Union of high-precision DeepSeek-4.1 and precision-tuned (+0.05) `e5-base` encoder for missing recall. |

#### Adaptation to the New, Denser Train/Dev/Test Data
- **LLM-only (`P1` / `P2`):** Zero retraining (just swap the kNN index to the new Train-908), but recall drag worsens on denser multi-habitat labels unless prompt density (`--habitat-all` / updated R4 rates) is adjusted.
- **Small Encoders (`e5` + `gbert-base`, 0 LLM calls):** **Adapts cleanly in ~6 min on 1 GPU** — retraining on the new Train-908 automatically recalibrates 5-fold OOF thresholds to the denser prior with zero manual rules and zero overfitting (Train-OOF vs. Dev-100 gap was `-0.017` to `+0.049`).
- **Hybrid (`LLM ∪ precision-tuned encoder`):** Highest ceiling (`0.8321`) and especially well-suited for denser multi-habitat documents.

---

### 2.2 `biodiversity_level` (C1 + C2b Core Field — 7 Fixed German Enum Classes)

#### Data Profile (Old Train-908 vs. Old Dev-100)
- **Structure:** Closed-set multi-label classification over **7 German biodiversity level classes** (hardest C1 enum field).
- **Key contrast to `habitat`:** Unlike `habitat` (which is usually stated explicitly in the title or abstract), `biodiversity_level` values rarely appear verbatim in the text — they must be inferred from what the study actually *measures* (e.g., species richness/counts → `Artenvielfalt`, community turnover/ordination → `Zusammensetzung der Artengemeinschaft`).
- **Volume:** `Train-908`: avg `0.87` labels/paper (`381` empty = `42%`, `326` single, `201` multi). `Dev-100`: avg `0.67` labels/paper (`59` empty = `59%`, `24` single, `17` multi; `67` gold labels).
- **Class Skew (Train-908 / Dev-100):** `Artenvielfalt` (`38.4%` / `21.0%`), `Zusammensetzung der Artengemeinschaft` (`21.6%` / `23.0%`), `Habitatdiversität` (`9.1%` / `10.0%`), `Funktionelle Diversität` (`8.6%` / `2.0%`), `Genetische Diversität` (`4.1%` / `6.0%`), `Strukturelle Diversität` (`3.6%` / `3.0%`), `Phylogenetische Diversität` (`1.3%` / `2.0%`).
- **Core LLM Failure Mode:** Opposite errors between pipelines — **P1** (2nd level call) massively over-predicts (`87 FP`, `P = 0.336`), while **P2** (16k section budget, 1 call) misses levels in long books/later chapters (`41 FN`, `R = 0.388`).

#### Score Comparison on Old Dev-100

| Approach | Type / Calls | F1 | P | R | TP/FP/FN | What it is |
|---|---|---:|---:|---:|---|---|
| **Milestone P1: Minh F (DS-4.1)** | Full-Doc + 2nd Call | 0.4444 | 0.336 | **0.657** | 44/87/23 | Minh's full-text pipeline with a dedicated 2nd LLM call (`level_v1`) — high recall, 87 FPs. |
| **Milestone P2: Lennard Base (DS-4.1)** | Section LLM (1) | 0.4000 | 0.413 | 0.388 | 26/37/41 | Our 1-call 16k-section baseline — cleaner precision, but misses levels in long papers. |
| New: DS-4.1 + `lvlsys2` (1 call) | Section LLM (1) | 0.4306 | 0.403 | 0.463 | 31/46/36 | Adds `bibtex_type` + calibrated level-systematics prompt rule (proven `+8.5` pts on Holdout-50!). |
| New: Qwen-27B + `lvlsys2` (1 call) | Section LLM (1) | 0.4496 | **0.468** | 0.433 | 29/33/38 | Same 1-call `lvlsys2` prompt on open-weights Qwen3.6-27B — beats P1 with highest precision. |
| New: `118M e5-small` FirstPages | Encoder (**0 LLM**) | 0.4063 | 0.312 | 0.582 | 39/86/28 | Small 118M multilingual encoder on first pages — over-predicts (OOF→Dev drop `-8.3` pts). |
| New: `278M e5-base` FirstPages | Encoder (**0 LLM**) | 0.4142 | 0.343 | 0.522 | 35/67/32 | Mid-size 278M `e5-base` on first pages — moderate OOF→Dev drop (`-10.0` pts). |
| New: `278M e5-base` GROBID | Encoder (**0 LLM**) | 0.4253 | 0.346 | 0.552 | 37/70/30 | Same 278M `e5-base` on GROBID body sections (12k chars) — beats firstpages. |
| **New: `110M gbert-base` GROBID** | Encoder (**0 LLM**) | **0.4557** | 0.396 | 0.537 | 36/55/31 | German 110M BERT on GROBID — beats both Milestone LLMs with 0 API calls (OOF→Dev gap only `-3.7` pts). |
| New: Phase-9 OOF-Meta `qfallback` | 4 Enc+Meta (**0 LLM**) | 0.4521 | 0.418 | 0.492 | 33/46/34 | 4-encoder meta-stacker + OCR/Marker fallback — matches/beats both LLMs with 0 API calls. |
| New: Phase-8 DS + Enc Union (`+0.20`) | Hybrid (1 call) | 0.4583 | 0.429 | 0.492 | 33/44/34 | DS `lvlsys2` unioned only with high-confidence encoder predictions (`p >= thr + 0.20`, flat plateau). |
| **New: Phase-9 DS + Megabook-90k + Union** | Hybrid (1 call) | **0.5063** | 0.440 | 0.597 | 40/51/27 | Adds adaptive 90k Head+Mid+Tail context for `>= 250 KB` books (`+21.5` pts on Megabooks!) — first `>0.50`! |

#### Adaptation to the New, Denser Train/Dev/Test Data
- **Biggest winner on denser data — `Megabook-90k HMT` + `lvlsys2`:** Completely parameter-free context expansion (`+21.5` pts on `>= 250 KB` books!) directly fixes P2's recall blind spot on long reports regardless of label density. Note: avoid hard `R2d` (`book/misc → []`), which already hurt on Holdout-50 (`-0.0069`) and would hurt even more on denser labels!
- **Small Encoders (`gbert-base` + `e5`) with conservative union (`margin=+0.20`):** Retraining on the new denser Train-908 takes ~6 min and automatically adapts thresholds; because `e5` level encoders showed a `-8..10` pt OOF→Dev drop on the old sparse dev set (while `gbert-base` only dropped `-3.7`), keeping **high-confidence encoder union** (rather than replacing the LLM) is the safest, lowest-overfitting strategy!

---

### 2.3 `ecosystem_type` (`category` + `term` — 2 C1 Core Fields, Hierarchical!)

#### Data Profile (Old Train-908 vs. Old Dev-100)
- **Structure:** Hierarchical multi-label pairs of **`category`** (5 broad German biotope groups) and **`term`** (41 fine-grained German biotope terms; every term strictly belongs to one parent category).
- **Volume:** `Train-908`: `50.2%` empty (`456/908`), `539` pairs across `27` unique terms. `Dev-100`: `55.0%` empty (`55/100`), `53` pairs across `19` unique terms.
- **Category Distribution (Train-908 / Dev-100):** Top-3 cover `98%`: `I Meere und Küsten` (`179` / `26`), `II Binnengewässer` (`182` / `15`), `III Terrestrische/semiterrestrische` (`168` / `11`); `IV Technische` (`1` / `1`), `VI Weitere` (`9` / `0`).
- **Key Failure Mode & Why Hierarchy Works:**
  1. **Dataset convention quirk:** In the old data, farmland papers (`Agrar- und Offenland` only) almost never get `Äcker und Ackerbrachen` — without the land-only rule (`ectl`), P2 over-fires (`P = 0.53 / 0.47`).
  2. **Long-tail `term` bottleneck:** Small encoders crush `category` (`0.8222` F1, 0 LLM calls!), but cannot predict rare `term` classes with `< 5` training examples — whereas an LLM easily picks the exact `term` once the encoder narrows the choice from 41 terms down to the ~6–12 child terms of the predicted category!

#### Score Comparison on Old Dev-100

| Approach | Type / Calls | Cat F1 (P/R) | Term F1 (P/R) | What it is |
|---|---|---:|---:|---|
| **Milestone P1: Minh F (DS-4.1 + land rule)** | Full-Doc LLM (1–2) | 0.7191 (0.74/0.70) | 0.6200 (0.66/0.58) | Full-text DeepSeek v4.1 plus land-only post-rule dropping farmland false positives. |
| **Milestone P2: Lennard Base (DS-4.1)** | Section LLM (1) | 0.6250 (0.53/0.76) | 0.5512 (0.47/0.66) | 1-call baseline without land-only rule — high recall, but 26 false `term` hits. |
| New: DS-4.1 + `ectl` + `lvlsys2` (1 call) | Section LLM (1) | 0.7292 (0.70/0.76) | 0.6364 (0.61/0.66) | Adds Train-908 land-only rule (`ectl`) + `lvlsys2` in 1 call — beats P1 on both. |
| New: `118M e5-small` GROBID | Encoder (**0 LLM**) | 0.7027 (0.60/0.85) | 0.5170 (0.40/0.72) | Small 118M joint `cat+term` encoder on GROBID — very high category recall (`0.85`). |
| New: `278M e5-base` FirstPages | Encoder (**0 LLM**) | 0.6786 (0.58/0.83) | 0.4783 (0.39/0.62) | 278M `e5-base` trained on first ~2 PDF pages (route diversity). |
| New: `278M e5-base` GROBID | Encoder (**0 LLM**) | 0.7207 (0.62/0.87) | 0.5390 (0.43/0.72) | 278M `e5-base` on GROBID body — strongest single encoder (`0.87` cat recall). |
| New: `110M gbert-base` GROBID | Encoder (**0 LLM**) | 0.5802 (0.45/0.83) | 0.4229 (0.30/0.70) | German 110M BERT — noisy standalone, but adds strong ensemble diversity to `e5`. |
| New: Phase-8 16-Enc V2 Blend | 4 Enc (**0 LLM**) | **0.8132** (0.82/0.80) | 0.6022 (0.70/0.53) | Pure cross-architecture blend (`3× e5 + gbert`) — huge precision jump (`0.82`!). |
| **New: Phase-9 OOF-Meta `qfallback`** | 4 Enc+Meta (**0 LLM**) | **0.8222** (0.84/0.80) | 0.6471 (0.67/0.62) | 4-encoder OOF meta-stacker + OCR/Marker fallback — **all-time `cat` record (0 LLM!)**. |
| **New: Qwen-27B Gated Hier `eco_term`** | Enc + tiny LLM (~0.5 call) | 0.7525 (0.69/0.83) | **0.7273** (0.70/0.75) | Encoder gates positive papers (~51%); tiny Qwen call picks exact child term — **all-time `term` record!** |
| **New: Phase-8/9 DS 3× SC Hier `eco_term`** | Enc + 3× SC (~1.5 tiny) | 0.7647 (0.70/0.85) | **0.7143** (0.68/0.75) | 3-of-3 self-consistency (`temp=0.3`) on DS-4.1 gated drill-down + `qfallback` OCR recovery. |

#### Adaptation to the New, Denser Train/Dev/Test Data
- **Watch out for `ectl` (land-only rule):** `ectl` specifically encodes the old dataset's farmland quirk (*farmland → no `Äcker und Ackerbrachen`*). On the new, denser annotations, we **must verify** whether farmland papers now DO get labelled — if yes, disable `ectl`!
- **Gated Hierarchical `eco_term` (Encoder → Child-Term LLM) — 100% Future-Proof!** Proven out-of-sample on leak-free Holdout-50 (`+4.1` pts DS-4.1, `+3.5` pts Qwen-27B) and zero-overfitting on encoders (Train-OOF→Dev gap was `+0.006` to `+0.087`). Retraining the 4 `eco_type` encoders on the new denser Train-908 (~6 min) automatically updates the category gate to the new density, while the child-term LLM handles **all 41 terms** (including newly frequent ones!).

---

### 2.4 `taxa` (`species_group` [C1+C2b], `scientific_name` [C2b], `german_name` [C2b])

#### Data Profile (Old Train-908 vs. Old Dev-100)
- **Structure:** Hybrid field — **`species_group`** is a closed-set enum (15 German groups, scored in C1 & C2b), while **`scientific_name`** and **`german_name`** are **open-vocabulary free text** (scored via exact set match in C2b).
- **Volume:** `Train-908`: `26.7%` empty (`2,575` entries; top groups: `Gefäßpflanzen`, `Andere Wirbellose`, `Insekten`, `Fische`, `Vögel`). `Dev-100`: `37.0%` empty (`231` entries; `186` non-dash `scientific_name`, `231` `german_name`).
- **Why Open-Vocabulary Names Are Hard (`~0.35` F1):** Both pipelines miss ~70% of exact gold names because database conventions mix taxonomic ranks (e.g., `Fucus spp.` vs. `Fucus serratus, Fucus vesiculosus`, singular vs. plural German names, or `"-"` for broad groups). Small encoders cannot extract unseen species names at all — LLMs dominate here.

#### Score Comparison on Old Dev-100

| Approach | Type / Calls | `spg` F1 | `sci` F1 | `ger` F1 | What it is |
|---|---|---:|---:|---:|---|
| **Milestone P1: Minh F (DS-4.1)** | Full-Doc LLM (1–2) | 0.680 | 0.327 | 0.347 | Full-text DeepSeek v4.1 — strong `spg` recall on long books, lower `sci` precision. |
| **Milestone P2: Lennard Base (DS-4.1)** | Section LLM (1) | 0.664 | 0.355 | 0.335 | 1-call 16k-section baseline with `--clean-taxa` — higher `sci` precision (`0.54`). |
| New: DS-4.1 + `A2b` Taxon-Map (`tgm`) | Section LLM (1) | 0.694 | 0.355 | 0.335 | Deterministically maps known taxa via 100%-pure Train-908 map (proven `+3.0` pts on Holdout-50!). |
| New: Qwen-27B + `lvlsys2` (1 call) | Section LLM (1) | 0.627 | 0.323 | 0.263 | Open-weights Qwen3.6-27B — solid, but weaker than DeepSeek on German taxa names. |
| New: Llama-3.1-8B Monolithic (1 call) | Weak 8B LLM (1) | 0.250 | 0.055 | 0.032 | Monolithic 9-field prompt collapses completely on an 8B model. |
| New: 8B Taxa Specialist + 12-Enc OOF | Enc + tiny 8B (1) | 0.612 | 0.205 | 0.231 | Dedicated tiny 8B taxa call + lexicon hints lifts 8B by `+15..+36` pts across all 3 subfields! |
| New: 0-LLM 16-Enc `qfallback` | 4 Enc (**0 LLM**) | 0.576 | 0.000 | 0.000 | Pure encoders (`V2` reaches `0.619` `spg`), but structurally cannot extract open-vocab names. |
| **New: Phase-9 DS-4.1 (Megabook-90k)** | Hybrid (1 call) | **0.702** | **0.369** | **0.363** | Adds 90k Head+Mid+Tail on `>= 250 KB` books (`+12.7` pts `spg` on books!) + plural norm — **best across all 3 subfields!** |

#### Adaptation to the New, Denser Train/Dev/Test Data
- **LLMs + `Megabook-90k HMT` are essential:** `dev_new` doubles `species_group` density (`1.06 → 2.13/paper`). Full/adaptive long-document coverage (P1 `0.661`, P2+Megabook-90k) directly captures species mentioned in middle/late chapters with zero overfitting.
- **Keep `A2b` (`--taxon-group-map`) & plural norm; keep GBIF off:** `A2b` is 100%-pure biological mapping (proven on Holdout-50), whereas external GBIF fuzzy lookup hurt (`-0.006` `spg` due to fuzzy mismatches on higher-rank taxa like `Crustacea`).

---

### 2.5 `ecosystem_service` (`category` + `term` — C2b Only, Ultra-Sparse!)

#### Data Profile (Old Train-908 vs. Old Dev-100)
- **Structure:** Hierarchical CICES codes (`3` broad categories, `67` fine-grained terms).
- **Extreme Sparsity:** `Train-908`: `78.1%` empty (`199/908` papers have any service). `Dev-100`: **`92.0%` empty** — only **8 papers** have services (`7` Regulierungs-, `1` Versorgungsleistungen)! On Dev-100, a single paper moves F1 by `±0.125`, so **5-fold Train-908 OOF is the only reliable calibration signal**.
- **Core Failure Mode:** DeepSeek-4.1 massively over-predicts services mentioned only in background/motivation (`P = 0.22`, `R = 0.75`), while Qwen3.6-27B is naturally much more conservative and accurate (`0.625 / 0.471`).

#### Score Comparison on Old Dev-100

| Approach | Type / Calls | Cat F1 | Term F1 | What it is |
|---|---|---:|---:|---|
| **Milestone P1: Minh F (DS-4.1)** | Full-Doc + Neighbour Rule | 0.522 | 0.400 | DeepSeek v4.1 + 0-of-3 train neighbour service drop rule (`P = 0.40 / R = 0.75`). |
| **Milestone P2: Lennard Base (DS-4.1)** | Section LLM (1) | 0.316 | 0.186 | Unfiltered DeepSeek v4.1 (`P = 0.22 / R = 0.75`, 29 predicted vs. 8 gold papers). |
| New: `S1` TF-IDF Service Detector | Classical (**0 LLM**) | 0.235 | 0.195 | Train-908 `char_wb` TF-IDF + LogReg (`OOF F1 = 0.517 / 0.378`; reproduces 22% train prior on 8% dev). |
| New: `278M e5-base` Service Encoder | Encoder (**0 LLM**) | 0.189 | 0.068 | **Rejected** — fine-tuned encoder over-fires heavily on 78%-empty class. |
| New: DS-4.1 Binary LLM Verifier | 2nd LLM Call (~24 calls) | 0.333 | 0.182 | **Rejected** — binary LLM verifier over-rejects (`Recall 0.75 → 0.25`). |
| **New: Phase-9 DS-4.1 (OOF Service Gate)** | LLM + OOF Gate (**0 extra**) | **0.375** | **0.353** | 5-fold Train-908 OOF binary `has_service` gate (`OOF F1 = 0.675`, `thr = 0.53`, 0% dev leakage) — `+16.7` pts `term`! |
| **New: Qwen-27B / Phase-9 2-Provider** | Qwen-27B Services | **0.625** | **0.471** | Qwen3.6-27B's conservative service extraction — **all-time record (`+10.3 / +7.1` pts over Minh F!)**. |

#### Adaptation to the New, Denser Train/Dev/Test Data
- **Note:** `dev_new.jsonl` only re-annotated C1 fields (C2b services remain identical in `dev_merged.jsonl`).
- **Best Single-Provider Strategy:** Keep our **0-call 5-fold Train-908 OOF `has_service` Gate** (`OOF F1 = 0.675`, automatically re-calibrates if Train service density ever changes) — never use a binary LLM rejector!
- **Best 2-Provider Test-500 Slot:** Pair **Phase-9 DS-4.1** with **Qwen-27B Services** (`C1+C2b = 0.5926` on old Dev, **`0.5144`** on `dev_merged` — #1 on both!).

---

## Part 3: Planned Future Ideas & Dual Research Track (After Midterm)

1. **Track A — Maximum Quality on New Denser Labels (`Test-500`):**
   - Drop `ectl` (costs `-4.01` C1 on `dev_new.jsonl`), keep `lvlsys2` (`+8.5` pts `lvl`), `Megabook-90k HMT` (`+5.6` pts `lvl`, `+12.7` pts `spg` on books), and `DS-4.1 ∪ hab_v3d` (`habitat = 0.750` on `dev_new`).
   - Re-calibrate / retrain the 16 small encoders on denser training annotations (if released) or adjust prompt/recall targets for the 2×–4.5× higher label density.
2. **Track B — Pushing 100% Local / Low-Carbon Extraction (Zero Cloud APIs!):**
   - **Closed-set fields (`habitat`, `eco_cat`, `biodiversity_level`):** Already solved locally by `110M–278M` cross-architecture encoders (`e5` + `gbert-base`, `0` API calls).
   - **Full-text Taxa Extraction locally (`NEW IDEA`):** Combine **`gnfinder`** (`~30 MB`, 2s CPU for 100 PDFs, Global Names Finder) or **`GLiNER-multilingual` (`278M`, ~1.1 GB, DE+EN+Latin zero-shot NER)** / **`SciBERT` (`110M`)** to extract all species & German common names from the full text, paired with a small local relevance filter (tiny encoder or local 8B model via Ollama) to separate *studied* taxa from background mentions.

---

### 2.6 `biodiversity_variable` (C2b Free-Text Field — Scored Separately via BERTScore!)

#### Data Profile (Old Train-908 vs. Old Dev-100)
- **Structure:** The **only true free-text field** in Shared Task C2b (evaluated separately via best-match **BERTScore**, not exact-match F1).
- **Volume:** `Train-908`: `38.7%` empty (`995` entries, `98` unique strings). `Dev-100`: `60.0%` empty (`68` entries, `13` unique strings).
- **Extreme Head Concentration (Train-908 / Dev-100):** Just **3 terms cover 70%–75% of all labels!**
  - `Abundanz`: `322` / `25`
  - `Artenzahl`: `230` / `14`
  - `Biomasse`: `145` / `12`
  - Long tail: `verschiedene Biodiversitätsmaße/facetten`, `Populationen`, `Shannon` / `Jaccard` / `Simpson` / `Bray-Curtis` indices.

#### Current Pipeline Status & Easy Win for Final Submission
- **Milestone P1 (Minh F):** Emits `biodiversity_variable` on **`60/100` papers (`96` variables)** using top-50 vocabulary guidance in her prompt.
- **Milestone P2 & Phase-9 DS-4.1:** Currently emit **`0/100` (`[]`)**, because our `v4` prompt focused strictly on the 9 exact-match C1+C2b fields.
- **Easy High-Leverage Fix for Final `Test-500`:** Re-enable `biodiversity_variable` inside the main LLM prompt (with the top-10 vocabulary hint `Abundanz, Artenzahl, Biomasse, ...`) **AND/OR** train a tiny `110M–278M` encoder on the top ~10 variables for our 100%-local Track B — virtually free on C1, huge win on the separate C2b BERTScore leaderboard!
