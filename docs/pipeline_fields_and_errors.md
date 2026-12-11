# Pipeline Reference: Every Field, Its Errors, the Exact Prompt, and Our Procedure

This document is the **single reference for our best pipeline**. It answers, in one place:

1. What exactly our procedure does (every phase, in order).
2. What exactly we ask the model (the full prompt, rule by rule).
3. What each of the 9 scored fields means (enum values, conventions).
4. How often each field fails, and why (error census of the flagship on Dev-100).

Other docs own other things: `docs/experiment_matrix.md` owns all run scores,
`docs/experiment_log.md` owns the lab notebook with deltas,
`docs/dev_100_paper_audit_table.md` owns gold-data problems per paper,
`docs/REPRODUCE.md` owns how to re-run the flagships. This doc links to them and does not repeat scores.

**Base for all numbers here:** Phase-9 flagship (DeepSeek-4.1 recipe) on the fixed
Dev-100 split. Scores: **C1 0.7013 / C1+C2b 0.5518 / Micro 0.5533**. The best
*submitted* composite is g10_9 (C1 0.7090 / C2b 0.5855 / Micro 0.5603) = flagship
+ breadth-gate + rank-aware names + Qwen services + "-" convention.

---

## 1. The task in one paragraph

For each PDF we predict a JSON record with 9 scored fields (Task C1 core + Subtask
C2b biodiversity). All categorical fields use **official German enum strings** and
are scored by exact set match per field; free-text fields (scientific name, German
name) are also exact-match. Corpus score = macro-F1 over the 9 fields (that is C1;
C2b adds the biodiversity fields again with BERTScore-style credit; micro-F1 pools
all labels). Dev-100 is our benchmark; the 908 train records are the only training
signal; the ~800 extra dev records are validation references only (never training).

---

## 2. Our exact procedure (phases in order)

| Phase | What happens | Compute |
|---|---|---|
| **I. Parse (AutoParser router)** | For each PDF: try **GROBID** (structure-aware academic PDF parser, TEI XML, ~1 s/paper). If text-quality signals look bad (scans, weird TEI), fall back to **Marker** (layout-to-Markdown converter, ~14 s/paper CPU). Result: sectioned plain text. ~88 % GROBID / ~12 % Marker. Caches live in the data repo (`data/parsed_text/`), never re-converted locally. | CPU only |
| **II. Retrieve (RAG few-shots)** | Bilingual char-n-gram **TF-IDF** (word-frequency vectors) **kNN** (nearest-neighbour search) over the 908 train gold records picks the **3 most textually similar train papers**. Their titles + full gold records go into the prompt as "How the database labelled similar documents". | CPU, ms |
| **III. One LLM call** | The v4 prompt (section 3 below) = task + field lists + hard rules R1–R8 (+R13v2) + reasoning steps S1–S5 + the 3 few-shots + **the first ~16,000 chars of sectioned text**. One call per paper, temperature 0. Providers: SAIA DeepSeek-4.1 (`saia / deepseek-v4.1-flash-1017`) and HU Qwen3.6-27B (`hu / hu-reasoning`). | 1 API call/paper |
| **IVa. Megabook handling** | 23 very large documents (>250 KB text) get a 90,000-char head-tail-middle window instead of 16k. | prompt only |
| **IVb. 16-encoder quality fallback (`qfallback`)** | 16 small encoders (12× multilingual-e5, 4× gbert-base, self-trained, 5-fold train-OOF) score every field from text alone. If the LLM answer fails the quality gate (e.g. invalid enum, broken JSON), the stacker's OOF-LogReg labels replace that field. | CPU |
| **IVc. OOF service gate** | A train-learned LogReg gate (threshold 0.53 from train-OOF) deletes ecosystem_service predictions on papers where the stacker says "this paper has no service". Services are the noisiest field (only ~22 % of train papers have any). | CPU |
| **IVd. 3× self-consistency `eco_term`** | The ecosystem_type term is re-asked 3× with sampling; majority vote wins. | +2 calls on some papers |
| **IVe. Verbatim-quote check + JSON repair** | Every label must carry a 3–60-word verbatim quote from the text; labels with dead quotes are dropped. Malformed JSON is repaired field by field. Enum values are mapped back if the model paraphrased. | CPU |
| **V. Composite (g10_9)** | Flagship ∪ breadth-gate recall labels (a train-gold-learned gate switches recall mode on suspected breadth papers) ∪ rank-aware name normalization ∪ Qwen services donor (entry-level, only where new) ∪ "-" dash convention for collective taxa entries. | CPU |

Per-provider OFAT discipline: every isolated change is measured on **both**
DeepSeek-4.1 and Qwen3.6-27B against its own baseline (DS 0.6102 / QW 0.6163 for
the 1-call recipe), and adopted **per provider only** if C1 improves beyond noise
(±2–3 points) without regressions.

---

## 3. The exact prompt

### 3.1 System prompt (verbatim)

```
You are an ecologist who annotates scientific studies for a German literature database on biodiversity.
You extract what THIS document is mainly about, and you prove every answer with an exact quote from the text you are given.
```

### 3.2 User prompt skeleton (verbatim order)

1. `## Task` — read the text (title + bibtex_type shown), fill the record, reasoning first.
2. `## Fields` — the 5 field blocks with full enum lists (see section 4 for each field's exact lines).
3. *(optional rule blocks: habitat appendix, negative examples, doc-type note)*
4. `## Hard rules` — R1…R20 (section 3.3).
5. `## Reasoning steps` — S1…S5, written into `"reasoning"`, max 120 words.
6. `## Output structure` — the JSON template.
7. `## How the database labelled similar documents (training examples)` — the 3 kNN few-shots (title, bibtex_type, full gold record in compact v4 style).
8. `## Text` — `<<<` + ~16,000 chars of sectioned document text + `>>>`.

### 3.3 All rules, verbatim

Always on (R1–R8, R13v2 in the flagship):

<details>
<summary>R1–R8 + R13v2 (click to open)</summary>

- **R1** `Allowed values only: copy values character by character.`
- **R2** `No label without evidence: every label needs a verbatim "quote" (3 to 60 words from the text below, no "...").`
- **R3** `Main subject only: label what THIS document is mainly about (studies, reviews, reports, policy papers, books). Ignore single examples, background, or citations of other work.`
- **R4 (default)** `Empirical rates: habitat ~94% (usually 1), taxa ~73%, biodiversity_level ~58%, ecosystem_type ~50% (usually <=1 pair), ecosystem_service ~22%. Empty is valid except usually habitat.`
  **R4 (--habitat-all, adopted for Qwen)** `Empirical rates: taxa ~73%, biodiversity_level ~58%, ecosystem_type ~50% (usually <=1 pair), ecosystem_service ~22%. Empty is valid except habitat (~94%). For habitat: list EVERY habitat the study covers - breadth studies legitimately span 3-6 of the six values; do not stop at the first match. R3 (main subject) still applies.`
- **R5** `No world knowledge about locations/methods not in text (except R7 taxa names, and habitat may be derived from described environment).`
- **R6** `Consistency: ecosystem_type term must match its category.`
- **R7** `Taxa names: scientific names WITHOUT author/year ('Fagus sylvatica', not 'Fagus sylvatica L.'); genus only -> 'Genus spp.'; German names capitalized ('Rot-Buche'); at most 10 taxa entries (if more, give higher group).`
- **R8** `Answer with ONE JSON object only.`
- **R13 v2 (--level-systematics-v2, ON in flagship)** `Biodiversity_level systematics: label biodiversity_level ONLY when THIS document examines or analyzes concrete biodiversity patterns or metrics (species richness/lists, abundance, biomass, diversity indices, community shifts, habitat state, genetic/structural variation) — leave [] for chronicles, field guides, brochures, species profiles, or general books/overviews without biodiversity analysis (book/misc/incollection rarely carry levels). Artenvielfalt (species richness, Artenzahl, diversity indices, species lists/gains/losses) and Zusammensetzung der Artengemeinschaft (community composition, abundance/biomass comparisons across sites/treatments/time, dissimilarity) frequently CO-OCCUR — label BOTH whenever both species richness/counts and community/abundance shifts are examined. Include Habitatdiversität when the study examines the state, decline, heterogeneity, mosaic, or conservation of habitats/biotopes (e.g. wetlands, floodplains, field margins, landscapes), even without a numeric diversity index.`

</details>

Flag-gated OFAT rules (each one run against its baseline, verdict recorded):

<details>
<summary>R9–R20 + reasoning steps + output structure (click to open)</summary>

- **R9 (--service-sharpen)** `Ecosystem_service: label a service ONLY when THIS study itself examines, measures or quantifies it. Mentions in the background, motivation or outlook are NOT services. Most papers have no service entry at all (about 8% of gold documents).` — ON in the Qwen recipe.
- **R10 (--habitat-per-label)** `Habitat verdicts: the default per value is NO. YES requires a verbatim quote (3-60 words) showing the habitat as part of what THIS document studied - not a passing mention, not a citation of other work. Check every value individually even after a NO; breadth studies legitimately reach 3-6 YES.` — rejected (below).
- **R11 (--index-enums)** answer enums by integer index instead of string — rejected.
- **R12 (--taxa-group-rules)** `"Andere Pflanzen"` for non-vascular plants/mosses/lichens/algae, `"Andere"` for fungi/bacteria/plankton/broad collectives — rejected as prompt rule.
- **R14 (--eco-type-systematics)** label ecosystem_type only for a concrete biotope type; pure soil studies ~97 % empty; inland waters → category II.
- **R15 (--level-composition-rule)** `Composition rule: emit "Zusammensetzung der Artengemeinschaft" ONLY when the paper shows abundance- or community-comparison data (community composition, assemblages, abundance/biomass comparisons across sites, treatments or time, species-by-site tables). General biodiversity statements, diversity goals, or a list of species without comparison are NOT enough - in that case use Artenvielfalt only, or no level at all.` — never executed yet (runs armed for 01:30 UTC Dec 12).
- **R16 (--floodplain-rule)** floodplain (Auen/Auenwald) studies are annotated as category `II Biotoptypengruppen der Binnengewässer` / `Fließende Gewässer`, never as forest — never executed yet.
- **R17 (--habitat-appendix)** the database annotates EVERY habitat the document covers; explicit mention in intro/study-area/methods is sufficient — **rejected** (recall +0.15 but precision collapse).
- **R18 (--volume-calibration)** `Volume calibration (empirical database rates PER PAPER): biodiversity_level: usually 0 or 1 value, rarely 2+ ... ecosystem_type: usually 0 or 1 pair. taxa: when studied, list 2-5 SPECIFIC names - the database records concrete species/genus names, NOT group abstractions ... habitat: all mentioned habitats, typically 1.` — Qwen: neutral (not adopted); DS run pending.
- **R19 (--taxa-verbatim-first)** concrete names only; never abstract a species list into 'Plantae'/'Aves'; `collective_term: true` for genuine collectives — **rejected** on both providers (name F1 collapsed).
- **R20 (--negative-few-shots)** names the convention shown by the negative-example block; empty is a valid, frequent answer for level (~42 %) and services (~78 %) — C1 neutral/negative, C2b +2.5–3.0 (tiny field, dev-optimistic; not adopted).
- **Reasoning steps (always):** `S1 Study system -> habitat, ecosystem_type` / `S2 Organisms -> taxa` (with R19: split into S2a verbatim name inventory + S2b selection) / `S3 Measurements -> biodiversity_level` / `S4 Services -> ecosystem_service` / `S5 Self-check: verify allowed list, exact quote, main subject (R3); drop failures.`
- **Output structure (always):** one JSON object `{"reasoning": "...", "labels": [{"field": "habitat", "value": ..., "quote": ...}, {"field": "ecosystem_type", "category": ..., "term": ..., "quote": ...}, {"field": "biodiversity_level", ...}, {"field": "taxa", "species_group": ..., "scientific_name": ..., "german_name": ..., "collective_term": false, "quote": ...}, {"field": "ecosystem_service", "category": ..., "term": ..., "quote": ...}]}`.
- Optional `--level-fold` adds a per-level decision guide block (Artenvielfalt ~2/3 of labelled docs, Zusammensetzung ~1/3, Habitatdiversität ~1/6, Funktionelle ~1/6, Genetisch/Strukturell ~1/15, Phylogenetisch rare; ~4/10 documents get NO level; doubtful cases only with a concrete measurement).

</details>

---

## 4. The nine fields: enums, prompt lines, performance, and every error

Error census = **720 individual wrong labels (312 FP + 408 FN)** of the flagship on
Dev-100. Full per-error list with paper IDs: `outputs/all_label_errors.csv`
(gitignored, regenerate with the same-name script). Reason-class definitions live in
that script; summary in `docs/experiment_log.md`. **Names carry 62 % of the error
volume; C1 fields only 251.** Roughly ⅓–½ of all errors sit on audit-flagged
(unwinnable or convention-driven) gold papers.

Per-field verdict legend: **adopted** = in the current best composite; **rejected** =
measured, did not help, documented; **open** = queued or running.

### 4.1 habitat — F1 0.821 (P 0.830 / R 0.812) — calibrated ✓

- Enum (6): `Agrar- und Offenland`, `Binnengewässer und Auen`, `Boden`, `Küsten und Küstengewässer`, `Urbane Räume`, `Wald`.
- Prompt line: `1. habitat (choose 0..n): [all six values]` + R4 default ("usually 1") + R3.
- Conventions: ~94 % of gold papers have exactly 1 habitat; breadth studies legitimately list up to 6; gold sometimes annotates any *mentioned* habitat (database convention), our R3 says main-subject only.
- Errors (49: 23 FP / 26 FN): 19 extra_label_beyond_gold, 17 breadth_underemission, 8 missed_evidence, 4 over_emission_on_empty_field, 1 low_text. Only 5/26 habitat FNs have evidence solely beyond the 16k budget — it is a **convention conflict (R3 vs database breadth), not a context problem**.
- Tried: `--habitat-all` **adopted for Qwen** (DS: worse); `--habitat-per-label` (R10) rejected; `--habitat-appendix` (R17) **rejected** (P 0.91→0.705, FP 10→51); **breadth-gate adopted** (habitat 0.821→0.828 in g10_9, level +0.031 — the systematic recall fix).
- Open: R16 floodplain (eco_type side-effect) runs 01:30 UTC Dec 12.

### 4.2 biodiversity_level — F1 0.506 (P 0.440 / R 0.597) — over-emits +36 %

- Enum (7): `Artenvielfalt`, `Funktionelle Diversität`, `Genetische Diversität`, `Habitatdiversität`, `Phylogenetische Diversität`, `Strukturelle Diversität`, `Zusammensetzung der Artengemeinschaft`.
- Prompt line: `3. biodiversity_level (choose 0..n): [all seven values]` + R13v2 + S3.
- Conventions: ~58 % of papers have any level; Artenvielfalt + Zusammensetzung frequently co-occur in gold; "Zusammensetzung" is our biggest FP motor (24 FP vs 17 TP in the failure analysis).
- Errors (78: 51 FP / 27 FN): 31 extra_label_beyond_gold, 20 over_emission_on_empty_field, 17 missed_level_evidence, 10 breadth_underemission. We emit 91 level labels where gold has 67 (**+36 %** volume) — concentrated on mid-size docs (20–100k chars).
- Tried: R13v2 **adopted**; `--level-fold` rejected; level-threshold pruning from stacker scores rejected; keyword promotion of rare levels rejected; calibrated level-swap rejected. **Breadth-gate helps level most** (0.506→0.537 in g10_9).
- Open: **R15 composition rule** (the direct FP attack) runs 01:30 UTC Dec 12 — first execution ever.

### 4.3 ecosystem_type.category — F1 0.765 (P 0.696 / R 0.848)

- Enum (6): `I Biotoptypengruppen der Meere und Küsten`, `II … der Binnengewässer`, `III Terrestrische … des Binnenlandes`, `IV Technische Biotoptypengruppen`, `V … in den Alpen`, `VI Weitere`.
- Prompt line: `2. ecosystem_type (choose 0..n pairs of category and term; term must belong to its category)` + category→term menu + R6 + S1.
- Errors (24: 17 FP / 7 FN): 15 over_emission_on_empty_field, 6 missed_evidence, 2 extra_label. We emit 56 category pairs where gold has 46 (+22 %).
- Tried: eco-type systematics (R14) + land rule (`ectl`) **adopted** (Qwen); hierarchical `eco_term` drill-down **adopted**; `--eco-term-menu` rejected.
- Open: R16 floodplain would move Auen studies to category II (audit-evidenced convention).

### 4.4 ecosystem_type.term — F1 0.713 (P 0.661 / R 0.774)

- Enum: ~67 official German term strings locked to their category (e.g. `Fließende Gewässer` only in II).
- Errors (33: 21 FP / 12 FN): 11 over_emission_on_empty_field, 10 missed_evidence, 10 extra_label. Volume +17 %.
- Tried: 3× self-consistency on term **adopted** (flagship component); term menu rejected.

### 4.5 taxa.species_group — F1 0.702 (P 0.664 / R 0.745) — over-emits +12 %

- Enum (16): `Amphibien und Reptilien`, `Andere`, `Andere Pflanzen`, `Andere Wirbellose`, `Archaeen`, `Bakterien`, `Fische`, `Flechten`, `Gefäßpflanzen`, `Insekten`, `Moose`, `Pilze`, `Protisten`, `Protozoen`, `Säugetiere`, `Vögel`.
- Prompt line: `4. taxa (0..n entries): species_group (choose 1): [16 values]; plus scientific_name and german_name (rule R7)` + S2.
- Errors (67: 40 FP / 27 FN): 21 over_emission_on_empty_field, 19 extra_label, 16 breadth_underemission, 11 missed_evidence.
- Tried: R12 group rules rejected as prompt rule (works better in post-processing); `-` dash convention **adopted** (collective entries → `scientific_name: "-"`).

### 4.6 taxa.scientific_name — F1 0.369 (P 0.480 / R 0.299) — under-emits −38 %

- Free text. Conventions: no author/year suffix (gold keeps it inconsistently — 13 author-epithet errors), genus-only → `Genus spp.`, **`-` for collective entries** (11 gold-placeholder-dash errors), comma-joined multi-names in gold (6 errors), max 10 entries then higher group (R7).
- Errors (**202: 64 FP / 138 FN — the biggest field**): 109 breadth_underemission (69 % are "abstraction instead of list": we write `Plantae`, gold lists 16 species), 41 extra_label, 18 over_emission_on_empty, 14 missed_evidence, 11 gold_placeholder_dash, 4 author_epithet, 3 genus_vs_species, 2 rank/form.
- Tried: rank-aware e5 normalization **adopted** (in g10_9); **R19 verbatim-first REJECTED on both providers** (DS sci F1 0.355→0.242, QW 0.327→0.207) — the reasoning-step variant made names *worse*; dash convention **adopted** (+C2b).

### 4.7 taxa.german_name — F1 0.363 (P 0.452 / R 0.303) — under-emits −33 %

- Free text, capitalized German common names (`Rot-Buche`); 93 % of gold taxa entries carry sci+german pairs; German-only collective entries valid (`Wildbestäuber`).
- Errors (**246: 85 FP / 161 FN — the largest error count of any field**): 135 breadth_underemission, 60 extra_label, 20 over_emission, 15 missed_evidence, 9 author_epithet, 6 comma_joined, 1 genus_vs_species.
- Tried: `--german-pairing-names` rejected; BERTScore evaluation implemented for the organizer metric question (mean 0.8457 for Minh-DS); rank-aware normalization **adopted**.

### 4.8 ecosystem_service.category — F1 0.375 (P 0.375 / R 0.375)

- Enum (3): `Kulturelle Leistungen`, `Regulierungs- und Erhaltungsleistungen`, `Versorgungsleistungen`.
- Prompt line: `5. ecosystem_service (choose 0..n pairs; term is optional)` + CICES term menu + S4.
- Conventions: only ~22 % of train papers have any service (~8 % of dev gold); the OOF service gate (thr 0.53) deletes predictions on no-service papers.
- Errors (10: 5 FP / 5 FN): 5 over_emission_on_empty_field, 5 tiny_field_miss. Only 8 gold papers in Dev-100 — every single error moves F1 by ~0.04; treat all verdicts here as dev-optimistic.
- Tried: `--service-gate` + R9 sharpening **adopted**; Qwen negfs run raised services C2b (+0.03) — possible donor for the composite, untested.

### 4.9 ecosystem_service.term — F1 0.353 (P 0.333 / R 0.375)

- Enum: 67 CICES term strings (e.g. `1.1.1.1 Kultivierte Landpflanzen …`), term optional when category set.
- Errors (11: 6 FP / 5 FN): 5 over_emission, 5 tiny_field_miss, 1 extra_label.
- Same verdicts as 4.8.

---

## 5. What is left to optimize (queue at 2026-12-11)

| Idea | Status | Expected |
|---|---|---|
| R15 level-composition rule (both providers) | armed, 01:30 UTC Dec 12 | level FP attack, +0.5–1 C1 if it works (level rules failed 3× before) |
| R16 floodplain rule (both providers) | armed, same night | +0.2–0.5 C1 (audit-evidenced convention) |
| R18 volume-calibration on DS | self-resuming after SAIA 429 (~23:20 UTC Dec 11) | Qwen was neutral → probably reject |
| #2 Role-aware section budget | not started | better 16k distribution, the untested gap between uniform-16k and "more context" (which failed) |
| #5 Label-level DS↔Qwen arbiter (~30 calls) | not started — the last structural shot | resolves the ~20–40 papers where providers disagree |
| Near-duplicate copy (cosine > 0.95 → copy train gold) | not started | lottery |
| Qwen-negfs services donor in the composite | not started | +C2b, tiny field, dev-optimistic |
| Already rejected (do not re-propose): verbatim-first names (R19), habitat evidence appendix (R17), index decoding, per-label habitat verdicts (R10), self-consistency substitution into flagship, whole-record unions, fine-tuning at 908 examples, journal/year priors, level-threshold pruning |
