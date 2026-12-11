# Pipeline Reference: Every Field, Its Errors, the Exact Prompt, and Our Procedure

This document is the **single reference for our best pipeline**. It answers, in one place:

1. What exactly our procedure does (every phase, in order).
2. What exactly we ask the model (the full prompt, rule by rule).
3. What each of the 9 scored fields means (enum values, conventions).
4. How often each field fails, and why (error census of the flagship on Dev-100).
5. What two external analyses proposed, what was already tested, what we measured
   today with zero API calls, and what is queued now (section 5).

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

For each PDF we predict a JSON record with 9 scored fields. All categorical fields use
**official German enum strings**. Every field is scored by exact set match (the two
free-text name fields too).

- **C1 = macro-F1 over 5 core fields**: habitat, biodiversity_level,
  ecosystem_type category, ecosystem_type term, taxa.species_group. **This is the
  leaderboard metric.**
- **C1+C2b = macro-F1 over all 9 fields.** Micro-F1 pools all labels.
- The two name fields and the two service fields count for C2b only. So 469 of our
  720 errors are invisible to the leaderboard metric. Only 251 count for C1.

Dev-100 is our benchmark; the 908 train records are the only training signal; the
~800 extra dev records are validation references only (never training).

---

## 2. Our exact procedure (phases in order)

| Phase | What happens | Compute |
|---|---|---|
| **I. Parse (AutoParser router)** | For each PDF: try **GROBID** (structure-aware academic PDF parser, TEI XML, ~1 s/paper). If text-quality signals look bad (scans, weird TEI), fall back to **Marker** (layout-to-Markdown converter, ~14 s/paper CPU). Result: sectioned plain text. ~88 % GROBID / ~12 % Marker. Caches live in the data repo (`data/parsed_text/`), never re-converted locally. | CPU only |
| **II. Retrieve (RAG few-shots)** | Bilingual char-n-gram **TF-IDF** (word-frequency vectors) **kNN** (nearest-neighbour search) over the 908 train gold records picks the **3 most textually similar train papers**. Their titles + full gold records go into the prompt as "How the database labelled similar documents". Note: the train side of this index has been TITLE-only so far (section 5.2). | CPU, ms |
| **III. One LLM call** | The v4 prompt (section 3 below) = task + field lists + hard rules R1–R8 (+R13v2) + reasoning steps S1–S5 + the 3 few-shots + **the first ~16,000 chars of sectioned text**. One call per paper, temperature 0. Providers: SAIA DeepSeek-4.1 (`saia / deepseek-v4.1-flash-1017`) and HU Qwen3.6-27B (`hu / hu-reasoning`). | 1 API call/paper |
| **IVa. Megabook handling** | 23 very large documents (>250 KB text) get a 90,000-char head-tail-middle window instead of 16k. | prompt only |
| **IVb. Encoder-stack post-processing (phases 7–9)** | 16 small encoders (12× multilingual-e5, 4× gbert-base, self-trained, 5-fold train-OOF) score every field from text alone. Together they are called "the stacker". Their labels are merged into the LLM answer. As implemented in `scripts/phase9_generalizable_assembly.py`: **habitat is always the stacker's habitat**; biodiversity_level keeps the LLM labels and adds stacker labels with a score ≥ min(0.95, threshold + 0.20); ecosystem_type takes the stacker's pairs only where the LLM pairs are empty. Phases 7 and 8 before it replace habitat and ecosystem type with a 12-encoder stacker and re-ask the ecosystem term 3× (majority vote). On Dev the plain LLM call scores C1 0.6192 and the finished flagship 0.7013 (section 5.9). | CPU |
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
- **R13 v3 (--level-systematics-v3)** = R13 v2 with ONE sentence replaced: `Artenvielfalt = species richness, Artenzahl, diversity indices, species lists/gains/losses. Zusammensetzung der Artengemeinschaft = ONLY if the study compares abundance, biomass or community composition across sites, treatments or time. The two are independent: label each only on its own evidence.` — queued (R21).
- **R7b (--taxa-rank-convention)** `Taxa rank: the database records each taxon AT THE RANK THE DOCUMENT USES. Species binomials, genus names ('Quercus spp.' or 'Quercus' as written) and higher taxa ('Copepoda', 'Angiospermae', 'Aves') are all valid scientific_name values. Community, plankton, benthos and vegetation studies legitimately list many higher taxa: list every taxon the study examines at the rank the text names it.` — queued (R21). This is the opposite of the rejected R19.
- **R2b (--shared-taxa-quote)** `Several taxa entries may share ONE quote when that quote is a species list, table row or sentence naming them together.` — queued (R21).
- **S5 per field (--field-specific-selfcheck)** `Self-check, per field: for biodiversity_level, ecosystem_type and ecosystem_service drop every label without a clear verbatim quote or without main-subject evidence (R3); for taxa, re-scan the text for named organisms and check that no studied taxon was omitted.` — queued (R21).
- **Final check (--rules-after-text)**: after the document text, five lines repeat R1, R2, R3, "empty is valid" (R4) and R8. It adds no new instruction. Queued (R21).
- **Neighbour statistics (--neighbor-stats)**: one line under the few-shot header, for example `The 3 similar documents have 14 / 9 / 17 taxa entries, 1 / 0 / 2 biodiversity_level values, ...`. Queued (R21).
- **`--knn-real-text`** is not a prompt rule. It changes which 3 training papers the few-shots come from (section 6).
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

### 4.6 taxa.scientific_name

- Free text. Conventions: no author/year suffix (gold keeps it inconsistently: 13 author-epithet errors), genus-only → `Genus spp.`, **`-` for collective entries** (11 gold-placeholder-dash errors), comma-joined multi-names in gold (6 errors). R7 says "at most 10 entries, if more, give higher group". That cap is never reached: our maximum is 9 names (section 5.1).
- Gold records taxa at very different ranks: species lists, genera (`Quercus spp.`) and higher taxa (`Copepoda`, `Annelida` in community lists). R7 names only binomials and `Genus spp.` as scientific names.
- Errors (**202: 64 FP / 138 FN — the biggest field**): 109 breadth_underemission, 41 extra_label, 18 over_emission_on_empty, 14 missed_evidence, 11 gold_placeholder_dash, 4 author_epithet, 3 genus_vs_species, 2 rank/form.
- Measured position of the 127 missed names: **52 were inside the prompt text**, 31 only beyond the 16k budget, 44 are not in the parsed text. Split by paper: 87 on 18 papers where we list too few names, 28 on 7 papers with a group word, 12 wrong names.
- Tried: rank-aware e5 normalization **adopted** (in g10_9); **R19 verbatim-first REJECTED on both providers** (DS sci F1 0.355→0.242, QW 0.327→0.207) — the reasoning-step variant made names *worse*; dash convention **adopted** (+C2b).

### 4.7 taxa.german_name — F1 0.363 (P 0.452 / R 0.303) — under-emits −33 %

- Free text, capitalized German common names (`Rot-Buche`); 93 % of gold taxa entries carry sci+german pairs; German-only collective entries valid (`Wildbestäuber`).
- Errors (**246: 85 FP / 161 FN — the largest error count of any field**): 135 breadth_underemission, 60 extra_label, 20 over_emission, 15 missed_evidence, 9 author_epithet, 6 comma_joined, 1 genus_vs_species.
- Tried: `--german-pairing-names` (prompt rule) +0.7 C1 on Qwen / −1.6 on DS; `--german-glossary` (train lookup fill) +8 labels. Measured ceiling of ANY deterministic German fill: 13 names (oracle german F1 0.363 → 0.429, C2b +0.007). BERTScore evaluation implemented for the organizer metric question (mean 0.8457 for Minh-DS); rank-aware normalization **adopted**.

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

## 5. Triage of the two external analyses (2026-12-11)

Two long analyses (from other LLMs) proposed about 25 ideas. We checked each one
against our experiment matrix and measured the cheap ones with zero API calls before
queuing anything. Full numbers: `outputs/taxa_diagnostics/diagnostic_report.md` and
`outputs/offline_arbiter/arbiter_report.md` (gitignored; regenerate with
`scripts/taxa_cap_pairing_diagnostic.py` and `scripts/offline_provider_arbiter.py`).

**Most important correction:** both analyses say "put most effort into the 448 name
errors". But the name fields count for C2b only. For the leaderboard (C1) only 251
errors count: level 78, species_group 67, habitat 49, eco term 33, eco category 24.

### 5.1 Measured today (zero API calls)

| Claim in the analyses | What we measured | Verdict |
|---|---|---|
| The R7 cap of 10 taxa entries blocks name recall | Gold holds p95 = 10–11 names per paper; 5 % of train papers have more than 10. The recall ceiling at cap 10 is 0.80 (train) and 0.91 (dev). Our pipeline never emits more than 9 names (p95 = 4). No paper hits the cap. Of 127 missed names: 87 sit on 18 papers where we list too few, 28 on 7 papers with a group word, 12 are wrong names. | Not binding today. Cap 10 → 20 matters only for papers with more than 10 names. |
| Missing names are an extraction problem | Of 186 gold names: 87 are inside the first 16k chars, 44 only beyond, 55 are not in the parsed text at all. Of the 127 missed names: 52 were inside the prompt, 31 only beyond 16k, 44 not in the text. | More text can reach at most 31 names. 52 were seen and not listed (a decision problem). |
| Deterministic German-name completion (train lookup + GBIF) | Only 13 of 161 missed German names sit next to a correct scientific name. The train glossary covers 8 of them. Oracle upper bound: German F1 0.363 → 0.429, C2b +0.007, C1 unchanged. | Hard ceiling +0.7 C2b. Low priority. |
| Free offline arbiter: union for recall fields, intersection / 2-of-3 vote with the stacker for over-emitting fields | 25 variants, each with a paired bootstrap. No variant beats the DeepSeek flagship on C1 (all deltas inside noise or below it; level 2-of-3 −0.0005). Only positive cell: Qwen services as donor, C2b +0.041. That donor is already in g10_9. | Closed. The paid LLM arbiter is deprioritized. |
| Near-duplicate copy (cosine > 0.95) | With real train text: 1 Dev paper above 0.95, 1 above 0.90. | Irrelevant (1–2 papers). |
| Score on clean vs. flagged gold | Flagship C1 on 67 audit-clean papers: **0.7245**. On 33 flagged papers: 0.6727. C2b: 0.5933 vs. 0.4408. | Report both subsets from now on. |
| R13 v2 and R15 pull in opposite directions | The armed R15 run carries both rules: "frequently CO-OCCUR — label BOTH" and "ONLY when comparison data is shown". Zusammensetzung is the biggest level FP motor (24 FP / 17 TP). Funktionelle Diversität has 5 FP and 0 TP. | R13 v3 (CO-OCCUR sentence replaced) queued as its own run. |

### 5.2 Side finding: the few-shot retriever saw only titles

The retriever looks for `data/parsed_text/train/<id>.txt`. The cache stores
`<id>_p2.txt` (the first two pages). The file is never found, and the gold records
have no abstract. So all 908 training papers fell back to their **title** (about 110
characters). Every baseline so far was run this way. The detector and encoder scripts
read the `_p2` files correctly.

How much better are neighbours from real text? Proxy without an LLM: how much of a
Dev paper's gold C1 labels the gold of its 3 neighbours covers.

| Train side of the kNN | Coverage (mean over the 5 C1 fields) | Top-1 cosine (median) |
|---|---:|---:|
| Title only (current) | 0.653 | 0.235 |
| First pages (`_p2`) | 0.692 | 0.481 |
| GROBID full text | 0.687 | 0.471 |

The neighbour sets are almost completely different (agreement 0.23). Whether this
helps the LLM output is untested. `--knn-real-text` is therefore the first run in
tonight's queue.

### 5.3 Queued (R21 night lanes, `scripts/night_r21.sh`)

Each run changes one factor against the lvlsys2 baseline (DS 0.6192 / Qwen 0.6058).
All runs also write the quote-drop audit (`--log-quote-drops`): it lists every label
that the verbatim-quote check removed.

| Tag | Flag | Providers tonight | SAIA calls |
|---|---|---|---:|
| knnrt | `--knn-real-text` | DS + Qwen | 100 |
| lvlsys3 | `--level-systematics-v3` (R13 v3) | DS + Qwen | 100 |
| trc | `--taxa-rank-convention` (R7b) | Qwen; DS next night | 0 |
| stq | `--shared-taxa-quote` (R2b) | Qwen; DS next night | 0 |
| fss | `--field-specific-selfcheck` (S5) | Qwen; DS next night | 0 |
| rat | `--rules-after-text` | Qwen; DS next night | 0 |
| nbst | `--neighbor-stats` | Qwen; DS next night | 0 |

SAIA budget tonight: R18 100 + R15/R16 200 + R21 200 = 500 of 800. 300 stay for the
daytime. Per-run report: `scripts/ofat_report.py` (per-field F1 / P / R / FP / FN
deltas with a bootstrap interval).

Armed before this triage: R15 + R16 (01:30 UTC, `scripts/night_runner_fixes.sh`) and
R18 on DS (resumes after the SAIA reset).

### 5.4 Noted for later (needs a night or a build)

<details>
<summary>Open items with prerequisites (click to open)</summary>

1. **Learned label filter.** Run the flagship on ~300 train papers per provider with
   `--knn-exclude-self`. Then train a small per-label classifier (LLM emitted, quote
   length, stacker score, label count, document type, DS–Qwen agreement) with
   thresholds from train-OOF. It targets the over-emission of level, species_group
   and ecosystem_type = 202 of the 251 C1 errors. Cost: 300 SAIA + 300 HU calls.
2. **Extra-dev validation of g10_9.** Run flagship and composite on the 98 fetched
   OA papers. Leave one component out at a time, with a bootstrap, once on all papers
   and once without audit-flagged papers. This decides the final submission.
3. **Dedicated taxa call over more text** (taxa-only prompt and few-shots, abstract +
   methods + results + tables, map-reduce for long papers). It reaches at most the 31
   names beyond 16k. Build only if R2b, R7b and S5 leave names low.
4. **Candidate ranker** (gnfinder or regex binomials, GBIF genus whitelist,
   bibliography excluded, LightGBM on train-OOF). Ceiling: 70 % of gold names are in
   the parsed text.
5. **Targeted second pass with new triggers** (collective emitted, providers disagree,
   many candidates). The old empty-field trigger fired 0 times.
6. **Cap 10 → 20.** Only for papers with more than 10 names. A one-line variant.
7. **Convention engine.** Move stable rules (dash, rank, floodplain, breadth) from the
   prompt into deterministic post-processing. A refactor; no score gain by itself.
8. **LLM arbiter** (accept DS / Qwen / neither / both, small hand-checked sample
   first). Deprioritized: the free stacker vote resolves the same disagreements with
   zero gain.

</details>

### 5.5 Already tested before these analyses (do not re-run)

<details>
<summary>Existing verdicts for ideas the analyses proposed as new (click to open)</summary>

- Role-aware section budget: `--role-budget` (28k, Methods/Results weighted) −1.4 C1
  on DeepSeek → dropped. A 16k variant with table extraction is a new parameterisation,
  low priority.
- Hybrid retrieval by document type: `--doctype-knn` −0.4 C1 (C2b +1.1);
  `--field-retrieval` −1.4 C1 on Qwen.
- German pairing as a prompt rule: `--german-pairing-names` +0.7 (Qwen) / −1.6 (DS);
  `--german-glossary` fill +8 labels.
- Strict quote per label: `--per-label-quotes` −2.0 / −5.4 C1. R2b now tests the other
  direction.
- Level decision guide: `--level-fold` −1.9 / −0.8.
- Stacker-threshold pruning of level: ±0.0.
- R17 habitat appendix, R19 verbatim-first names, index decoding, per-label habitat
  verdicts (R10), self-consistency substitution, whole-record unions, journal/year
  priors, fine-tuning on 908 examples.

</details>

### 5.6 Arbiter follow-up: the requested tables, a ceiling, and an independent check

A third analysis asked for four separate arbiter variants (union, intersection,
2-of-3, confidence arbiter), for TP / FP / FN / P / R / F1 per C1 field, and for the
cases where both providers agree and are both wrong. All of it is measured in
`scripts/c1_arbiter_ceiling.py`; full tables are in
`outputs/offline_arbiter/c1_arbiter_ceiling.md`. Categories and terms are always
combined as (category, term) pairs in a record, never on their own.

**F1 with (TP / FP / FN). Base = DeepSeek flagship.**

Three names in this section need a definition, because they are not what they
sound like. "DeepSeek" is the flagship **composite**: the LLM call plus the
encoder-stack post-processing of phases 7–9 (C1 0.7013). "Qwen" is the Qwen
composite `qwen27b_lvlsys2_post_oofmeta_hab_hier_ecoterm` (C1 0.6738). "Stacker" is
the mean of the stacker's encoder suites with their Train-OOF thresholds; the list
of suites is fixed in the scripts (`STACKER_ENCODERS`). The plain LLM calls score
0.6192 (DeepSeek) and 0.6058 (Qwen), see section 5.9.

| strategy | habitat | biodiversity_level | eco category | eco term | species_group |
|---|---|---|---|---|---|
| DeepSeek | 0.821 (112/23/26) | 0.506 (40/51/27) | 0.765 (39/17/7) | 0.713 (41/21/12) | 0.702 (79/40/27) |
| Qwen | 0.812 (108/20/30) | 0.450 (29/33/38) | 0.752 (38/17/8) | 0.727 (40/17/13) | 0.627 (64/34/42) |
| Stacker | 0.803 (100/11/38) | 0.440 (31/43/36) | **0.826 (38/8/8)** | 0.583 (37/37/16) | 0.626 (66/39/40) |
| Union | 0.811 (114/29/24) | 0.494 (40/55/27) | 0.757 (39/18/7) | 0.712 (42/23/11) | 0.684 (81/50/25) |
| Intersection | 0.822 (106/14/32) | 0.464 (29/29/38) | 0.760 (38/16/8) | 0.729 (39/15/14) | 0.646 (62/24/44) |
| 2-of-3 | 0.817 (107/17/31) | 0.504 (34/34/33) | 0.760 (38/16/8) | 0.716 (39/17/14) | 0.702 (72/27/34) |
| Confidence arbiter | 0.813 (113/27/25) | 0.514 (38/43/29) | 0.757 (39/18/7) | 0.696 (40/22/13) | 0.697 (77/38/29) |

The strategies in this table work on the category set and the term set separately.
The pair-level versions gave the same picture.

**The two providers agree, and they agree on their mistakes:**

| C1 field | identical DS / Qwen sets (of 100 papers) | DS false labels shared with Qwen | DS missed labels shared with Qwen |
|---|---:|---:|---:|
| habitat | 81 | 14 of 23 | 24 of 26 |
| biodiversity_level | 74 | 29 of 51 | 27 of 27 |
| eco category | 97 | 16 of 17 | 7 of 7 |
| eco term | 90 | 15 of 21 | 11 of 12 |
| species_group | 78 | 24 of 40 | 25 of 27 |
| **all C1 fields** | — | **98 of 152** | **94 of 99** |

192 of the 251 C1 errors (76 %) are made by both models in the same way. Two things
make the two systems alike: they get the same prompt, **and both run the same
encoder-stack post-processing**. Section 5.9 splits the shared errors by where they
enter the pipeline. An arbiter between the two has almost nothing to decide.

<details><summary>Reproducibility note on the stacker rows (2026-12-11)</summary>

The three analysis scripts used to take every encoder run whose name matched a
pattern. The `e5_large` runs are not part of the stacker. With them averaged in,
every stacker row moved (for example category 0.826 → 0.787 on Dev, and the
species_group stacker fell from 0.626 to 0.161, because the rule "mean score ≥ mean
threshold" breaks when one member has thresholds near 1). The scripts now read a
fixed list (`STACKER_ENCODERS`) and print it at the top of each report. With the
list, all three reports in `outputs/offline_arbiter/` reproduce exactly.

</details>

**Ceilings (oracles on Dev-100):**

| what a perfect arbiter may do | C1 gain, summed over the 5 fields |
|---|---:|
| choose the better provider per paper | +0.017 |
| choose the best of DS / Qwen / intersection / union / stacker per paper | +0.053 |
| keep exactly the true labels inside DS ∪ Qwen | +0.164 (C1 0.865) |
| keep exactly the true labels inside DS ∪ Qwen ∪ stacker | +0.192 (C1 0.894) |

The headroom is in filtering labels, not in choosing a provider. But no available
signal separates the true labels from the false ones: every threshold and vote
variant is at zero.

**The one Dev highlight did not survive an independent check.** On Dev the stacker
alone scores 0.826 on the ecosystem category (DeepSeek 0.765). Realised as pairs
("stacker gates the pairs") this gave the flagship C1 0.7182 and g10_9 0.7259. The
same rule was then measured on the 50 Train holdout papers, which were never used
for a decision (`scripts/holdout_train_check.py`):

| ecosystem_type.category | DeepSeek | stacker | stacker gates the pairs (dC1) |
|---|---:|---:|---:|
| Dev-100 | 0.765 | 0.826 | +0.0171 |
| Train holdout-50 | 0.667 | 0.652 | −0.0027 |
| Train-OOF, all 908 papers | — | 0.751 | — |

The stacker is more precise but loses recall. Read the Holdout-50 as counter-evidence
against adopting this rule, not as a final verdict that the stacker can never be
useful: 50 papers are too few for that. **Not adopted.** The Dev cell was the best of
about 30 cells, which is how a winner's curse looks. On the holdout papers no
strategy beats DeepSeek on any C1 field either. The Train-300 run (section 5.8)
re-tests the question with more power.

**Rule from this:** a per-field source choice is decided on Train-side runs only.
The Holdout-50 exists. A run over about 300 Train papers (300 SAIA + 300 HU calls)
would give the power to decide. Dev-100 stays for the final check.

**Where the remaining C1 errors are** (`outputs/c1_error_targets.csv`):

| paper status | error shared with Qwen | DeepSeek only |
|---|---:|---:|
| audit-clean (67 papers) | 93 (50 false, 43 missed) | 30 (28 false, 2 missed) |
| audit-flagged (33 papers) | 99 (48 false, 51 missed) | 29 |

The 93 shared errors on clean papers are the concrete target: both models fail the
same way on a correctly labelled paper. Section 5.9 says what they are: 64 are made
by the plain LLM calls too, 29 are introduced by the post-processing, and only 23
are both a model decision and an LLM error.

- biodiversity_level: Zusammensetzung der Artengemeinschaft is emitted wrongly 8
  times and missed 4 times; Artenvielfalt 4 false; Habitatdiversität 3 missed. The
  R15 and R13-v3 runs tonight target exactly this.
- taxa.species_group: 13 false (Insekten x3, Andere Pflanzen, Andere Wirbellose,
  Vögel, Pilze) and 12 missed (Andere Wirbellose x3, Andere x2, Vögel x2,
  Säugetiere x2).
- ecosystem_type: North Sea / Baltic benthos terms on both sides (false 3, missed 3).
- Papers with the most shared errors: 84QQ9F5S (7), V6SVVBUH (6), XQ7DW4VS (6),
  NZ7ETG2K (5).

### 5.7 Two facts from the new per-field tools

**The breadth gate earns its gain only on audit-flagged papers.** Measured with
`scripts/level_rule_report.py` on the flagship against flagship + breadth gate (the
C1 core of g10_9):

| papers | flagship | + breadth gate | delta |
|---|---:|---:|---:|
| all 100 | 0.7013 | 0.7090 | +0.0077 (interval [−0.016, +0.039], P 0.65) |
| 67 audit-clean | 0.7245 | 0.7138 | −0.0105 |
| 33 audit-flagged | 0.6727 | 0.7014 | +0.0289 |

The gate also raises the emitted level labels from 91 to 108 (gold has 67). So
"g10_9 instead of the pure flagship" is a bet that the test gold looks like the
flagged papers (breadth documents annotated with every mentioned habitat). Both are
uploaded (g10_9 and g10_1). Under the rule "keep a component only if it is positive
on both subsets", the breadth gate does not pass.

**A level regression suite exists.** `outputs/regression_suites/level_hard_papers.txt`
holds the 46 Dev papers with at least one flagship level error (78 label errors).
Baseline on the suite: level P 0.35 / R 0.51 / F1 0.418. Use it as a regression guard
for new prompt versions, never to pick a winner. The pass rule is in
`outputs/regression_suites/level_hard_papers_info.md`.

### 5.8 Pre-registered: the Train-300 run

This section is fixed before the run. Nothing in it changes after the first result
is read.

- **Sample.** 300 Train papers, stratified by `bibtex_type` with proportional
  allocation, seed 42, the Holdout-50 excluded (`scripts/make_train_sample.py`; list in
  `outputs/trainval_300/trainval_ids.txt`). 266 articles (88.7 %), 17 techreports,
  8 books, 5 misc, 3 incollection, 1 inproceedings. Nothing is hand-picked: hard and
  easy papers come with their natural frequency.
- **Runs.** The two flagship 1-call recipes with `--knn-exclude-self` and
  `--run-tag tr300` (`scripts/night_tr300.sh`). HU lane at 10:30 UTC Dec 12 (after
  the R21 lanes), DS lane at 23:20 UTC Dec 12 (after the SAIA reset; 300 calls).
- **Evaluation.** `scripts/holdout_train_check.py`, written before the run: per
  leaderboard field TP / FP / FN, P / R / F1 for DeepSeek, Qwen, the out-of-fold
  stacker, union, intersection, 2-of-3 and the confidence arbiter, with paired
  bootstraps; plus the share of errors both runs make the same way.
- **Decision rules.**
  1. A per-field source rule (for example the stacker for the ecosystem category) is
     adopted only if, on Train-300, the bootstrap lower bound of its field-F1 gain
     over DeepSeek is above zero and no other leaderboard field gets worse.
  2. A learned label filter, if one is built, is trained with grouped
     cross-validation inside Train-300, checked once on the Holdout-50, and finally
     on Dev-100.
  3. Dev-100 is not used for any of these choices.
- **Not available on Train papers.** The clean / flagged split and the error-cause
  classes exist for Dev-100 only (the audit table covers Dev). Both dimensions stay
  Dev-only until a Train audit exists.
- **What the sample mirrors.** Share with any level 0.600 (population 0.584), any
  taxa 0.750 (0.733), any ecosystem_type 0.500 (0.500), any service 0.197 (0.223).
- **One caveat, added before any result was read.** Train papers are not Dev papers:
  Dev has about twice the share of long documents (41 % with 25 pages or more, against
  19 %). A rule can lose on Train-300 and still be right for the test set if the test
  set looks like Dev. Where Train-300 and Dev disagree, the question is open, and only
  a pair of CodaBench uploads can answer it (section 5.9).

**Arms (added 2026-12-12, before the first Train-300 call).** The baseline repeats the
two flagship 1-call recipes. The arms change one rule family each on the same 300
papers (`scripts/night_tr300_arms.sh`):

| arm | what changes | what it tests |
|---|---|---|
| `lvlsys3` | R13 v3 alone | the "frequently CO-OCCUR — label BOTH" push sentence replaced |
| `lcompv3` | R13 v3 + R15 | the clean combined level rule (see below why R15 alone is not clean) |
| `nbst` | dynamic calibration line: the label counts of the three kNN neighbours | level over-emission |
| `flood` | R16 floodplain rule | ecosystem_type for Auen studies |

HU runs all four as one chain (no known quota, about 6–8 h per arm). SAIA gets one arm
per night after the reset (300 calls; with the 300-call daytime reserve that stays
inside the 800/day limit), ordered by the Dev read-out of the same rule.

**Why `lcompv3` exists.** `--level-composition-rule` (R15) is appended as its own
rule. On the lvlsys2 base recipe the R13 v2 sentence "…frequently CO-OCCUR — label
BOTH whenever both species richness/counts and community/abundance shifts are
examined" stays in the prompt. So the "R15 only" arm of the 01:30-UTC runner measures
a push and a brake at the same time. `lcompv3` replaces the push sentence first (R13
v3) and adds R15 on top; `lvlsys3` measures v3 alone. Reading order of the three is
v3 → v3 + R15 → (R15 on v2). The Dev results are hypotheses; the Train-300 arms decide.

**Decision rule for prompt arms, fixed now.** An arm is adopted per provider only if
on the 300 papers all three hold: (1) the paired-bootstrap 95 % interval of its target
field's F1 gain over the baseline excludes zero (lower bound above zero), (2) its C1
point estimate is not lower than the baseline's, and (3) no other leaderboard field
loses more than 0.02 F1. A rule that fails stays out, whatever Dev says. Dev-100 then
only confirms.

**Leakage guards (all Train-300 runs).** `--knn-exclude-self` and
`--knn-exclude-near-dup 0.95`. Measured on the sample: 0 of 300 papers have a ≥0.95
near-twin in the title index, 1 of 300 in the first-page index (identical series
title). The guard therefore changes at most one paper's few-shots; it is switched on
so that no exemption has to be argued.

**Label-feature log (all Train-300 runs).** `--log-label-features` writes
`<run_id>_label_features.jsonl`: every raw label before the quote filter, its quote,
the quote method (exact / 32-character anchor / fuzzy), position and relative position
in the text, whether the quote also occurs in the prompt window, the model's own
confidence when it returned one, the raw labels per field, the neighbour titles and
the model's reasoning (truncated to 4000 characters). It never touches the
predictions (checked on a mock run: identical checkpoints with and without the flag).
Stacker scores (train-OOF) and the DS/QW agreement are joined offline, so the
Train-300 runs double as training data for a label filter at no extra call cost.

**Sampling and subgroups.** The sample is proportional by `bibtex_type`. By text
length it mirrors the population: below 20k characters 8 % (sample 10 %), 20–100k
76 % (75 %), 100k and more 16 % (15 %). No oversampling: the mid-size stratum, where
the level over-emission concentrates, already holds 224 of the 300 papers. The
read-out reports the level-rule delta separately for the three length strata and for
articles against non-articles. These are pre-specified subgroups, not new choices.

### 5.9 Why both systems make the same mistakes: cause and origin of the 93 shared errors

**What was done.** Three read-only agents (no API calls) read the parsed full text of
the papers and classified each of the 93 shared errors on the 67 audit-clean Dev
papers. Is it a wrong decision by the model, a convention of the gold labels, or text
that is missing? Every row carries a verbatim quote. `scripts/verify_error_causes.py`
then checked every row without a model. All 93 rows are real shared errors of the two
composites, and every quote is in the parsed text (87 word for word, 6 rows say
honestly "no evidence in the text"). Files are in `outputs/c1_error_causes/`.

**Causes.** "Gold convention" means the models read the paper in a defensible way and
the database labels it differently (for example: one headline level per paper, or
Wadden Sea work annotated as "Benthal der Nordsee").

| field | rows | gold convention or doubtful gold | model decision | text or parse problem |
|---|---:|---:|---:|---:|
| biodiversity_level | 24 | 15 | 8 | 1 |
| taxa.species_group | 25 | 9 | 12 | 4 |
| ecosystem_type | 32 | 17 | 13 | 2 |
| habitat | 12 | 4 | 6 | 2 |
| **all** | **93** | **45 (48 %)** | **39 (42 %)** | **9 (10 %)** |

The agents were sure in 51 rows, fairly sure in 41, unsure in 1.

<details><summary>Primary cause per field (the table above is these rows summed)</summary>

| primary cause | level | species_group | eco_type | habitat | all |
|---|---:|---:|---:|---:|---:|
| GOAL_MISREAD (wrong document type or subject) | 1 | 6 | 7 | 1 | 15 |
| INDICATOR_MAPPING (right words, wrong label) | 7 | 4 | 4 | 1 | 16 |
| BACKGROUND_VS_SUBJECT (background mention taken as subject) | 0 | 2 | 2 | 3 | 7 |
| MODEL_KNOWLEDGE_GAP | 0 | 0 | 0 | 1 | 1 |
| GOLD_CONVENTION | 10 | 7 | 15 | 2 | 34 |
| GOLD_SUSPECT (gold looks wrong) | 5 | 2 | 2 | 2 | 11 |
| MISSING_EVIDENCE (text is not in the parse) | 1 | 4 | 1 | 1 | 7 |
| OTHER | 0 | 0 | 1 | 1 | 2 |

</details>

**The important correction: the flagship is not the LLM call.** The submitted
flagship is built in stages. `scripts/flagship_stage_trace.py` measures each stage on
Dev-100:

| stage, DeepSeek side | C1 | habitat | level | eco category | eco term | species_group |
|---|---:|---:|---:|---:|---:|---:|
| plain LLM call (`…_biknn_lvlsys2`) | 0.6192 | 0.773 | 0.431 | 0.661 | 0.571 | 0.660 |
| + phase 7 (12-encoder stacker for habitat and ecosystem type) | 0.6718 | 0.800 | 0.453 | 0.791 | 0.633 | 0.683 |
| + phase 8 (16-encoder habitat, level union, 3× eco-term vote) | 0.6882 | 0.826 | 0.458 | 0.760 | 0.714 | 0.683 |
| + phase 9 = flagship (`g10_1`) | 0.7013 | 0.821 | 0.506 | 0.765 | 0.713 | 0.702 |

The Qwen side goes from 0.6058 (plain call) to 0.6738 (composite). So 8.2 of the
flagship's 70.1 C1 points come from the post-processing, not from the prompt. That
changes what an "error analysis of our model" means.

**The post-processing is lossy.** Counted per label over all 100 Dev papers:

| side | field | errors of the plain LLM call | fixed by the post-processing | correct LLM labels broken by it |
|---|---|---:|---:|---:|
| DeepSeek | habitat | 57 | 31 | 23 |
| DeepSeek | biodiversity_level | 82 | 11 | 7 |
| DeepSeek | ecosystem_type.category | 38 | 28 | 14 |
| DeepSeek | ecosystem_type.term | 54 | 32 | 11 |
| DeepSeek | taxa.species_group | 70 | 19 | 16 |
| Qwen | habitat | 70 | 48 | 28 |
| Qwen | biodiversity_level | 78 | 8 | 1 |
| Qwen | ecosystem_type.category | 30 | 20 | 15 |
| Qwen | ecosystem_type.term | 47 | 29 | 12 |
| Qwen | taxa.species_group | 80 | 7 | 3 |

In total the post-processing fixes 121 DeepSeek LLM errors and breaks 71 correct LLM
labels (Qwen: 112 and 59). It is clearly worth having, but it is not a clean gain.

**Origin of the 93 shared errors.** For every row the script checks the plain LLM
calls. "LLM" = the plain call already had this error. "post" = the plain call was
right and the post-processing introduced the error.

| field | rows | both LLM calls already wrong | at least one LLM call was right | of these: both LLM calls were right |
|---|---:|---:|---:|---:|
| biodiversity_level | 24 | 24 | 0 | 0 |
| taxa.species_group | 25 | 21 | 4 | 2 |
| ecosystem_type | 32 | 16 | 16 | 11 |
| habitat | 12 | 3 | 9 | 8 |
| **all** | **93** | **64 (69 %)** | **29 (31 %)** | **21** |

A prompt rule can only reach the 64. Of those, only **23** are also a "model
decision" (level 8, ecosystem type 5, species_group 10).

**What this means per field.**

- **biodiversity_level.** All 24 are LLM errors. Prompt rules are the right tool
  here, which is what the R15 and R13-v3 runs of the night test. 15 of the 24 follow a
  gold convention: one headline level per paper, and reports annotated by their
  subject rather than by what they measure.
- **habitat.** 9 of 12 are made by the post-processing. In phase 9 the habitat of
  every paper is set to the stacker's habitat (line 127 of the phase-9 script). A
  habitat prompt rule cannot change the flagship. Example 25RIYD2C: both LLM calls
  said "Agrar- und Offenland, Wald"; the post-processing added "Boden" and "Urbane
  Räume"; gold is "Agrar- und Offenland" only.
- **ecosystem_type.** 16 of 32 come from the post-processing. Example XQ7DW4VS
  (bats): the plain LLM call had the gold term "Bauwerke". The phase-7 stacker
  replacement dropped it, and the 3× eco-term vote of phase 8 then filled in a forest
  term and a field term. 17 of the 32 are gold conventions. One thing is clean here:
  in the gold every term appears under exactly one category (30 terms, Train and
  Dev), and no predicted pair breaks that rule.
- **taxa.species_group.** 21 of 25 are LLM errors. The clearest block is 6 false
  groups on a policy audit and a pesticide chapter, where organisms appear only as
  statistics or victims (4BAX6GKK, 5XHDHCIQ). The mite paper NZ7ETG2K, which the agent
  used as its main example for a "mites are not insects" rule, is a post-processing
  error: both LLM calls had "Andere Wirbellose" right.

**How much is reachable.** Fixing all 23 prompt-reachable rows would give C1 0.7273
(+0.026). That is an oracle, not a plan. Fixing a third of them, chosen at random, is
worth +0.008. Fixing all 93 would give 0.8201 (+0.119).

**Rule candidates from the 23 rows.** None is built. Each one is first checked
against the Train gold, then run as one factor on both providers after tonight's
queue.

1. Policy, audit and chemical reviews: organisms that appear only as victims,
   statistics or examples are not the studied taxa (6 rows).
2. Molecular-method words (DGGE, 16S, "functional genes", ARB, phylogenetic
   placement) point to genetic and phylogenetic diversity, not to function or
   community composition (3 rows, ASEHVK97).
3. "Compositional heterogeneity" of a landscape is not the composition of a
   community (1 row, WW9EZUVE).
4. Algae belong to "Andere" (1 row). The gold is not consistent here, so the Train
   gold decides whether this rule exists at all.

**Do the post-processing rules hold on Train papers?** A scratch check applied the
rules that phase 9 implements in code to the plain DeepSeek call on both sets: Dev-100
and the untouched Holdout-50. The stacker is the pinned mean of its encoder suites
with out-of-fold scores on the holdout, a stand-in for the real 16-encoder stacker.
Field F1 before → after the rule:

| phase-9 rule | Dev-100 | Holdout-50 (Train) | Holdout dC1 [95 % interval] |
|---|---|---|---:|
| habitat := stacker habitat | 0.773 → 0.803 (+0.030) | 0.803 → 0.729 (−0.074) | −0.0143 [−0.0345, +0.0035] |
| level: LLM labels + high-confidence stacker labels | 0.431 → 0.449 (+0.018) | 0.529 → 0.500 (−0.029) | −0.0056 [−0.0109, −0.0013] |
| eco category from the stacker where the LLM is empty | 0.661 → 0.678 (+0.017) | 0.667 → 0.635 (−0.032) | −0.0064 [−0.0148, +0.0000] |
| eco term from the stacker where the LLM is empty | 0.571 → 0.561 (−0.010) | 0.576 → 0.528 (−0.048) | −0.0096 [−0.0208, −0.0013] |

On Dev three of the four rules help. On the only untouched set all four hurt, two of
them beyond their interval. Two readings exist, and both can be true at once.

- The rules were picked on Dev. Part of the 8.2 points is a selection effect.
- Train papers are different from Dev papers. In long documents the LLM sees only
  the first 16,000 characters, and the stacker reads other parts. Dev has twice the
  share of long documents, and the test set may look like Dev.

This is the biggest open risk of the current submission. The Dev numbers of the
composite are real, but they are not independently confirmed.

**What changes in the queue.**

1. Unchanged: tonight's runs. R15 and R13-v3 target the level field, where 24 of 24
   shared errors are LLM errors.
2. New, first thing after Train-300: a learned gate "LLM or stacker" per paper and
   field. Training data are the Train-300 plain calls plus the out-of-fold stacker
   scores, which exist for all 908 Train papers. Check on the Holdout-50, final check
   on Dev. This is rule 2 of section 5.8.
3. New: make phases 7 and 8 reproducible. Their assembly scripts are not in the repo,
   only their outputs. Phase 9 is scripted. The two steps must be rebuilt so that they
   reproduce the stored Dev outputs, then they can run on Train-300.
4. Decision for Lennard: one pair of CodaBench uploads should differ only in the
   post-processing (composite against plain LLM call). Only the test score can show
   whether the 8.2 points are real on the test set.
5. Lower priority now: habitat prompt rules, because the flagship's habitat does not
   come from the LLM.
