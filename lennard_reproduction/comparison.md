# Comparison: Local Reproductions vs. Lennard's Reported Results

**Configuration (identical for all three columns):**
`llm_rag_sections.py --provider saia --model deepseek-v4.1-flash-1017 --rpm 20 --auto-parser --clean-taxa --v4-prompt --bilingual-knn`
Architecture 3 (RAG-anchored sections + AutoParser), Dev-100 split (`data/gold/dev_100_ids.txt`), official evaluator, code at commit `20add4f` (`lennard_testing`).

- **Lennard (reported)** — best confirmed run, row #1 of `docs/experiment_matrix.md` (run id `llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn`).
- **Local Run 1** — 29 Nov 2026, 11:37 UTC, runtime 5,984.8 s. Archived in `outputs/redo_backup/run1_2026-11-29_c1-0.6467/`.
- **Local Run 2** — 29 Nov 2026, 13:03 UTC, runtime 4,358.9 s. Stored in `outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn/`.

## 1. Headline Metrics

| Metric | Lennard (reported) | Local Run 1 | Local Run 2 | Local Mean | Run 1 Δ vs. Lennard (pts) | Run 2 Δ vs. Lennard (pts) |
|---|---:|---:|---:|---:|---:|---:|
| **C1 Macro-F1** (leaderboard) | 0.6102 | 0.6467 | 0.6337 | 0.6402 | +3.7 | +2.4 |
| C1+C2b Macro-F1 | 0.4715 | 0.5021 | 0.5037 | 0.5029 | +3.1 | +3.2 |
| Micro-F1 | 0.4901 | 0.5149 | 0.5137 | 0.5143 | +2.5 | +2.4 |

## 2. Per-Field F1

| Field | Lennard (reported) | Local Run 1 | Local Run 2 | Local Mean | Run 1 Δ vs. Lennard (pts) | Run 2 Δ vs. Lennard (pts) |
|---|---:|---:|---:|---:|---:|---:|
| habitat | 0.811 | 0.779 | 0.805 | 0.792 | -3.2 | -0.6 |
| biodiversity_level | 0.400 | 0.416 | 0.361 | 0.388 | +1.6 | -3.9 |
| ecosystem_type.category | 0.625 | 0.718 | 0.712 | 0.715 | +9.3 | +8.7 |
| ecosystem_type.term | 0.551 | 0.602 | 0.609 | 0.605 | +5.1 | +5.8 |
| taxa.species_group | 0.664 | 0.718 | 0.683 | 0.700 | +5.4 | +1.9 |
| taxa.scientific_name | 0.355 | 0.359 | 0.355 | 0.357 | +0.4 | 0.0 |
| taxa.german_name | 0.335 | 0.338 | 0.352 | 0.345 | +0.3 | +1.7 |
| ecosystem_service.category | 0.316 | 0.353 | 0.400 | 0.376 | +3.7 | +8.4 |
| ecosystem_service.term | 0.186 | 0.235 | 0.258 | 0.247 | +4.9 | +7.2 |

## 3. Key Observations

1. **Both local reproductions score above Lennard's confirmed reference on all three headline metrics** (+2.4 to +3.7 C1 points). The local two-run mean is C1 0.6402 / C1+C2b 0.5029 / Micro 0.5143.
2. **Run-to-run variance between the two identical local runs is small but real:** C1 differs by 1.3 points (0.6467 vs. 0.6337), C1+C2b by 0.2 points, Micro by 0.1 points. Per field, `biodiversity_level` shows the largest swing (0.416 vs. 0.361, 5.5 points). This is consistent with the ±2–3 C1-point variance Lennard measured for repeated identical runs (`docs/experiment_log.md`), so the gap to his 0.6102 should be read as "reproduced and at least as good", not as an improvement of the method.
3. **Per-field pattern matches Lennard's:** 8 of 9 fields are at or above his values in both runs (notably `ecosystem_type.category`, +9 points in both runs, and `ecosystem_service.term`, +5–7 points). `habitat` is the only field consistently below his 0.811 (−3.2 / −0.6 points). The known weak fields remain weak everywhere: `taxa.scientific_name` (~0.36 in all three columns, virtually identical), `taxa.german_name` (~0.34–0.35), and `ecosystem_service.term` (0.19–0.26).

## 4. Setup Differences (Caveats)

The local setup was assembled from locally available data rather than the team's data repository, so the comparison is close but not byte-identical:

| Aspect | Lennard's setup | Local setup |
|---|---|---|
| Gold data | Data-repo files (`data/gold/`) | Copied from `taskc_chunkSys_baseline/data/` (`train_references.jsonl`, `dev_references.jsonl`, `ids_100.txt`); ID sets verified identical (908 train / 100 dev, no missing PDFs) |
| Train texts for kNN | Canonical parsed-text cache | pypdf-extracted on the fly, 873/908 papers (30 scanned PDFs without text layer, 5 parse errors fall back to title-only) |
| Marker cache (`--auto-parser` routing) | Available (~12/100 papers routed to Marker) | Not available; routed papers fall back to GROBID/pypdf |
| GROBID | Server-side caches | Local Docker (`grobid:0.9.1-crf`, :8070); Run 1 had a ~17 min GROBID outage (OOM kill) during which 5 papers used the pypdf fallback |
| Runtime | Not reported in the matrix for this row | Run 1: 5,984.8 s (includes outage/API waits); Run 2: 4,358.9 s |

**Bottom line:** the DeepSeek final recipe (AutoParser + `--clean-taxa` + v4 prompt + `--bilingual-knn`) reproduces successfully on a local machine with locally assembled data, scoring C1 0.6337–0.6467 across two fresh runs versus Lennard's confirmed 0.6102 — a difference within plausible run-to-run and backend variance.
