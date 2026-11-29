# Evidence-Decoder pilot (22/25 papers, 28 Nov)

Two-stage architecture test: Stage A (LLM) extracts verbatim evidence spans only;
Stage B (local, zero LLM) decodes labels by matching spans against the most
similar training papers. Full details: outputs/evidence_decoder/report.md and
scripts/evidence_decoder.py.

**Verdict: rejected at pilot stage** — C1 0.4952 vs 0.6337 for our best run on
the same 25 papers (22 evaluated after 3 timeouts). One genuine signal:
ecosystem_type reaches parity with the full pipeline (+0.010 category) — those
labels are pure database convention, which retrieval nails without label
reasoning. Everything needing document-specific extraction (taxa names -0.34,
habitat -0.25) fails: neighbour-majority labels are too crude. Not promoted to a
full run; the span idea stays parked as a possible eco-type consistency module.
