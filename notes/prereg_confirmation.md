# Pre-registration: confirmation of the LLM-teacher result on fresh splits (written 2026-12-05, before any run)

**Why.** The pilot (notes/prereg_llm_teacher.md) was PARTIAL by 0.0001 (synth20_prior pooled 0.7999 Qwen / 0.748 Gemma;
prior alone 0.544 / 0.488), and its best variants (synth10_prior 0.864 / 0.819; synth20_mean 0.837 / 0.771) were noticed
after the fact. This run fixes one primary variant in advance and tests it on held-out characters drawn fresh.

**Splits.** Two new held-out splits, heldout_chars.py seeds 3 and 4 (suffixes _s3, _s4), for NLLB-600M and NLLB-3.3B: 4
cells, as in the pilot. Each draws a random 30% of the test-set unknown characters with mined pairs, so they overlap the
pilot's characters partly; this tests sampling of characters and sentences, not a disjoint character set.

**Per cell (identical recipe to the pilot):** zero-data fix (mean init, 3 epochs) -> mean; recommended prior
(gm_full_ctx_py) rows swapped in -> prior; every mined pair of the held-out characters (few50) -> full50; and
- **synth10_prior (PRIMARY):** 10 LLM-written pairs per held-out character (first 10 kept pairs, the pilot's teacher and
  filters; new characters generated with the same prompt), held-out rows starting from the prior.
- synth20_prior (the pilot's primary; secondary, for continuity).

**Decision (same bars as the pilot):** CONFIRMED if synth10_prior's pooled recovered share (sum of gains over sum of
full-training gains, 4 cells) is >= 0.80 under the Qwen judge and >= 0.70 under the Gemma judge, AND synth10_prior beats
the prior alone in all 4 cells under the Qwen judge. NOT CONFIRMED otherwise; the pooled shares are reported either way.
Computed with src/pilot_decision.py (cells and primary variant passed explicitly).
