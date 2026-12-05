# Pre-registration: LLM-written examples for characters with no parallel data (written 2026-12-05, before any run)

**Hypothesis.** A few example pairs per character recover most of the full-training gain (real pairs, split 1, NLLB-3.3B:
2 pairs -> about 66%, 20 -> about 87%). If an LLM that can read the character writes those examples from its dictionary
entry, a closed-vocabulary model can learn characters it has no parallel data for.

**Teacher.** Qwen2.5-32B-Instruct, greedy, one prompt per held-out character: the character, its pinyin and full
CC-CEDICT entry; asks for 20 varied, natural Chinese sentences that use the character (in a common word where possible)
each with an English translation, returned as JSON. Kept pairs: the Chinese contains the character; no 12-character
substring shared with any test sentence of the held-out pool (leak guard); exact duplicates removed. The first n kept
pairs (in generation order) are used.

**Training.** Exactly the matched-reference recipe: frozen fix, all new rows trained, 3 epochs, same data as the
zero-data run plus the synthetic pairs for the held-out characters, NLLB-3.3B in bf16, NLLB-600M in fp32.

**Variants (all on splits 2 and 3, fixed in advance; split 1 is NOT used because the prior was selected there):**
- **synth20_prior (primary):** 20 synthetic pairs per held-out character, held-out rows start from the recommended
  prior (dictionary entry + pinyin).
- synth10_prior: 10 pairs, prior start.
- synth20_mean: 20 pairs, mean start (isolates the data from the prior).
Compared with mean (no data), the prior alone, and full50 (every real mined pair, mean start), on the same held-out
sentences, both judges (Qwen2.5-32B, Gemma-2-27B).

**Primary measure.** Recovered share of the full-training gain: (variant - mean) / (full50 - mean), pooled over the four
cells (2 models x 2 splits) as sum of gains over sum of full-training gains, Qwen judge.

**Decision rule.**
- **GO** (the LLM-teacher paper): pooled recovered share of synth20_prior >= 0.80 (Qwen judge) AND >= 0.70 (Gemma judge)
  AND synth20_prior beats the prior alone in all four cells under the Qwen judge.
- **PARTIAL:** pooled share between 0.60 and 0.80, or beats the prior in only 2-3 cells: report; reconsider framing.
- **NO:** pooled share < 0.60, or not above the prior alone pooled.
Secondary (reported, not part of the rule): synth10 vs synth20; prior vs mean start; leak-guard exclusions.
**Caveats fixed now:** the teacher may have seen public test sets (the leak guard checks only verbatim overlap); judges
are not yet validated against humans.
