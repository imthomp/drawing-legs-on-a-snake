# Pre-registration g: output calibration for new LLM rows (2026-12-08, before any code or run)

Isaac approved "turn the generation problem into a method" (main-track list). Written before src/llm_newtok_calib.py
exists and before any calibrated output has been seen.

## Problem
In follow-up d (bug-fix rerun, all 6 cells: Qwen2.5-1.5B / 7B, Llama-3.1-8B x NLLB-600M files _s1/_s2), every trained
new row is over-produced when the LLM writes Chinese (precision 0.1-30%), so every trained arm "breaks generation"
(new-token precision < 10% or chrF more than 1 point below the mean arm). Trained rows also leak into the English
reading outputs. Reading itself transfers (usage 85-94% recovered vs definitions 11-19%).

## Method (fixed now)
One scalar logit bias b <= 0, added to the output logits of every new token at every generation step, in both
directions (reading and writing). b is fit per trained arm and cell without parallel data, on the teacher's held-out
examples: Qwen-teacher usage pairs ranked 11-20 (data/llm_teacher_pairs.jsonl, rank 10-19) for the split's held-out
characters (about 2,320 pairs, 240 of 258 characters). No arm trains on them. Pairs whose zh or en side is longer than
MAX_SIDE tokens are dropped, as in training.
Fit: one teacher-forced pass of the English->Chinese prompt (the WRITE prompt, answer = the Chinese side with held-out
characters replaced by their new tokens, plus end of sequence) through the trained model. At every answer position t:
m_t = the largest new-token logit, c_t its token, o_t = the largest logit of any other token. With bias b, the model
"emits" c_t at t iff m_t + b > o_t. TP: emitted and c_t is the reference token; FP: emitted and not the reference
token; FN: the reference token is new and not a TP. b* = the value in {0, -0.25, ..., -20} with the highest F1; ties go to
the value closest to 0. Recorded: the F1 curve, b*, calibration F1 at 0 and at b*.

## Arms (per cell; rows retrained exactly as in d: same code, data, seed)
def10, synth10, real50, each generated twice from the same trained rows: b = 0 ("raw") and b = b* ("cal").
gloss_synth10 is not rerun. native / mean are the stored d outputs (untrained, no new token to calibrate).
The calibration set is the same usage set for every arm (the definition arm's bias is fit on usage examples: one scalar,
disclosed).

## Measures
Writing: recall / precision of new tokens against the reference held-out characters, emissions, own-token emissions,
chrF, "breaks generation" (the paper's rule, against the stored mean arm of the cell): src/llm_newtok_analyze.py
writing_metrics, unchanged. F1 = harmonic mean of recall and precision (0 if nothing emitted).
Reading: both judges (Qwen2.5-32B, Gemma-2-27B) on the reading outputs of all six arm-variants, as in d.

## Pre-stated readings (all 6 cells)
1. "Calibration fixes writing" if synth10_cal does not break generation in at least 5 of 6 cells.
2. "Usage is still written best" if synth10_cal F1 > def10_cal F1 in at least 5 of 6 cells.
3. "Calibration keeps reading" if the pooled judged-correct rate difference synth10_cal - synth10_raw (6 cells,
   character-clustered joint bootstrap, 1,000 resamples) has a 95% CI lower bound above -3 points under both judges.
Descriptive: real50_cal and def10_cal breaks, b* values, calibration F1, recovered shares (cal arms against the stored
d mean / real50 reference), own-token emissions, new tokens in the English reading outputs.
Reproduction check (descriptive, not a gate): raw arms vs the stored d outputs of the same arm (share of identical
outputs, training final loss); bf16 kernels are not bit-deterministic, so exact equality is not expected.

If reading 1 fails, the paper keeps "a new LLM row needs its output side calibrated" and reports this attempt.

## Amendment before any result (2026-12-08, while writing src/llm_newtok_calib_analyze.py)
- Bootstrap: B = 4,000 resamples (recovered_ci.B, as every pooled CI in the paper), not 1,000.
- Recovered shares (descriptive) use this run's re-judged mean and real50_raw as the reference, from the same judge
  files, instead of the stored d files. The breaks rule still uses the stored write_mean.json chrF (untrained arm).

## Outcome (2026-12-08; src/llm_newtok_calib_analyze.py written before results; audit_v10 G 0 flags)
1. fixes_writing FAILS: synth10_cal still breaks generation in 5 of 6 cells (only Llama s1 fixed). b* for usage is
   0 to -5.5 because the uncalibrated usage rows already score teacher-forced F1 0.71-0.78 on the held-out teacher
   examples; precision 3-25% -> 3-46%, chrF up 1-3 points where b* != 0. real50 b* is ~0 (5 of 6 still break).
2. usage_written_best HOLDS (synth10_cal F1 > def10_cal F1 in at least 5 of 6 cells).
3. keeps_reading HOLDS: synth10_cal - synth10_raw +0.1 (Qwen) / +0.2 (Gemma) points, CIs -0.1..+0.4.
Descriptive: the bias catches definition rows in the 7B/8B models (b* -13.25 to -18.25; chrF +14 to +20), not in
1.5B (b* 0). Reading of the failure: trained rows look calibrated on text like their training data and over-fire on
ordinary sentences, so a calibration set needs ordinary text (not tried). Reproduction: def10/synth10 raw reproduce the
stored d reading outputs exactly; real50 only 7-17% in 5 of 6 cells (training nondeterminism over the long run).
Paper: sec:llm "Calibration" paragraph, intro bullet, conclusion, Limitations.
