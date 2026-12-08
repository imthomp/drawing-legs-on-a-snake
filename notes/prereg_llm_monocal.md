# Pre-registration g2: output calibration on ordinary monolingual text (2026-12-08, before any code or run)

Isaac approved this follow-up ("do #1", 2026-12-08). Written before src/mono_calib_data.py and
src/llm_newtok_monocal.py exist and before any output of this experiment has been seen.

## Why
In g (notes/prereg_llm_calibration.md) a logit bias fit teacher-forced on the teacher's held-out examples did not stop
trained new LLM rows from being over-produced (usage still broke generation in 5 of 6 cells): on teacher-style text the
rows already looked calibrated (F1 0.71-0.78), so the chosen bias was small. g2 changes two things only: the
calibration text is ordinary monolingual Chinese, and the bias is chosen on free generation, not teacher-forced.
No parallel data is used.

## Calibration data (fixed now; src/mono_calib_data.py, CPU)
- Source: Chinese Wikipedia, wikimedia/wikipedia 20231101.zh, first shard (train-00000-of-00006.parquet), in file order.
- Sentences: article text split after 。！？ and line breaks; kept if 15-100 characters, already Simplified
  (OpenCC t2s leaves it unchanged), contains at least one CJK character in every 2 characters (no lists or tables), and
  shares no 8-character substring with any sentence of the test pool (the contamination rule of the paper, LCS >= 8).
- Per split: for each held-out character, the first 3 kept sentences that contain it (a sentence is used once per
  split). About 3 x 258 sentences per split; coverage recorded.

## Method (src/llm_newtok_monocal.py, GPU)
Rows: the def10 and synth10 rows trained and saved in g (no retraining; the g raw outputs of the same rows are the
uncalibrated baseline). Per arm and cell:
1. Pseudo-source: the arm's own rows translate the Wikipedia sentences (held-out characters replaced by their new
   tokens) into English with the reading prompt, greedy, no bias. Nothing but the arm's own model is used.
2. Fit: the writing prompt translates each pseudo-source back into Chinese with bias b on every new token, for b in
   {0, -1, -2, -4, -6, -8, -12, -16}; F1 of the new tokens (recall and precision as in the paper, against the held-out
   characters of the original Wikipedia sentence). b* = the highest F1; ties go to the value closest to 0.
   Calibration generations are capped at 192 new tokens.
3. Test: reading and writing of the test sentences with b* (<arm>_mono), exactly as in g.
real50 is not rerun (descriptive only in g; cost).

## Measures and readings (6 cells, same rules as g)
Writing: recall, precision, F1, chrF; "breaks generation" against the cell's stored mean arm. Reading: both judges on
mean, def10_raw, synth10_raw, def10_mono, synth10_mono (the raw arms are re-judged in the same run).
1. "Monolingual calibration fixes writing" if synth10_mono does not break generation in at least 5 of 6 cells.
2. "Usage is still written best" if synth10_mono F1 > def10_mono F1 in at least 5 of 6 cells.
3. "Calibration keeps reading" if the pooled judged-correct difference synth10_mono - synth10_raw (6 cells,
   character-clustered joint bootstrap, B = 4,000) has a 95% CI lower bound above -3 points under both judges.
Descriptive: b* values, calibration F1 curves, def10_mono breaks, recall cost of the bias, comparison with g's b*.
If reading 1 fails, the paper says that neither calibration set stops over-production and leaves output calibration
of new LLM rows as open.
