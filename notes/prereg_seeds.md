# Pre-registration: training-seed replicates of the headline arms (s)

Isaac approved this ("run seeds; whatever qos/partition starts them asap", 2026-12-09). Mock panel 3 raised it
(notes/panel_2026-12-08c/triage.md): every arm was trained once per cell, and ten examples beat twenty unexplained.
This file was written before any seed run was submitted and before the code changes below.

## Runs
Seeds r = 1 and 2 (seed 0 = the existing runs). The training seed sets torch.manual_seed and the shuffle of the training
pairs (src/train_unk_embeddings.py --seed). New flag --untagged_seed keeps the output file names of seed 0, so the
unchanged post-processing scripts can be reused; each seed run writes to its own directories through the split suffix
<sp>r<r> (for example _s3r1). For that suffix, data/zs_heldout_chars_* and the training files are symlinks to the
<sp> files, so data and held-out characters are identical to seed 0. Only the seed changes.
- Confirmation cells (NLLB-600M / 3.3B x _s3/_s4): the zero-data run (gives the mean row and, through
  zero_shot_inits / eval_swapped / zs_rich_priors, the dictionary prior, re-derived from this run), few50 (reference),
  synth10_prior, synth20_prior. Judged with both judges, variants mean gm_full_ctx_py full50 synth10_prior synth20_prior.
- Pilot cells (NLLB-600M / 3.3B x _s1/_s2, the information-matched experiment): the zero-data run (+ post-processing),
  few50, synth10_mean, def10_mean. Judged with both judges, variants mean gm_full_ctx_py full50 synth10_mean def10_mean.
Recipe, data and judges are identical to seed 0. 64 training runs, 16 post-processing, 16 packaging, 32 judge jobs.

## Analysis (src/seeds_analyze.py, written before any seed output)
Per judge, pooled recovered share (sum of gains over the mean row divided by the sum of full50 gains, over the 4 cells),
point estimate = mean over the 3 seeds of the pooled share. Seed-aware 95% CI (B = 4,000): in each resample, every
(cell, training run) independently draws one of the 3 seeds with replacement (the mean row and the prior share the
zero-data run), then one shared character draw for all cells (recovered_ci.joint_resamples weights). Readings, each
under both judges:
- s1 "about three quarters" stands if the seed-averaged confirmation share of synth10_prior is between 65% and 85%.
  Otherwise the paper reports the seed-averaged number instead.
- s2 "ten examples beat twenty" holds if the seed-aware CI of synth10_prior - synth20_prior (shares) lies above 0.
  Otherwise the paper says ten and twenty do not differ reliably.
- s3 "usage beats definitions" holds if the seed-aware CI of synth10_mean - def10_mean (pilot cells) lies above 0.
- s4 "usage beats the dictionary prior" holds if the seed-aware CI of synth10_prior - gm_full_ctx_py (confirmation)
  lies above 0.
Descriptive: per-seed pooled shares, the seed standard deviation of each arm's judged-correct rate per cell.
Headline numbers in the paper switch to the seed-averaged estimates with seed-aware CIs, whatever the readings.
