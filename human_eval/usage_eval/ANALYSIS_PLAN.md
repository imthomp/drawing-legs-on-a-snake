# Usage human evaluation: analysis plan (written 2026-12-07, before any annotation)

Replaces the earlier three-annotator word evaluation (human_eval/word_eval/, framing X), which covered names and the
full-data remedies. This evaluation tests only the claim that rests on LLM judges in the current paper: for characters
with no parallel data, usage (LLM-written examples) recovers more of the full-data gain than definitions.
The writing result uses exact matching against reference characters and is not re-evaluated.

## Items
- Pool: the 3,028 (model, split, sentence) items of the information-matching experiment (NLLB-600M and NLLB-3.3B, pilot
  splits _s1/_s2). Five systems per item: mean, dictionary prior (gm_full_ctx_py), definitions (def10_mean), usage
  (synth10_mean), every real pair (full50).
- Stratified sample (src/usage_eval.py make; secret seed, kept out of git): stratum D = items where either judge's verdict
  differs between the five systems (160 sampled), stratum A = all verdicts equal (40 sampled). Weights N_stratum / n_stratum.
- Identical outputs within an item are shown once; their label applies to every system that produced them.
- Each annotator labels every output (about 860).

## Annotation
- At least two annotators who read Chinese natively, blind to system, outputs in random order.
- For each output: is the marked word (【】) translated correctly in context? yes / no. The reference is a guide;
  other correct translations count.
- Label of an output = mean of the annotators' yes (1) / no (0).

## Analysis (src/usage_eval.py score)
- Recovered share per system = weighted sum of (system - mean) / weighted sum of (full50 - mean), pooled over the four
  cells; 95% CIs resample characters (the first marked character of each sentence), 4,000 resamples, seed 0.
- **Primary:** usage - definitions. The human evaluation supports the paper's reading claim if the CI of
  (usage share - definition share) excludes 0 and the usage share exceeds the dictionary-prior share.
- Secondary: usage - dictionary prior with its CI; each judge's mean error (judge - human) per system, and whether it
  differs between usage and the other systems (a system-dependent judge bias would show here).
- Agreement: Cohen's kappa between annotators (or Fleiss' with more than two).
- Reported whatever the outcome. If the primary criterion fails, the paper says so and the reading claim is weakened.

## Power check (done before annotation, recorded in human_eval/usage_eval/dryrun.json)
Running this analysis on the sample with each judge's labels in place of human labels: usage - definitions has a CI that
excludes 0 under both judges (Qwen 0.14 to 1.43, Gemma 0.13 to 0.74); usage - prior excludes 0 under Gemma only.
So 200 items can detect the primary contrast if humans agree with the judges, and the secondary one is underpowered.

## Leakage note
The repository is public and contains every system's predictions, so an annotator who searched it could match outputs
to systems. Annotators are asked not to look for the outputs' sources.
