# Pre-registration w: do examples teach the character or only the words they show? (DRAFT 2026-12-10, before any run)

Status (2026-12-10, late): NOT RUN, recommended against after a power check (src/wordsplit_power.py,
results/wordsplit_power.json, existing outputs only). Expected w1 effect = examples minus prior on never-shown words
in the confirmation run: +0.6 points (Qwen) and +3.0 points (Gemma) of judged accuracy, 3-seed mean. At w's size
(2 cells, 205 characters, ~330-380 B-sentences) the 95% half-width is 3-6 points for the 3-seed mean and 40-125
points of share for the pre-registered share estimator, so w1 could not resolve; even all four confirmation cells give
+-2.4/3.3 points. w2 is nearly guaranteed by the prior start (the prior alone recovers about half), so it is not
informative. Decision pending with Isaac.

Original status: DRAFT for Isaac's approval. Nothing below has been generated, trained or judged. Commit this file before the
first job is submitted; any change after that is an amendment, dated, with its reason.

## Why
Panel 4 (notes/panel_2026-12-10/) and an outside review raised two related objections:
1. The confirmation splits reuse 227 of their 443 held-out characters from the pilot, where "ten examples" was chosen.
   On the other characters the lead of ten examples over the dictionary prior is about 11-14 points, CI including zero.
2. A correct translation may come from the words the examples show, not from learning the character. Descriptive split
   (src/context_split.py, results/context_split.json, added after the results): on confirmation sentences that reuse a
   bigram from the character's examples, ten examples recover 92%/91% (Qwen/Gemma) against 63%/65% for the prior; on
   the others, 56%/67% against 50%/47%, lead CIs including zero. The matched comparison with definitions holds in new
   contexts (pilot: examples minus definitions +43/+41 points, CIs above zero). The split is observational: words the
   examples happen to contain are likely common and easy for every condition.
This experiment removes both problems: characters never used in the pilot or confirmation, and test words that the
training examples are guaranteed not to contain, assigned at random.

## Design
**Split _s5 (one per model, NLLB-600M and NLLB-3.3B, 2 cells).** Held-out characters = every test-set unknown character
with mined pairs that was never held out in _s1-_s4 (205 per model; 77 of them were held out in the base split used to
choose the dictionary prior, which can only favour the prior). Zero-data training set = mined pairs minus every pair
containing one of them (src/heldout_chars.py with a new --exclude_splits option).

**Word assignment (before any output exists).** For each held-out character c, its test words are the CJK bigrams that
contain c in the held-out test pool (the sentences that will be judged). They are split at random (seed 0, half rounded
up) into A and B. Written to data/wordsplit_<model>_s5.json.
- B-sentences: judged sentences with exactly one distinct held-out character whose bigrams containing it are all in B.
- A-sentences: the same with all in A. Sentences mixing A and B or with several held-out characters are excluded from
  w1-w3 (they stay in w4).

**Teacher examples.** The existing pipeline, unchanged (Qwen2.5-32B-Instruct, greedy, the dictionary prompt, n = 20,
the same filters and leak guard). Two training sets from the same 20 kept pairs per character:
- synth10_prior: the first ten kept pairs (the paper's recipe).
- synth10nob_prior: the first ten kept pairs that contain none of c's B bigrams (fewer if fewer exist; coverage is
  reported).

**Conditions per cell** (as the confirmation run): mean (zero-data fix, mean rows), prior (gm_full_ctx_py swapped in),
full50 (every mined pair of the held-out characters, the reference), synth10_prior, synth10nob_prior (held-out rows
start from the prior). Training seeds 0, 1, 2 for every trained run (zero-data, reference, both example sets), as in
notes/prereg_seeds.md. Both judges (Qwen2.5-32B-Instruct, gemma-2-27b-it), unchanged prompt.

**Estimator.** As notes/prereg_seeds.md: per judge, pooled recovered share over the 2 cells (sum of gains over the mean
row / sum of full50 gains), point = mean over seeds of the per-seed pooled share; 95% interval from the seed-aware
character bootstrap (src/seeds_analyze.seed_aware, B = 4,000), restricted to the sentence subset.

## Readings (fixed now)
- **w1 (primary): examples teach beyond the words they show, more than the prior.** On B-sentences, synth10nob_prior
  minus prior: interval above zero under both judges.
- **w2: examples transfer to unseen words at all.** On B-sentences, the share of synth10nob_prior has an interval above
  zero under both judges.
- **w3: seeing the test word helps.** On B-sentences, synth10_prior minus synth10nob_prior: interval above zero under
  both judges. (synth10_prior may contain B words; synth10nob_prior never does.)
- **w4: the headline replicates on fresh characters.** On all judged sentences, the share of synth10_prior is within
  0.65-0.85 under both judges (the band of notes/prereg_seeds.md s1).

## What we will write
- w1 holds: "Examples teach the character beyond the words they contain, and more than its definition" (scoped to
  characters the teacher knows).
- w1 fails, w2 holds: "Examples teach the words they show best; in new contexts they help, but not detectably more than
  a definition used as an initialization." The paper's message is scoped accordingly in abstract, intro and conclusion.
- w2 fails: examples teach only their own words; the central claim is restated as such.
- w4 is reported either way; if it fails, the headline estimate is restated with the fresh-character value.
All four results and the coverage of synth10nob_prior go in the paper whatever they show.

## Cost
Per model: 3 x (zero-data, reference, synth10_prior, synth10nob_prior) trainings = 12, plus prior export x 3, packing,
2 judges x 3 seeds; teacher generation for the new characters once. About 24 trainings (~2.5 A100-hours each) and 12
judge jobs (~0.7 h): roughly 70 GPU-hours, about one day of wall time if A100s are available.
