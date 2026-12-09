# ARR mock review: Reviewer 2 (experimental methods, statistics, reproducibility)

Paper: "Parts, Definitions, or Usage? What a Pretrained Translation Model Needs to Learn a Character It Cannot Read" (long paper)

Version reviewed: latex/build/main.pdf as rebuilt 2026-12-08 18:16 (commit e3aaccd). PDF line numbers below come from that build. The PDF was rebuilt while I was reviewing, which shifted lines by about one after l.280. main.tex line numbers refer to the same commit.

## Paper summary

NLLB-200 maps about 1/3 of the 3,500 most common Chinese characters to `<unk>`. The paper adds one embedding row per unreadable character and trains only those rows with the rest of the model frozen. The core question is what evidence should teach a row when the character has no parallel data. Three kinds of evidence are compared:
- parts: radical, component, stroke and glyph priors;
- definitions: a CC-CEDICT entry mapped into embedding space, or definitions used as training pairs or as definitional sentences;
- usage: example sentence pairs written by an LLM.

Every condition is measured against a reference trained on every mined real pair of the same held-out characters, using a "recovered share" of the judged-correct gain from two LLM judges (Qwen2.5-32B, Gemma-2-27B). The paper reports these results:
- The headline recipe (dictionary-prior start plus ten LLM examples) recovers 77% and 77% in a pre-registered confirmation run. That misses the pre-registered 80% Qwen bar, which the paper admits.
- Parts are null, bounded by equivalence tests.
- Definitions give about half.
- Usage beats definitions under matched-information controls (no-dictionary prompt, second teacher, definitional sentences, pinyin-free definitional sentences).
- In English-to-Chinese writing, untrained prior rows flood the output, while trained rows are safe and usage rows are written most often.
- A transfer study on new tokens in Qwen2.5 and Llama-3.1 shows that usage again reads best, but every trained row is over-produced. Two pre-registered logit-bias calibrations, fit without parallel data, fail their primary criterion.

## Strengths

1. **Unusually disciplined experimental bookkeeping.** Nearly every follow-up has a pre-registration file with a decision rule and an outcome section. The git history fits the claimed order: for g, the prereg was committed at 11:44, the code and amended analysis at 11:49, and the outcome at 16:00; for g2, the prereg at 16:08, the analysis at 16:14 and the outcome at 18:09. Every number in the paper is a macro with a recorded source in results/ssot.json. Failed pre-registered readings are reported as failures in the body: the 80% bar missed twice (l.345-348), the writing prediction for trained definition rows reversed (l.488-491), and both calibrations failing (l.548-561). This is better than the field norm.
2. **The headline numbers reproduce from raw item files.** I wrote my own code (not the repo's) over the `llm_word_judge_items_zsteach_*` files, with each item scored correct if p_yes > 0.5 and shares computed as the sum of gains over the sum of reference gains. I got:
   - pilot: synth10_prior 86.4% / 81.9% and prior 54.4% / 48.8%;
   - confirmation: 77.3% / 76.6%, prior 54.2% / 52.8%, synth20 61.9% / 72.3%;
   - all 8 cells: 80.9% / 79.1%.
   My joint character-clustered bootstrap (one shared character draw across cells) gives 63-91% (Qwen) and 65-88% (Gemma) for the confirmation, which matches Table 2 exactly. Pooling by counts instead of rates changes nothing by more than 0.3 points.
3. **The comparison design is controlled.** It uses one training path with only the evidence varied, a matched real-data reference, and controls that separate information from mechanism: the definition-as-pairs arm, the no-dictionary teacher, a second-family teacher (to break the teacher/judge identity), and definitional sentences with and without pinyin. Few papers on new-token initialization separate these confounds.
4. **Generation is evaluated, not only reading.** Showing that a reading-helpful untrained prior breaks decoding (Table 4) is a useful negative result for the vocabulary-extension literature.
5. **The LLM calibration numbers reproduce exactly.** From results/llm_newtok_calib.json and llm_newtok_monocal.json I recomputed:
   - break counts: synth10_cal 5/6 and synth10_mono 3/6;
   - precision 3.3-24.7% before calibration and 16.0-48.4% after;
   - chrF drops for broken mono cells of 1.05-2.96.
   From the judge items, my own clustered bootstrap gives these reading differences:
   - mono: +0.20 [-0.02, +0.42] (Qwen) and +0.29 [+0.02, +0.55] (Gemma);
   - cal: +0.07 [-0.11, +0.24] and +0.20 [+0.00, +0.41].
   These match the paper's "-0.1 to +0.4" and "0.0 to +0.6".

## Weaknesses

### A. Verified problems (evidence attached)

**A1 (major, formatting, desk-reject risk). The body exceeds 8 pages.** The Conclusion starts on p.8 and runs onto p.9 (PDF l.602-605 sit on p.9, before "Limitations" at l.606). Section 10, Human Evaluation, is still a placeholder (main.tex:170-172, `\PENDINGNOTE`). Once the human evaluation is filled in, the overflow gets worse. Appendix D also carries `[PENDING]` placeholders for the code link and for annotator recruitment, compensation and consent. As submitted, this would be desk-rejected on length, and the ethics/consent statement for human annotation is missing.

**A2 (major for honesty of reporting; easy fix). Limitations contradicts the Calibration paragraph.** main.tex:180 (PDF l.631-635) still says: "In the LLM, a bias fit on LLM-written text did not stop usage rows from being over-produced; trained rows look calibrated on text like their training data, *and we did not try ordinary text*." But main.tex:163 (PDF l.554-559), notes/prereg_llm_monocal.md and results/llm_newtok_monocal.json all report a calibration fit on ordinary Chinese Wikipedia text (g2). This sentence was carried over from the outcome of g and never updated after g2. It now misstates what was done. The next sentence, "Its follow-up without pinyin covers fewer characters", has lost its referent: it belongs to the definitional-sentence arm, not the LLM bias. g2's own prereg required the paper to "say that neither calibration set stops over-production and leave output calibration of new LLM rows open". The Calibration paragraph does that, but the Limitations section says something false.

**A3 (major). "Every trained row breaks generation in all 6 cells, the real-data reference included" (main.tex:161, PDF l.537-541) depends on a threshold coin flip and does not survive retraining.** The breaks rule is a chrF drop of more than 1.0 point against the mean arm, or precision below 10%, applied to a point estimate. I ran a paired sentence-level bootstrap of corpus chrF (sacrebleu CHRF stats, 1,000 resamples, 768/746 sentences):

| Cell / arm | chrF drop | 95% CI | P(drop > 1) |
|---|---|---|---|
| Qwen2.5-1.5B s1, real50 (stored run d) | 1.03 | [0.63, 1.49] | 0.51 |
| same arm, retrained in g (`real50_raw`) | 0.94 | [0.57, 1.31] | 0.36; does not break (precision 14.8%) |
| Llama s2, synth10_mono | 1.05 | [0.75, 1.42] | 0.57 |
| Llama s2, real50 | 1.09 | | 0.66 |
| Qwen2.5-7B s1, synth10_mono | 2.55 | [2.03, 3.06] | 1.00 |

In the g rerun, `llm_newtok_calib.json` already records `real50_raw.breaks = false` for qwen2.5-1.5b_s1. So the paper's own data shows the reference breaking in 5 of 6 cells under retraining, not 6 of 6. The Llama s2 cell also decides whether g2's headline is "3 cells" or "2 cells". The 7B cells break robustly. Two consequences:
- (a) The binary counts in the text (6/6, 5/6, 3/6) should carry uncertainty, or be replaced by chrF differences with CIs.
- (b) The bootstrap shows something the binary rule hides: even arms that "no longer break" lose chrF significantly. For example, Qwen-1.5B s1 synth10_mono has a drop of 0.65 with CI [0.20, 1.20]. In the LLM, every trained row is worse in generation than leaving the character to the model's own byte tokens.

**A4 (major for the abstract claim). "Ten such examples are worth roughly five to ten real pairs" rests on a noisy, unmatched, single-seed curve.** Source: main.tex:121 (PDF l.349-354); macros YRealFiveShare and YRealTenShare come from results/fewshot_judge.csv. I recomputed the recovered share at each real-pair budget (mean init, all sentences, Qwen judge, split s1 with 806 sentences, reference gain 8.9 and 11.0 points):

| Model | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| NLLB-600M | 31% | 33% | 56% | 76% | 63% | 100% |
| NLLB-3.3B | 26% | 66% | 71% | 63% | 88% | 100% |

(Columns are real pairs per character.)

The curve is non-monotone in both models: ten real pairs score below five in 3.3B, and twenty below ten in 600M. The ten-LLM-example estimate (77-81%) is at or above ten real pairs in both models and inside the 2-20-pair range. The data therefore support "comparable to a handful to a couple of dozen real pairs", not "five to ten". The comparison is also unmatched in three ways:
- the curve is on split s1, the split where the dictionary prior was selected, while the LLM-example numbers are on other splits;
- the curve starts from the mean row, while the recipe starts from the dictionary prior;
- the curve has one seed and no CIs.

The paper labels the curve "descriptive". But the claim appears unlabelled in the abstract (main.tex:49) and in the first findings bullet (main.tex:60). A matched run is cheap: 5, 10 and 20 real pairs from the prior start on the confirmation splits, with three seeds. Until then the claim should be qualified or removed from the abstract.

**A5 (moderate). "The trained row is safe to generate" (abstract, main.tex:49; bullet, main.tex:60) is not tested for the recipe it is attached to.** Table 4 (latex/table_writing.tex:20) tests "20 LLM examples, prior start" in the upper block and ten examples from the *mean* start in the lower block. The headline recipe, ten examples from the dictionary-prior start (synth10_prior), has no writing run (results/into_zh/* contains `synth_s{1,2}` = 20 pairs, and `synth10_mean_*`). Both neighbouring configurations are safe, so the claim is plausible. Still, the abstract should either say "rows trained on LLM examples" or add the run. More importantly, "safe" holds only for a restricted writable set: 5,744 writable rows in the run I inspected, against 23,865 added rows. Limitations (l.636-638) and l.476-480 disclose this, but the abstract does not. In deployment, every new row would be writable, so the abstract's unqualified "safe" overstates what was tested.

**A6 (minor). The calibration paragraph leaves out the cost of the bias.** main.tex:163 reports the precision gain from monolingual calibration ("3%-25% to 16%-48%") but not the recall loss. Recall roughly halves in the 1.5B model (0.196 to 0.106 and 0.219 to 0.105) and falls in every cell (Llama s1 0.381 to 0.305; 7B 0.305 to 0.276 and 0.317 to 0.258). g2's prereg lists "recall cost of the bias" as a descriptive measure. Macros YMonoSynthFoneRaw and YMonoSynthFoneMono exist (F1 0.06-0.30 to 0.16-0.37) but are not used in the text. F1 is the quantity the bias was chosen to maximize, and it is the fair one-number summary, so it should be reported. Relatedly, for definition rows the selected bias hits the grid edge (b* = -16) in 4 of 6 cells (llm_newtok_monocal.json), so their calibration is not converged. It is fine to call this descriptive, but it should be said.

**A7 (minor). Seed-count misstatement.** main.tex:107 (PDF l.287-289) says structure priors "gain at most 1.4 points averaged over 3 training seeds (2.1 under Gemma)". results/fewseed.csv shows the Gemma rows average only 2 seeds (`seeds=2`, `delta_s0` NaN). The 2.1-point maximum is a 2-seed mean.

**A8 (minor). Smaller presentation problems.**
- Table 5's caption says "n/a = never emitted", but no cell shows n/a. The definition-start row prints "0.0%" precision, although the text says it emits at most once per cell, so precision is undefined or 0 there.
- "The reference raises judged reading accuracy ... by 13-20 points" (l.520-522): the range runs across *judges* (Qwen 13.4 and Gemma 20.0, means over 4 cells), not across cells. Under Qwen the per-cell gains are 10.3-15.6 points (my recomputation). Say "13 (Qwen) and 20 (Gemma) points on average".
- The data files use `_s1.._s4` while the paper uses s2..s5 (s1 is the selection split). The mapping is never stated, which will trip up anyone reproducing.

### B. Judgment calls (methodology and interpretation)

**B1 (major). The CIs cover character sampling only. Training-seed and teacher-sample variance are left out, and the data show these are not small.** Every main arm runs once per cell with one greedy teacher draw. Evidence that this matters:
- ten LLM examples beat twenty in both runs: pilot 86% vs 80%; confirmation 77% vs 62% under Qwen;
- per-cell shares for the same arm range from 69% to 100% (pilot synth10, my recomputation);
- the pre-registered late-ten follow-up "left the gap unexplained";
- the LLM real50 rerun reproduced only 7-17% of outputs (prereg g outcome);
- the 3-seed few-pair data (fewseed.csv) show seed-to-seed spreads of up to 3.5 points in a delta against reference gains of 9-15 points. That is up to 25-35 percentage points of recovered share from seed alone in a single cell.

I would like at least three seeds for synth10_prior, the prior and full50 on the confirmation splits, with a hierarchical or two-stage bootstrap (characters × seeds). Until then, the CIs (e.g. 63-91%) are too narrow, and "about three quarters" should be presented as a point estimate with an uncertainty that leaves out training noise.

**B2 (moderate). Clustering.** Assigning each sentence to its first held-out character ignores dependence for the 16% of sentences with several held-out characters. The connected-components check is degenerate: in cluster_sensitivity.json the largest component holds 441 of 768 sentences (57%) in pilot split _s1. Under that clustering, the pilot synth10_prior lower bound moves from 70% to 59%, and the prior's interval from 41-68% to 34-63%. "No conclusion changes" is true for the usage > prior ordering, but a 10-15-point shift in an interval endpoint is not negligible when the decision rule is a share threshold. A sentence-level multi-membership bootstrap would be more principled: weight each sentence by the product, or the mean, of its characters' draw counts. Alternatively, report both intervals in Table 2.

**B3 (moderate). The equivalence margin is large relative to the effects and was chosen post hoc.** The ±3-point margin was not pre-registered (l.248-251). By the paper's own account it equals 18-23% of the full reference gain (main.tex:107). The whole dictionary prior, the "half" result, is about 5-6 points. So "parts recover nothing measurable" (abstract) really means "parts recover less than roughly one fifth of the reference gain, and less than about half of what a definition gives". The 3-seed data also show structure deltas that are positive in all 16 seed-averaged cells, with raw p < 0.05 in 3 (fewseed.csv). That pattern fits a small positive effect below the margin as well as zero. I suggest rewording to "no detectable effect; bounded below X% of the reference gain".

**B4 (moderate). Multiplicity across the follow-up programme.** Holm is applied within families (Table 25). But the paper is a sequence of at least 8 pre-registered follow-ups (format ×2, teacher, rank, monolingual, LLM, writing, calibration ×2), each with several readings, plus many descriptive analyses added after results. Each reading is evaluated at 95% without correction across readings. Most key contrasts are large (e.g. usage − definitions ≈ 39-40 points), so this rarely matters. It does matter for the borderline results: the Gemma-4 teacher "15-16 above the Qwen examples", "no-dictionary does at least as well", and the 3.3B-only Chuvash and Cantonese effects. A short statement of which contrasts are confirmatory, and a correction across the abstract-level claims, would help.

**B5 (moderate). The "Calibration keeps reading" non-inferiority tests (g reading 3, g2 reading 3) are close to tautological.** The bias acts only on output logits of new tokens. In Chinese→English reading, the new token is in the *input*, so the bias can change only leaked emissions into the English output. Passing these tests carries little information. That is fine, but it should not be offered as evidence that calibration is "free".

**B6 (moderate). The abstract spins the calibration result.** The abstract says a logit bias "reduces this without removing it". Both pre-registered primary readings failed (5/6 and 3/6 cells still break, and A3 shows even non-breaking cells lose chrF). The body is honest. The abstract should say plainly that two pre-registered calibrations failed their criterion, and give the descriptive precision gain second. The F1 objective is also misaligned with the failure criterion, which is chrF. One proposal: pick b so that the new token's emission rate on monolingual text matches the character's corpus frequency. This needs no parallel data and targets over-production directly. Another: select b on round-trip chrF.

**B7 (moderate, framing). The LLM section studies a problem the LLM does not have.** Reading through the model's own byte tokens gains 1.7-2.0× the reference (Table 5 text; my recomputation: 171-198% of the reference gain). And per A3, every trained row lowers generation chrF relative to the untrained path. So in LLMs, adding a new token per character is worse than doing nothing, on both directions. This is worth reporting, but it undercuts "the reading result transfers" as a positive finding. The section shows only that usage > definitions as evidence for a token that should not be added at all. The motivating case would be scripts that byte fallback handles badly, and it should be stated.

**B8 (minor). The confirmation is not an independent replication.** 227 of 443 confirmation characters (51%) were also held out in the pilot, with identical greedy teacher examples. The paper says so (l.334-336), but the intro bullet "across two pre-registered runs" (main.tex:60) reads like two independent replications. The disjoint-character subset should be analysed separately.

**B9 (minor). The judge is also the teacher.** This is addressed reasonably by the Gemma-4 teacher and the Gemma-2 judge. Item-level agreement between judges is only κ 0.40-0.52, and the human evaluation, the only non-LLM validation of the reading metric, is pending. I cannot assess the absolute validity of "judged correct" until it lands.

## Reproducibility

- **Positives:** SSOT macros with recorded sources. Raw judge items (with p_yes, src, ref, hyp) and writing predictions are in the repo. Audit scripts (audit_v10, sections G/H, 0 flags). Pre-registrations with git timestamps. I could recompute every number I tried (Table 2, Table 5 reading shares, the calibration and monocal writing metrics and reading CIs) from raw files with independent code. That is good.
- **Gaps:**
  - one seed per configuration, and the LLM real50 retrain reproduced only 7-17% of outputs, so bit-level reproduction is not expected and seed variance is unquantified (B1);
  - the file split names differ from the paper's (A8);
  - the code link is a placeholder;
  - pre-registrations are timestamped only by the authors' own git history; a public registry (OSF) or anonymised commit hashes in the supplement would make them auditable by readers;
  - teacher generations are greedy, so the teacher data is deterministic only up to model and version and serving stack, which should be pinned.

## Questions for authors

1. Can you run synth10_prior, the prior and full50 with ≥3 training seeds on the confirmation splits and report a characters × seeds interval for the headline share?
2. Can you run 5/10/20 *real* pairs from the dictionary-prior start on the confirmation splits, to support or replace "worth five to ten real pairs"?
3. Was synth10_prior ever run in the English→Chinese writing setting? If not, why does the abstract attach "safe to generate" to it? What happens with all 23,865 new rows writable?
4. Will you replace the binary "breaks generation" counts with chrF differences and paired CIs? Under the rerun, does the "reference included, all 6 cells" statement survive?
5. For the 49% of confirmation characters not shared with the pilot, what is the recovered share?
6. Why is the equivalence margin ±3 points, about 20% of the reference gain, rather than a margin tied to a meaningful share (e.g. 10%)?
7. Please fix the Limitations sentence "we did not try ordinary text" (A2), and say whether any other Limitations text predates g2.

## Scores

- **Soundness: 3 / 5.** The core reading comparison is well controlled and reproduces exactly from raw data. Several abstract-level claims are weaker than stated: worth 5-10 real pairs (A4), safe to generate (A5), reference breaks in all cells (A3). Training-seed variance is unquantified despite visible instability (B1).
- **Excitement: 3 / 5.** A clean, useful answer to a practical question, with a strong pre-registration culture and a solid negative result on parts. The method is simple, and the LLM section mostly shows that adding new tokens to byte-fallback LLMs hurts.
- **Overall: 3 / 5.** Borderline, Findings. In its current form I recommend Findings rather than main. Main becomes realistic if the authors fix the page overflow and the stale Limitations text, add seeds to the headline, add the matched real-pair comparison, and qualify the abstract.
- **Confidence: 4 / 5.** I checked the central numbers against raw item files and code. I did not re-run any training.
