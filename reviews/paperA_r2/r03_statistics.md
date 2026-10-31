# ARR Review — "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: statistical methodologist for NLP evaluation (R3)

## Paper summary

The paper starts from a coverage gap. NLLB-200 has embeddings for 3,719 of 27,584 CJK characters, and 32% of the 5,955 pooled WMT20/21 + FLORES+ test sentences contain a character that NLLB maps to `<unk>`. The paper then compares remedies on the Chinese source side of four pretrained MT models: LoRA alone, pinyin substitution (with and without LoRA), decomposition into components (with and without new component embeddings), and vocabulary extension (one new embedding row per missing character, frozen or with LoRA). Each remedy is scored on three outcomes: name-target recovery, CC-CEDICT content-word recovery, and a Qwen2.5-32B "marked-word" judge, with Gemma-2-27B as a second judge. Statistical tests are paired sentence-level bootstraps with Holm correction inside table-specific families.

The headline findings are:
1. New embeddings repair both names and content words (e.g., NLLB-3.3B content words 46% to 71% vs. LoRA alone), while pinyin repairs names only.
2. Character structure (radical-initialized rows, ridge-predicted rows from component, stroke, or glyph features, component embeddings, whole-input decomposition) "never beats a plain embedding". For characters held out of training, structure priors are claimed "equivalent to the mean within 3 points" using a character-clustered bootstrap and a ±3-point equivalence margin.

The paper also reports a few-pair experiment, a seed check (3 seeds), Traditional/Cantonese and WMT24++ breadth checks, and a byte-fallback LLM reference (Qwen2.5-7B) that outperforms every remedy. A human evaluation is announced (Section 7) but not done. I treat it as absent.

## Strengths

1. **The main remedy contrast has a large effect and a good control.** "LoRA alone on the same mined pairs" is the right control for "new embeddings + LoRA". It separates the effect of new rows from the effect of more fine-tuning on the same data. The contrast is large: +25.1 pt on content words, and 16.4% to 26.9% judged-correct on NLLB-3.3B (Table 1). It replicates across four models (Table 1, Appendix remedies table), across two judges (Gemma table), across scripts (Table 2), and on WMT24++. Sentence-level clustering or seed variance could not plausibly overturn an effect of this size. I believe this result.
2. **The paper takes seriously that a null result needs a bound.** Section 6 reports a character-clustered bootstrap, a cluster/sentence SE ratio (about 1.17), minimum detectable effects, and an equivalence criterion (90% CI inside a margin, i.e., TOST). This is more than most ARR papers do, and Table 4 shows intervals rather than stars.
3. **Holm families are disclosed** (Appendix Table "Statistical testing"), with the bootstrap type, resample count, and p-value method. The few-pair section reports the number of uncorrected hits against the number expected by chance (6 of 54 vs. 2.7). That is honest reporting of a multiplicity problem.
4. **Negative and positive-direction controls are used thoughtfully in places.** Shuffled pinyin shows that the specific reading matters. The shuffled-label erasure control (Appendix A) prevents a false causal claim. Byte and random-index inputs show that "radicals as whole input" just loses information.
5. **The frozen fix is guaranteed to leave unaffected sentences unchanged by construction**, and this is checked empirically (378/378 byte-identical). This deployment property needs no statistical argument.

## Weaknesses (most serious first)

### W1. The ±3-point equivalence margin is unjustified, large relative to the base rate and the headroom, and the abstract overstates even what it supports (Section 6, Table 4, Abstract)

- **Size of the margin.** The margin is fixed at ±3 judged-correct points with no stated rationale, and the paper does not say it was fixed before the zero-data runs. The base rate it is applied to is small. On the held-out-character sentences, mean-initialized rows are judged correct 11.9% of the time (NLLB-3.3B) and 6.6% (NLLB-600M) (Section 6, "As components for characters with no data"). A 3-point margin therefore allows relative changes of roughly ±25% (3.3B) and ±45% (600M). For comparison, the paper's own headline remedy effect, untouched to frozen new embeddings on NLLB-3.3B, is 16.4 to 23.9, i.e., 7.5 points (Table 1). The margin is 40% of the effect the paper celebrates. A prior that recovers 40% of the value of training a row from data would be a strong positive result. Under this margin it would be declared "equivalent to the mean".
- **No headroom anchor.** The margin should be expressed relative to the attainable gain: how much do held-out characters improve when their rows *are* trained on their pairs (an oracle row), versus mean-initialized rows? Without that number the reader cannot tell whether ±3 is "negligible" or "most of what is achievable".
- **The abstract misstates the table.** The abstract says structure-based initializations "are equivalent to the mean within 3 points", and the conclusion says the effect is "bounded near zero". But Table 4 does not mark the radical prior equivalent on NLLB-600M (+1.4 [−0.5, +3.4]) or on NLLB-1.3B (+0.9 [−3.0, +4.9]). The radical prior is the main structure hypothesis from the prior literature. On 1.3B its 95% upper bound of +4.9 points is a possible relative gain of about 40–75% over the base rate. "17 of 19 equivalent" averages over cells that mostly test ridge-predicted variants. Those variants have tight intervals because the ridge predictions shrink toward the mean, which is close to a tautology. They are not the radical prior.
- **What "19" counts is not stated.** Table 4 shows 15 cells, 12 of which are structure cells and 10 of which carry †. The text counts 19 "across models and splits", but the main text describes a single random 30% split and does not say which split Table 4 shows. Please list all 19 cells.

### W2. Equivalence on a noisy LLM-judge outcome is anti-conservative, and nothing in the paper validates the judge (Section 4 "LLM judges", Section 6, Section 7)

The zero-data bounds in Table 4 use only the Qwen judge's binary decision ($P(\text{yes})>0.5$). The only evidence of judge validity is agreement with a second LLM: κ = 0.40–0.52, per-item agreement 70–90%, and a 2× difference in accept rate. Non-differential misclassification of a binary outcome attenuates differences toward zero. For a *superiority* test that makes the test conservative. For an *equivalence* claim it makes the claim easier to reach. A judge with κ about 0.45 against another judge plausibly has substantial error against humans. The noise widens the CIs, but it also shrinks the true effect, so "inside ±3" partly measures judge noise. The planned human evaluation (Section 7) covers only the NLLB-3.3B main remedies, not the zero-data structure comparison. Its absence therefore weakens W1 directly, and even as designed it would not repair W1. I consider the human evaluation **necessary** for the remedy-level claims stated in the contributions ("scored with ... human labels"; the bullet must be removed if the evaluation is not done). For the structure claims it is necessary but **not sufficient**: the paper also needs a judge-error correction or a human-labelled subsample of the held-out items.

Related points:
- "Agree on significance in 65 of 68 comparisons" is a weak validation statistic. Most of the 68 comparisons are huge effects that any judge would detect. Agreement on the *near-null* comparisons is what matters for Section 6, and Gemma covers only 6 of the 19 zero-data cells.
- The 0.5 threshold on $P(\text{yes})$ is an analytic fork. Using the continuous score (or a threshold calibrated per judge) would add power and remove the fork. Please report a threshold sensitivity analysis.

### W3. The headline "never beats a plain embedding" is contradicted by the paper's own few-pair results (Section 6 "With one to five pairs", Abstract, Conclusion)

The few-pair section reports four things:
- 6 of 54 structure-vs-mean comparisons have uncorrected $p<0.05$, and all 6 are positive. The binomial tail $P(X\ge 6\mid n=54,p=.05)\approx 0.052$, and the chance that 6 null hits are all positive is $0.5^6\approx 0.016$.
- 1 comparison survives Holm correction.
- 16 of 16 seed-averaged differences are positive.
- The text concedes "a benefit of a point or two at one or two pairs".

These comparisons share baselines, so a naive sign test overstates the evidence. Even so, 16 positive averages out of 16 is not what a null looks like. A structure prior that significantly beats the mean after Holm correction, in even one cell, falsifies the literal claim "never beat a plain character embedding" in the abstract and the conclusion's "it never beats a plain embedding". The honest summary is: "a small positive effect (≤ 2 points) in the 1–2 pair regime, gone by 5 pairs, and no detectable effect at 0 pairs". That is also a more interesting finding. Note also that a 1–2 point real effect lies inside the ±3 margin of W1. The margin is wide enough to absorb the one effect the paper actually detected.

### W4. Non-significance after Holm is presented as equivalence in Section 5, which reverses the logic used in Section 6 (Section 5, Abstract)

Section 6 rightly insists on equivalence bounds for nulls. Section 5 does not apply the same standard:
- "Pinyin substitution with LoRA recovers names *as well as* the new embeddings (54% vs. 53%; not significant after correction)."
- On name-only sentences the two "tie" (31.8% vs. 30.7%).
- "Components restore the frozen level (0.0 points ..., +0.6 ..., neither significant)."
- The abstract says "fine-tuning without new embeddings changes nothing".

Holm correction makes non-significance *easier* to obtain, so using a corrected p > .05 to support a tie is backwards. Each tie needs an interval and a margin, as in Table 4. Worse, "changes nothing" is contradicted by Table 2: LoRA alone on Traditional Mandarin with NLLB-600M goes 10.6% to 13.8%, starred as significant. The text itself acknowledges "at most +3.2 points". Table 1 also shows LoRA alone moving content words 49% to 46% on NLLB-3.3B. These are small changes, but they are not "nothing".

### W5. Training-seed variance is under-sampled and kept out of every interval (Section 5 "Robust across seeds", Tables 1, 3, 4)

- **Three seeds are too few.** Three seeds give an SD estimate with 2 degrees of freedom. The 95% CI for a true SD runs from about 0.5× to 6× the sample SD, so "the largest SD is 2.0 points on names" does not bound seed variance. "Changes no comparison" with n = 3 has essentially no power to detect a reversal.
- **Seed SDs are comparable to the effects being called ties.** An SD of 2.0 on names is the same size as the gaps described as ties or "nearly as well" (pinyin+LoRA vs. emb+LoRA names, 1 pt; frozen vs. LoRA embeddings names, 6 pt).
- **Single runs are not labelled.** Tables 1 and 2 appear to report single training runs. If so, please say which seed and report the seed mean ± SD next to each cell. Do the bootstrap CIs and Holm stars include seed variance? It appears not; they condition on one trained model. Section 6 also conditions on one trained model and, for most cells, one held-out split. Split replication appears to exist only for the radical prior.
- **Seed-averaged cells are tested as if seeds did not exist.** In Table 3, the 5-pair cells are "mean of 3 seeds", but stars come from a sentence-level paired bootstrap. Was the bootstrap run on seed-averaged per-sentence scores? If so, the test ignores between-seed variance. A hierarchical bootstrap that resamples seeds then sentences (or characters), or a mixed model with seed as a random effect, is the appropriate tool (cf. Clark et al., 2011 on optimizer instability in MT).

### W6. Sentence-level clustering in Section 5, and the cluster definition in Section 6 (Section 4 "Metrics and statistics"; Appendix "Statistical testing")

- **Section 5 ignores character and document clustering.** Section 5's bootstrap resamples sentences. But targets are clustered by unknown character (the same name or character recurs across news sentences of the same document and story) and by document (WMT news is document-level). The paper itself shows character clustering inflates SEs by about 1.17× in Section 6. In the main remedy comparisons, recurrence of a few high-frequency names (e.g., the same person across a WMT document) could make the effective n much smaller than 1,914. Again, this does not threaten the 25-point effects. It does matter for the small COMET deltas (+0.008, starred), the pinyin/embedding "ties", and the 3-point breadth effects.
- **Section 6 assigns clusters crudely.** "Each sentence assigned to its first held-out character" is not a correct cluster bootstrap when sentences contain several held-out characters. A sentence's outcome depends on *all* of them, because the judge requires all marked characters correct. Options: (a) two-way/multiway clustering (Cameron, Gelbach & Miller 2011), (b) a character-level outcome, or (c) restricting to single-held-out-character sentences as a sensitivity check. As implemented, the 1.17 ratio is probably an underestimate.
- **Two p-value methods are mixed.** The "coverage" comparisons use a normal approximation to the bootstrap SE, and the others use a percentile bootstrap. With 10,000 resamples the difference rarely matters, but why the split?

### W7. Forking paths: the set of priors, families, and subsets looks curated (Section 6, Appendix "Statistical testing")

- **Many unpreregistered choices.** The structure arm has several forms: IDF-weighted radical mean, three ridge feature sets ("components with the Kangxi radical, stroke count, or a rendered glyph"), component embeddings, frozen vs. LoRA, three subsets (all/name-only/other), 0/1/2/5/50 pairs, three judges' worth of scoring, and multiple splits. Holm families are defined narrowly ("within model and split, over subsets"; "within model and budget"). That is defensible, but with this many families the paper-wide false-positive and false-negative rates are uncontrolled, and the choice of family scope directly determines which effects are "significant".
- **The equivalence family is open.** There is no stated analysis plan for the equivalence tests: margin, α, which cells, which judge. Were other initializations (e.g., semantic or gloss-based priors) tried and not reported? A reader needs to know the full set of priors evaluated in the zero-data design. A *positive control* would also help: a non-structural prior that the design detects as better than the mean. Pinyin works only on the name-only subset. Without such a control, "no difference" cannot be separated from "insensitive design".
- **Gemma is reported selectively.** For components in the zero-data condition, the paper reports "NLLB-600M 6.6% to 4.5%, p = 0.040 under Gemma". This is the one judge and model where the result is significant. Is that p-value Holm-corrected? What is the Qwen-judge p? Mixing judges inside one sentence to find a significant result is a forking path.

### W8. The external validity of "characters with no data" is narrow (Section 6)

The held-out characters are drawn from "test-set unknown characters that have mined pairs", i.e., characters with ≥ 5 WMT19 occurrences. Characters with genuinely no data are rarer and may differ systematically. For example, rare characters are more likely to be regular phono-semantic compounds, where structure should help most. The design therefore tests structure on characters for which structure is least likely to matter. The 30% hold-out also removes 30,347 training pairs, which changes the trained neighbourhood that the ridge regressions learn from. Please characterize the held-out set (frequency, compound type, radical regularity) and compare it with the truly unseen test characters.

### W9. Smaller claims that do not match the numbers

- "The new embeddings roughly double the judged rate" (Section 5). True for NLLB-600M (10.6 to 24.4, 9.5 to 18.2). For NLLB-3.3B in the same table the ratios are about 1.5× (20.3 to 30.5) and about 1.6× (15.3 to 25.1).
- "Qwen2.5-1.5B ... already beats every remedy (31.1%)" vs. 26.9%. No test is reported for this comparison, and the sizes of the Gemma differences are not given.
- "The radical initializations ... slightly worse on NLLB-600M (names −3.0 pt)". Table 3 also stars content words for the radical prior on NLLB-600M (57% vs. 61%, −4 pt). That cell is not mentioned, and it goes against "never better", not for it.
- The +25.1 pt content-word gap is reported twice, against two different comparators: LoRA alone, and pinyin+LoRA. Both comparators are 46%, so this is arithmetically plausible. Please confirm that these are separately computed statistics, since identical values from different comparisons are a common macro-reuse bug.
- MDE values (1.8 / 2.8 points). Please state the power (80%?), the α, and whether the MDE accounts for Holm correction. With Holm over 19 cells the operational MDE is larger.

## Questions

1. How was the ±3-point margin chosen, and when? Can you report the oracle (trained-row) vs. mean-row gap on the held-out characters, and restate the margin as a fraction of that headroom?
2. Which split does Table 4 show? Please list all 19 zero-data cells: model × split × prior, with the 90% CI used for the equivalence decision.
3. Were initializations other than those in Tables 3/4 evaluated in the zero-data design (e.g., gloss- or meaning-based priors)? If so, what were the results? Did any prior beat the mean significantly? That would be the positive control the design needs.
4. Do the bootstrap intervals in Tables 1–4 include training-seed variance? For seed-averaged cells, what exactly was resampled?
5. What is the distribution of sentences per unknown character, and per document, in the 1,914-sentence NLLB set? How do the Table 1 CIs change under a character-clustered or document-clustered bootstrap?
6. In the zero-data condition, how many sentences contain more than one held-out character? How sensitive are the results to restricting to single-held-out sentences?
7. For the few-pair section, what is the joint evidence across the 16 seed-averaged positive differences, e.g., a random-effects meta-analytic estimate with CI? Does it exclude zero?
8. Will the human evaluation include held-out-character (zero-data) items? Without them, the structure claims rest entirely on the LLM judge.
9. Is the Gemma p = 0.040 (components, zero-data, NLLB-600M) Holm-corrected? What is the Qwen-judge p for the same comparison?
10. How was the ridge regularization strength selected? Was it selected without using the evaluation sentences?

## Missing references

- Clark, Dyer, Lavie & Smith (2011). *Better Hypothesis Testing for Statistical Machine Translation: Controlling for Optimizer Instability.* ACL. Directly relevant to W5.
- Koehn (2004). *Statistical Significance Tests for Machine Translation Evaluation.* EMNLP. The paired bootstrap used throughout.
- Dror, Baumer, Shlomov & Reichart (2018). *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing.* ACL.
- Card, Henderson, Khandelwal, Jia, Mahowald & Jurafsky (2020). *With Little Power Comes Great Responsibility.* EMNLP. On power and MDE for NLP comparisons.
- Schuirmann (1987). *A Comparison of the Two One-Sided Tests Procedure and the Power Approach for Assessing the Equivalence of Average Bioavailability.* J. Pharmacokinetics and Biopharmaceutics. The TOST procedure behind the "90% CI inside margin" rule.
- Lakens (2017). *Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses.* Social Psychological and Personality Science. On justifying equivalence margins (smallest effect size of interest).
- Holm (1979). *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics.
- Cameron, Gelbach & Miller (2011). *Robust Inference with Multiway Clustering.* Journal of Business & Economic Statistics. Relevant to multi-character sentences (W6).
- Panickssery, Bowman & Feng (2024). *LLM Evaluators Recognize and Favor Their Own Generations.* NeurIPS. Relevant to the self-preference argument for the Qwen judge scoring Qwen outputs.

## Scores

- **Soundness: 3 / 5.** The central remedy claim (new embeddings > LoRA alone; pinyin = names only) is well supported. The structure claims, which are the paper's distinctive contribution and its title, rest on an unjustified margin, an unvalidated noisy judge, single-run conditioning, and a few-pair result the headline contradicts.
- **Excitement: 3 / 5.** Vocabulary extension for `<unk>` characters is a standard remedy, so the remedy comparison is useful but unsurprising. A properly bounded negative result on structure would be valuable to the Chinese NLP community. In its current form it is not yet a bound.
- **Overall: 3 (Findings).**
- **Confidence: 4 / 5.** I checked the statistical claims carefully against every table. I am less expert on Chinese-specific linguistic details.

## What would raise my Overall by one point

To reach 4, do the following:
1. Justify the equivalence margin before looking (or re-derive it from an external anchor such as a fraction of the oracle trained-row gain). Report all zero-data cells under it, including a positive-control prior that the design can detect.
2. Rewrite the abstract and conclusion to match the evidence: "no detectable effect with no data, a ≤ 2-point effect at 1–2 pairs that vanishes by 5", not "never beats" and "equivalent within 3 points".
3. Replace every "not significant after correction, therefore tie" in Section 5 with an interval-plus-margin statement. Remove "changes nothing".
4. Use ≥ 5 seeds for the main and zero-data comparisons, with a hierarchical (seed × character) bootstrap.
5. Complete the human evaluation, including a held-out-character subsample, so that the judge's error rate, and therefore its attenuation of the equivalence tests, can be quantified.

Items 1–3 alone would move me to 3.5. All five would move me to 4.
