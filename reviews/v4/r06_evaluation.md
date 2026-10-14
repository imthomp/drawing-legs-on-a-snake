# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: MT evaluation (metrics, LLM-as-a-judge, human evaluation protocols)

## Paper summary

The paper studies Chinese characters that closed-vocabulary pretrained MT models (mainly NLLB-200) map to `<unk>`. It reports that 32% of WMT20/21 and FLORES+ sentences contain at least one such character, and releases the affected sentences as a benchmark with name and content-word targets. It compares remedies on held-out affected sentences: LoRA alone, pinyin substitution, component decomposition, and vocabulary extension with one new embedding per missing character. Evaluation uses two targeted metrics (pinyin-matched name recovery, and CC-CEDICT content-word glosses that appear in the reference), a Qwen2.5-32B "dictionary-free" binary judge, and COMET-22/MetricX-24. The main claims are: (i) new embeddings help names and content words, while pinyin helps only names and LoRA alone does nothing; (ii) character structure never beats a plain embedding; (iii) for characters with no training data, a mapped-gloss-plus-pinyin initialization improves judged accuracy. The human evaluation (§8) is pending.

## Strengths

- **The problem is real and well measured.** §3 is clean and useful: 3,719 of 27,584 CJK characters, 32% of sentences affected while only 3.2% of characters are, and coverage counts across five MT tokenizers. The benchmark, which pairs per-model unknown-character sets with targets, gives later work a test that sentence-level metrics cannot.
- **The authors recognize that sentence-level metrics cannot show this effect** and build targeted measures. They separate names (transliteration) from content words (translation), which is the right analysis and is grounded in Sennrich et al. (2016).
- **The circularity is disclosed and partly tested.** §7 reports a raw-gloss initialization that raises the dictionary-based content-word metric by +18.5 points while the judge moves only +3.8 (p = 0.052). This is an honest and informative stress test of their own metric, and many papers would have left it out.
- **The main remedy result is strong and consistent across measures.** For new embeddings vs. LoRA alone on NLLB-3.3B, names go 16% → 53%, content words 46% → 71%, the judge 16.1% → 26.9%, and MetricX +0.31. All measures move the same way, the effect holds across seeds (§5), and it holds in Traditional script and on WMT24++ (Table 2). I believe this result regardless of the judge concerns below.
- **The controls are good.** Shuffled pinyin and shuffled mapped gloss rule out "any non-mean vector helps" (Tables 3, 4). Erasure is run against shuffled-label subspaces (App. A). Holm families are documented (Table 18).
- **The contamination check is sensible.** WMT24++ postdates Qwen2.5 and controls the byte-fallback comparison.

## Weaknesses (most serious first)

1. **The judge prompt in the appendix does not match the judge described in the paper, so the main "dictionary-free" measure cannot be reproduced.** §4 describes a single-output binary judge: Qwen2.5-32B sees the source "with the unknown characters marked", the reference and one output, answers whether the marked words are conveyed correctly, and counts a sentence as correct if P(yes) > 0.5. Appendix B ("Judge prompt", lines 736–768) instead prints a pairwise A/B prompt. That prompt asks for 1–5 adequacy and fluency scores for two candidates plus a Winner, contains no marked spans, contains no yes/no question, and "the baseline is shown as A or B at random". It looks like the prompt behind Table 13 (pairwise judgments on the decomposition grid). Every judge number in Tables 1, 2, 4, 5 and 6 and Figure 1 therefore comes from a prompt the reader has not seen. Several other details are also missing:
   - how the unknown characters are marked;
   - whether the judge is told which words are names;
   - how P(yes) is computed: the "yes" token alone or summed over variants, and whether it is renormalized over {yes, no};
   - the judge's temperature and chat template;
   - how a sentence with several marked spans is scored.

   For a paper whose central methodological move is "we add a judge that uses neither [resource]", this is the most serious problem. It is fixable, but it has to be fixed.

2. **The judge has no validation of any kind, and the paper's claims lean on it most exactly where the other metrics are compromised.** The judge is the only evidence for the §7 zero-data claims (Table 4, Figure 1, Table 5). It is also the stated arbiter wherever dictionary-based initializations are involved (Limitations, lines 470–471). Yet:
   - **Validity.** There is no judge–human agreement, not even a small author-annotated sample. "The judge is strict in absolute terms" (line 200) is asserted without evidence, and the calibration it promises is deferred to the pending §8.
   - **Agreement with the targets.** The judge's relation to the paper's own targets is unreported, even though it can be computed now on the same items. Qwen2.5-7B recovers 73% of names and 83% of content words but is judged correct on only 47.3% of sentences (Table 1). The untouched NLLB-3.3B scores 49% on content words but 16.4% on the judge. Is this strictness, a conjunctive all-spans-correct rule, or noise? A per-item confusion matrix (judge vs. name target, judge vs. content-word target) and Cohen's kappa would answer this immediately.
   - **Threshold and calibration.** P(yes) > 0.5 is arbitrary for an uncalibrated model. Several key contrasts are small in absolute terms. Examples: mapped gloss +3.8 on non-name sentences (p = 0.052); weighted 2:1 vs. mean on NLLB-3.3B split 2, words +1.6; Traditional NLLB-3.3B +3.5 (n.s.). These could depend on the threshold. Please report mean P(yes), a threshold sweep (e.g., 0.3/0.5/0.7), or an AUC-style comparison.
   - **Prompt sensitivity.** Only one prompt and one judge model are used. Table 13 itself shows that judges differ (Llama-3.1-8B "often picks a winner between identical translations"), which is a reason to expect sensitivity, not robustness.
   - **Judge competence.** No evidence is given that Qwen2.5-32B correctly reads and glosses the rare characters it is judging. These are by construction rare, many are name characters, and Table 2 adds Cantonese and Traditional-script sources. A simple check: ask the judge for the reading and meaning of each marked character and score that against CC-CEDICT.

3. **Self-preference and model-family bias are not addressed. This matters for the byte-fallback comparison and for the conclusion that "the remaining gap is not representation alone" (§9).** A Qwen2.5-32B judge scores Qwen2.5-7B outputs (47.3% judged correct; 42.6% on WMT24++). LLM judges are known to favor outputs from their own family through shared style, romanization conventions and phrasing. Qwen also gets the largest COMET gain (+0.041), so the direction of the comparison is probably right. But the size of the gap to NLLB with new embeddings (26.9%), which drives the closing claim, is judged by a related model. Please re-judge at least Table 1 and Table 2 with a judge from another family (e.g., Llama-3.x-70B, Gemma, or an API model). Also report whether the remedy ranking and the Qwen gap persist. The same applies to length and style: pinyin-input outputs contain romanized fragments, and new-embedding outputs may be longer or shorter. Report output-length differences by system and whether the judge's acceptance correlates with length after controlling for the system.

4. **The two targeted metrics are weaker and more lenient than the text implies, and they are partly aligned with the remedies they evaluate.**
   - **Name recovery (§4) is a per-syllable-word exact match.** A target counts if the output contains a reference word that segments into pinyin and includes one reading of an unknown character. Table 11 shows the leniency: the reference has "Xue Zhaofeng" and the new-embedding output has "Xue Zhifeng". If 薛 is the unknown character, this counts as a recovered name although the person is misnamed. The metric also gives a mechanical advantage to every method that injects the pinyin string: pinyin substitution emits exactly the syllable being matched, and pinyin initialization is built from the model's embedding of that syllable. So "pinyin recovers names as well as new embeddings" (54% vs. 53%) is partly guaranteed by how the metric is built. Please report full-name exact match (all syllables of the reference name), and report how often pinyin-input outputs contain the target syllable in a non-name or garbled context.
   - **The content-word metric has a high and model-dependent floor.** Untouched NLLB-3.3B scores 49%, and untouched opus-mt scores 75% (Table 7), on words containing characters these models literally cannot read. Two likely causes:
     - the target comes from the longest CC-CEDICT entry containing the character, so the known co-characters of that entry often supply the gloss;
     - glosses that happen to appear in the reference are biased toward frequent, context-recoverable English words.

     The metric therefore mostly measures something other than whether the unknown character was understood. Please report the metric restricted to single-character entries, or to targets whose glosses cannot be produced from the other characters of the entry, and report the floor obtained when the unknown character is replaced by a random known character.
   - **The circularity reaches beyond the raw-gloss case.** The body still reports dictionary-metric gains for the gloss-based initializations: "+14.4 names and +9.1 content words" (§7, lines 392–394). Given the authors' own +18.5 vs. +3.8 demonstration, those +9.1 points cannot be read as evidence and should be removed from the body or explicitly flagged as uninterpretable. More generally, the content-word metric is computed from glosses that occur in the reference. It is therefore reference-anchored, as the judge is, and the two are not independent pieces of evidence: both reward reproducing the reference's lexical choice. The phrase "confirms this without a dictionary" (§5) overstates how independent they are.

5. **The §7 zero-data claims rest on small judge effects over small subsets, with the 2:1 weighting selected using the same judge.** The name-only subset has 143 sentences, so one sentence is 0.7 points, and the overall base rates are 6.6–11.9%. The weighted 2:1 ratio was chosen "after seeing the equal-weight results on the first split" (Limitations), presumably on judge scores. Confirmation on two new splits and on NLLB-1.3B helps. However, the new splits reuse the same test sentences with a different partition of held-out characters, so they are not independent test data. In Table 5, NLLB-3.3B split 2 shows words +1.6 (n.s.), Traditional NLLB-3.3B is n.s., and opus-mt, M2M and MADLAD are n.s. The abstract's "improves judged accuracy on every held-out split of the NLLB models" is technically true of the overall column only. Please state it that way, and consider a pre-registered test on a fresh test set, such as WMT24++ or WMT22/23 zh-en.

6. **COMET and MetricX are reported but contribute almost nothing, and the paper does not show what they are or are not sensitive to.** I agree with the authors that sentence-level metrics "barely move". Unknown characters are 3.2% of characters, and the main fix changes COMET by +0.009. But the paper should say what such deltas mean and should not use them as corroboration ("MetricX agrees", §5).
   - COMET is known to be largely insensitive to named-entity and number errors. A system that gets every name wrong can therefore score close to one that gets them right.
   - Per-sentence ΔCOMET restricted to sentences where the targets change would be informative. So would a contrastive test: corrupt the name or word span in the reference-matching output and measure the COMET/MetricX drop.
   - Without this, the reader cannot tell whether +0.009 is "small because the span is small" or "small because the metric ignores the span".
   - Relatedly, the whole-input results (Table 10, −0.33 to −0.52 COMET) mostly measure catastrophic failure rather than any fine distinction, which is fine, but the paper should say so.

7. **The planned human evaluation (§8) is too small to settle the contested comparisons and uses an annotator pool that is not well suited to rare characters.** I discuss this under "What the human evaluation needs" below. In short:
   - 50 items per target type and 50 zero-data items cannot detect the 5–7 point differences that carry the claims;
   - two of the three annotators are L2 Mandarin speakers judging characters selected for being rare;
   - Qwen2.5-7B outputs are not included, so self-preference cannot be checked;
   - "calibration against the majority label" on 150 items gives very wide confidence intervals.

   As submitted, §8 is absent. The remedy-comparison claims in §5 survive without it, because the targets, judge and MetricX converge with large effects. The §7 claims do not, because the judge is their only support.

8. **Smaller evaluation-reporting issues.**
   - **Benchmark size.** The abstract says the benchmark has 1,989 sentences, but §3 and Table 1 use 1,914 affected sentences for NLLB. Please explain the difference (a union over models?).
   - **Name-only stratification.** The "name-only" subset is defined by the pinyin-based name targets, so the "dictionary-free" breakdown still depends on the pinyin heuristic.
   - **Test choice.** The judge output is binary and paired, so McNemar or an exact sign test is the natural choice and would make significance on n = 143 easier to interpret than a bootstrap.
   - **Missing bold.** The Table 9 caption mentions "Bold: best name recovery per model", but nothing is bold.
   - **Metric choice.** MetricX-24 is justified only by one recent paper ("strongest metric for Zh→En in Thompson (2026)"). The WMT24 metrics shared task results would be the standard citation.
   - **Reference quality.** Some WMT references are themselves loose (Table 11: 天意 rendered "accidents"). A reference-anchored judge and reference-anchored targets both inherit this. A reference-free judge variant (source + output only) would show how much the reference drives acceptance.

## Questions for the authors

1. What is the exact prompt behind the binary judge in §4? Is Appendix B the wrong prompt, and is Table 13 its true home? How are the unknown spans marked, and how is P(yes) computed?
2. For sentences with several unknown characters, does the judge give one verdict over all marked words? If so, what is the distribution of unknown-character count per sentence, and do remedies differ in how they handle multi-span sentences?
3. What is the per-item agreement (kappa, confusion matrix) between the judge and (a) name recovery and (b) content-word recovery on the same targets? Why does Qwen2.5-7B score 73%/83% on the targets but 47.3% on the judge?
4. Do the Table 1 and Table 4 comparisons survive a threshold sweep on P(yes) and a judge from another model family?
5. What is the content-word metric's floor when the unknown character is replaced by a random known character, or restricted to single-character dictionary entries? Why does untouched opus-mt score 75% on content words it cannot read?
6. Under full-name exact match (all syllables), how do pinyin + LoRA and new embeddings compare?
7. Was the 2:1 weighting selected on judge scores, on the dictionary metrics, or on both?
8. For the human evaluation:
   - May annotators consult a dictionary?
   - What is the Malaysian annotator's language background?
   - Will the item sample be stratified by judge P(yes) so that calibration is estimable across the range?
   - Will Qwen2.5-7B outputs be included?
9. Is the judge competent on the Cantonese and Traditional-script sources in Table 2? Was this checked?

## Missing references

- Amrhein and Sennrich (2022), "Identifying Weaknesses in Machine Translation Metrics Through Minimum Bayes Risk Decoding: A Case Study for COMET" (AACL-IJCNLP). It documents COMET's insensitivity to named entities and numbers, which is directly relevant to §5's ΔCOMET discussion.
- Amrhein et al. (2022), "ACES: Translation Accuracy Challenge Sets for Evaluating Machine Translation Metrics" (WMT). It provides targeted, phenomenon-level metric probing.
- Kocmi et al. (2024), "Navigating the Metrics Maze: Reconciling Score Magnitudes and Accuracies" (ACL). It explains how to interpret small COMET/MetricX deltas.
- Kocmi and Federmann (2023), "Large Language Models Are State-of-the-Art Evaluators of Translation Quality" (EAMT, GEMBA), and Fernandes et al. (2023), "The Devil Is in the Errors: Leveraging Large Language Models for Fine-grained Machine Translation Evaluation" (WMT, AutoMQM). These are the LLM-as-MT-judge precedents and validation practice.
- Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (NeurIPS Datasets and Benchmarks), and Panickssery et al. (2024), "LLM Evaluators Recognize and Favor Their Own Generations" (NeurIPS). These cover position, verbosity and self-preference biases.
- Freitag et al. (2021), "Experts, Errors, and Context: A Large-Scale Study of Human Evaluation for Machine Translation" (TACL). MQM is the natural span-level protocol for the planned human evaluation.
- Alam et al. (2021), "On the Evaluation of Machine Translation for Terminology Consistency", and the WMT21 terminology shared task (Alam et al., 2021). Their exact-match term accuracy metrics are the closest precedent to the content-word metric, including known problems with surface matching.
- Freitag et al. (2024), findings of the WMT24 metrics shared task, as the standard justification for choosing MetricX-24.

## Scores

- **Soundness: 3 / 5.** The main remedy comparison (§5) is well supported because several imperfect measures agree on large effects. The §7 zero-data claims and the size of the byte-fallback gap rest on a judge whose prompt is not reproduced (it conflicts with Appendix B), which has no human validation, and which has an obvious self-preference risk.
- **Excitement: 3 / 5.** This is a useful, practical, well-controlled negative result on sub-character structure for pretrained models, plus a benchmark. The methodological novelty is modest, and the closing finding (a byte-fallback LLM still wins clearly) limits the practical impact.
- **Overall Assessment: 3 / 5 (Findings).**
- **Reviewer Confidence: 4 / 5.** I know the MT evaluation literature well. I checked the tables and appendix carefully, but I did not rerun anything.

## What would raise my Overall score by one point (to 4), in priority order

1. **Fix and fully specify the judge.** Print the actual binary-judge prompt, the span-marking format, the P(yes) computation (token set, renormalization) and the decoding settings. Correct Appendix B, or move it under Table 13.
2. **Validate the judge before the human study, using data you already have.**
   - Give the per-item confusion matrix and kappa of the judge against name recovery and against content-word recovery.
   - Report mean P(yes) and a threshold sweep for Tables 1 and 4.
   - Re-judge Tables 1, 2 and 4 with one judge from another family and one more prompt paraphrase, and report whether the ranking, significance and Qwen gap hold.
   - Run a judge-competence check that the judge can read and gloss the marked rare characters.
3. **Run a properly sized human evaluation designed to calibrate the judge and test the contested contrasts.**
   - **Sample size.** For a paired binary contrast with about 15% discordant pairs, detecting a 7-point difference (e.g., 26.1% vs. 19.0% on non-name sentences) at α = 0.05 with 80% power needs about 240 items per contrast, not 50. The zero-data contrast (about 6 points at a 12% base rate) needs a similar number.
   - **Item selection.** Stratify items by judge P(yes) deciles so that calibration (reliability diagram, ECE) and judge–human agreement (kappa with bootstrap CI) are estimable. At least 300 items are needed to get a kappa CI narrower than about ±0.1.
   - **Systems.** Include Qwen2.5-7B outputs to measure self-preference directly, and pinyin without training as a negative control.
   - **Annotators.** Use L1 Chinese annotators with strong English. Allow and log dictionary lookup, since the characters are rare by design. Label at span level ("is the marked word correctly conveyed: yes / partly / no"), MQM-style if feasible.
   - **Reporting.** Report Fleiss' kappa or Krippendorff's alpha, double-annotate everything (or at least a large overlap), and pre-register the primary contrasts, which the authors already plan to do.
4. **Tighten the targeted metrics.**
   - Add full-name exact match.
   - Restrict content words to targets whose glosses cannot come from the known co-characters, and report the random-character floor.
   - Drop or flag the dictionary-metric gains for gloss-based initializations in the body (§7, "+9.1 content words").
5. **Show what COMET and MetricX can see.** Run a small contrastive test: corrupt the target span in correct outputs and measure ΔCOMET/ΔMetricX, or restrict to sentences where the targets change. Then either justify the sentence-level metrics as corroboration or demote them to the appendix.
6. **Run one fresh-data confirmation of the 2:1 zero-data prior,** e.g., WMT22/23/24++ zh-en with held-out characters, with the weighting fixed in advance.
