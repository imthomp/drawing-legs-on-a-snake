# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: an LLM-based MT researcher who considers closed-vocabulary encoder-decoder MT a legacy topic.

## Paper summary

The paper looks at Chinese characters that closed-vocabulary MT models (NLLB-200, M2M-100, opus-mt) map to `<unk>`. NLLB has tokens for only 3,719 CJK characters, and 32% of sentences in pooled WMT20/21 + FLORES+ test sets contain at least one character it cannot read. On the Chinese source side, the authors compare several remedies on the same mined WMT19 pairs:
- LoRA alone with `<unk>` kept;
- pinyin substitution;
- radical/component decomposition, with and without trainable component embeddings;
- vocabulary extension: one new embedding row per missing character, trained with the model frozen or jointly with LoRA.

Evaluation separates name targets (pinyin-romanizable reference words) from content-word targets (CC-CEDICT glosses found in the reference). It adds two LLM judges (Qwen2.5-32B, Gemma-2-27B) and reports COMET/MetricX.

The main positive finding: new embeddings help both names and words (NLLB-3.3B names 16%→53%, words 49%→71%, judge 16.4%→26.9%). Pinyin helps only names, and LoRA without new rows does nothing. The main negative finding: character structure (radical-based initialization, component embeddings, ridge-predicted embeddings from components, strokes or glyphs, whole-input decomposition) never beats a plain mean-initialized embedding. For characters with no data, it is equivalent to the mean within ±3 points under a character-clustered bootstrap.

A byte-fallback LLM (Qwen2.5-7B, zero-shot) beats every remedy (judge 47.3%; names 73%, words 83%), and so does Qwen2.5-1.5B. The authors release 1,989 affected sentences with targets. The human evaluation (Section 7) is pending.

## Strengths

1. **Careful controls.** LoRA-with-`<unk>` isolates the embedding from the fine-tuning. Shuffled-pinyin initialization separates "the right reading" from "any pinyin". The shuffled-label erasure control (Appendix A) is better practice than most probing papers follow. Byte and random-index inputs serve as information-free baselines for whole-input decomposition. Together these make the negative structure result more credible than the usual "not significant" claim.
2. **Bounded null result.** For zero-data characters, the paper does a character-clustered bootstrap (it notes that this widens CIs about 1.17×), states a TOST-style margin, reports minimum detectable effects (1.8 overall, 2.8 on name-only), and is honest about the small, non-robust few-pair effect (Section 6, "With one to five pairs"). This is what a negative result should look like.
3. **Names vs. words.** Splitting names from content words is principled (it follows Sennrich et al. 2016). It produces the paper's cleanest qualitative finding: pinyin carries sound but not meaning (Table 1, 54% vs 53% names, 46% vs 71% words).
4. **Deployment property.** Unaffected sentences stay byte-identical (378/378). This is a real and verifiable guarantee for anyone patching a deployed model.
5. **Candid framing.** The paper reports that the LLM wins, checks contamination with WMT24++, and states the limitations plainly. I appreciate that it does not oversell.

## Weaknesses (most serious first)

**W1. The motivation does not survive the paper's own LLM results, and the ACL-relevance case is never made.** The introduction says closed-vocabulary models "remain cheap to run and widely deployed", but gives no evidence for either claim: no deployment statistics, no latency/throughput/memory comparison, no cost-per-sentence numbers. Section 5 ("The byte-fallback reference") then undercuts the cost argument directly. Qwen2.5-1.5B, which is *smaller* than NLLB-3.3B, beats every remedy on NLLB-3.3B (31.1% vs 26.9% judged), and Qwen2.5-3B reaches 37.7%. Only NLLB-600M plausibly stays in a cheaper regime than any LLM that beats it, and there the best remedy reaches 17.6% while Qwen2.5-0.5B gets 13.5%. That is a thin window. The Conclusion admits "where a model can be replaced, that is the stronger fix". So the practical audience is people who (a) cannot replace NLLB, (b) can still retrain embeddings, and (c) care about Chinese source text. The paper needs to show this audience exists and matters: name concrete deployment constraints such as on-device use, licensing, or 200-language coverage from a single model, and quantify the speed/memory gap. Otherwise the main positive contribution, applying a standard vocabulary-extension remedy (which the paper says is standard in Section 2, "Vocabulary extension"), is an engineering note about a legacy model family.

**W2. The LLM comparison is a single zero-shot point, not an investigation. The interesting LLM-era question is left untouched.** Concretely:
- (a) *Only one LLM family, zero-shot, generic prompt.* There is no few-shot prompting, no MT-specialized LLM (e.g., Tower, ALMA), no frontier API model, and no LLM given the same mined pairs. Because the LLM wins anyway, this does not threaten the ordering. But it means the paper cannot say *how large* the gap really is, or whether the remedy story changes for LLMs.
- (b) *The self-preference argument is not valid as stated.* The primary judge (Qwen2.5-32B) shares a family with the winning system (Qwen2.5-7B). The paper argues that "the Gemma judge rates Qwen even higher" (Section 5). But Gemma accepts about 2.0× as often across the board (Section 4, "LLM judges"), so comparing absolute rates across judges says nothing. In relative terms the Qwen-system advantage over the best NLLB remedy is about 1.76× under the Qwen judge (47.3/26.9) and about 1.65× under Gemma (78.2/47.3). That is mildly *smaller* under the out-of-family judge, which is what self-preference would predict. The WMT24++ lead "+21.0 points, +34.6 under Gemma" has the same problem. The dictionary-based targets (73%/83%) do support the ordering independently, so the conclusion probably holds, but the stated argument should be replaced. Options: compare odds ratios or per-item agreement, add a third judge from a family that is neither Qwen nor Gemma, or swap in a non-Qwen system LLM.
- (c) *The missing LLM-relevant analysis.* Byte fallback does not "solve" rare characters; it moves the problem. A character split into 3 UTF-8 byte tokens is also rarely seen in training. Section 3 says that none of five LLM tokenizers "has this gap", but it never reports how many of NLLB's 3,000+ missing characters are single tokens in Qwen's vocabulary and how many are byte-split. It also never asks whether Qwen's accuracy differs between the two groups. That analysis would connect the paper to current tokenizer work (and to the structure question: does structure help where an LLM falls back to bytes?). It would also give ACL a reason to care. As written, the LLM appears only as a ceiling.
- (d) *Hybrid systems are not tested.* The obvious deployment answer is to route only the 32% of affected sentences to a small LLM, or to have an LLM post-edit the `<unk>`-bearing NLLB output. Either one probably dominates the frozen fix on accuracy while keeping most traffic on NLLB. Without this baseline, the claim that the frozen fix is the right tool for people who cannot replace their model is incomplete.

**W3. The dictionary-free evidence depends on uncalibrated judges whose absolute numbers do not match the targets. The pending human evaluation is therefore load-bearing.** The judges were added "because the targets lean on pinyin and a dictionary" (Section 4). Yet:
- The two judges agree only moderately (κ 0.40–0.52).
- Gemma's accept rate is about double Qwen's.
- Judged rates are far below target rates for the same systems. Qwen2.5-7B recovers 73% of names and 83% of content words but has only 47.3% of sentences judged correct. The best NLLB remedy recovers 53%/71% but gets 26.9%.

Part of this comes from the all-must-pass rule (Appendix B), but the paper does not break it down. Qwen-judge "ties" on name-only sentences (31.8% vs 30.7%) and the 0-of-19 null in Table 4 are both measured with this instrument. The red [PENDING] box (Section 7) is supposed to calibrate both judges. Without it, the paper has no evidence about what a "judged-correct" point means, which matters a great deal for the ±3-point equivalence claim, since that margin is stated in judge points. My scores treat the human evaluation as absent. If it comes back with high agreement and good judge calibration, I would raise Soundness by about half a point.

**W4. The content-word target is weak.** The untouched opus-mt gets 75% on content words (Table 5, appendix) while recovering only 4% of names, and the untouched NLLB-3.3B gets 49% on words while the character is literally `<unk>`. A target that a model hits about half the time without seeing the character mostly measures whether the gloss is predictable from context. It does not measure whether the character was read. Because "glosses that occur in the reference" are kept as targets, the set is also biased toward literal translations. The headline word gains (+22 to +25 points) are probably real, but the paper should report the content-word rate on targets where the untouched model fails, or a context-only baseline (mask the character in the *source* of a strong model). Otherwise the denominator is inflated with easy items.

**W5. Novelty is limited, and the strongest claims concern techniques the field has largely abandoned.** Vocabulary extension with frozen transformers (Artetxe et al. 2020) and smart initialization (WECHSEL, FOCUS, ZeTT) are established, and the paper says so. The novel content is (i) the names-vs-words split and (ii) the negative structure result. (ii) is careful, but its scope is narrow: source side only, Chinese only, embedding-level injection into models that never saw sub-character units. The Limitations section excludes the settings where structure was claimed to help (from-scratch training, glyph/pinyin added during pretraining). "Structure does not help when retrofitted into a pretrained closed-vocabulary model" is a useful Findings-level result. The title and the Conclusion ("the field's recurring answer is drawing legs on a snake") overreach relative to that scope.

**W6. The benchmark is defined by legacy tokenizers and drawn from contaminated public sets.** The 1,989 sentences are "affected for at least one of the 4 models". For any byte-fallback LLM every sentence is unaffected, and the sources (WMT20/21, FLORES+) are almost certainly in LLM pretraining data. Reframed as a rare-character translation benchmark with name/word targets (ideally with a post-cutoff portion like the 338 WMT24++ segments), it would have lasting value. As released, it mainly measures closed-vocabulary gaps.

**W7. Smaller issues.**
- Generation into Chinese is excluded because the new ids are masked from the output. For LLM-era Chinese MT, the target side is at least as important.
- Seeds: the main remedies use only 3 seeds, the max SD is 2.0 points on names, and the Qwen system is a single greedy run.
- Section 5, "Pinyin gets names, not words": "+25.1 pt below the new embeddings" has a sign/wording problem.
- Section 6: the pinyin-initialization cosine "(-0.01)" should be written as "median cosine −0.01".
- Table 3: the Qwen row "42.6% (zero-shot)" spans all columns but refers only to WMT24++, which is easy to misread.
- Table 5 (appendix) has an empty `\midrule` row before `\bottomrule`.
- The NLLB-1.3B model used only for zero-data experiments shows up without being introduced in Table 1.

## Questions

1. For the roughly 3,000 characters NLLB maps to `<unk>`, how many are single tokens in Qwen2.5's vocabulary and how many are split into bytes? Does Qwen's name/word accuracy differ between the two groups?
2. What do the judge results look like as relative effects (odds ratios) or per-item agreement between the two judges on the Qwen-system vs. NLLB-fix comparison? Can you add a judge from a third family?
3. What is the throughput/memory/latency of NLLB-600M and NLLB-3.3B, with and without the fix, against Qwen2.5-0.5B/1.5B on the same hardware? Who concretely cannot switch?
4. Did you try routing only affected sentences to Qwen2.5-1.5B, or LLM post-editing of NLLB output? How do they compare with the frozen fix?
5. What is the content-word recovery rate restricted to targets the untouched model misses? What is the rate of a "character-deleted source" control?
6. Why is the judged rate so much lower than the target rates for the same system (Qwen-7B: 47% judged vs 73%/83%)? How much of the gap comes from the all-marked-characters-must-pass rule versus judge strictness?
7. Does the ±3-point equivalence margin correspond to anything meaningful once the judges are calibrated against human labels?
8. Would Qwen2.5-7B with a few-shot prompt, or fine-tuned on the same mined pairs, close the remaining name gap?

## Missing references

- Hendy et al. 2023, "How Good Are GPT Models at Machine Translation? A Comprehensive Evaluation" (arXiv 2302.09210).
- Jiao et al. 2023, "Is ChatGPT a Good Translator? Yes With GPT-4 As The Engine" (arXiv 2301.08745).
- Xu et al. 2024, "A Paradigm Shift in Machine Translation: Boosting Translation Performance of Large Language Models" (ALMA, ICLR 2024).
- Alves et al. 2024, "Tower: An Open Multilingual Large Language Model for Translation-Related Tasks" (COLM 2024).
- Kocmi and Federmann 2023, "Large Language Models Are State-of-the-Art Evaluators of Translation Quality" (GEMBA, EAMT 2023). This is directly relevant to the LLM-judge methodology.
- Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (NeurIPS 2023 Datasets and Benchmarks).
- Panickssery et al. 2024, "LLM Evaluators Recognize and Favor Their Own Generations" (NeurIPS 2024). The paper needs this one, given the Qwen-judges-Qwen setup.
- Petrov et al. 2023, "Language Model Tokenizers Introduce Unfairness Between Languages" (NeurIPS 2023). Relevant to byte fallback and per-language tokenizer coverage.
- Guerreiro et al. 2024, "xCOMET: Transparent Machine Translation Evaluation through Fine-grained Error Detection" (TACL 2024). A span-level learned metric fits the "sentence metrics barely move" problem better than COMET-22.
- Kudo and Richardson 2018, "SentencePiece" (EMNLP 2018 demo). This is the origin of the byte-fallback setup the paper relies on.

The paper currently has no related work on LLM-based MT at all.

## Scores

- **Soundness: 3/5.** The core experiments are well controlled and the null result is properly bounded. But the dictionary-free evidence relies on uncalibrated judges with moderate agreement (human evaluation pending), the self-preference argument is invalid as stated, and the content-word target is inflated with context-predictable items.
- **Excitement: 2/5.** The positive finding applies a known remedy to a model class that the paper itself shows a smaller LLM beats. The negative structure result is careful but narrow, and the LLM-relevant version of the question is not asked.
- **Overall: 2.5/5** (borderline Findings).
- **Confidence: 4/5.**

## What would raise my Overall by one point

Turn the LLM comparison from a ceiling into a contribution, and make the deployment case concrete:
1. Analyze Qwen's (and ideally a second LLM family's) accuracy on the missing characters split by single-token vs. byte-split, and test whether structure or extra data helps there.
2. Add the routing / LLM-post-editing baseline, plus a cost/latency table showing a real regime where the frozen NLLB fix beats all LLM-based alternatives.
3. Fix the self-preference argument (relative effects or a third-family judge) and finish the human evaluation, showing that the judges are calibrated well enough for the ±3-point equivalence claim.

With 1 and 2 plus a completed human evaluation, this would be a solid main-conference paper about tokenizer coverage gaps across both model classes, not a retrofit note for NLLB.
