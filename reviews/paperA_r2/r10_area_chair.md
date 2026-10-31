# Meta-review (Area Chair, MT and Multilinguality): "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Written before seeing the reviews. Source read: the compiled PDF (identical, by md5, to `latex/main.pdf`), via `latex/main.tex` with the macros expanded.

## Summary

The paper measures how many Chinese characters closed-vocabulary MT models cannot represent. NLLB-200 has 3,719 of 27,584 CJK characters, and 32% of WMT20/21 + FLORES+ sentences contain at least one it maps to `<unk>`. It then compares remedies on the zh->en source side of NLLB-600M/3.3B, opus-mt and M2M-100. The remedies are: LoRA alone, pinyin substitution (with and without LoRA), decomposition into components (with and without new component embeddings), and vocabulary extension (one new embedding per missing character, frozen or with LoRA). Evaluation separates *name* targets (pinyin-matched reference words) from *content-word* targets (CC-CEDICT glosses), and adds two LLM judges (Qwen2.5-32B, Gemma-2-27B) and COMET/MetricX.

Main findings:
1. New embeddings fix both names and words. Pinyin fixes names only, and LoRA without new rows does nothing.
2. The frozen fix leaves unaffected outputs byte-identical.
3. Results hold across seeds, Traditional-script Mandarin and Cantonese, and WMT24++.
4. Character structure never beats a plain (mean-initialized) embedding, whether as an initialization prior, as component embeddings, as ridge-predicted embeddings for zero-data characters (bounded within about ±3 judge points in 17 of 19 comparisons), or as whole-input decomposition.
5. A zero-shot byte-fallback LLM (Qwen2.5-7B, and even 1.5B) beats every remedy.

A benchmark of 1,989 affected sentences with targets is released. The human evaluation section is an unfilled placeholder.

## Key strengths

1. **Careful experimental design and statistics, unusually so.** Remedies are compared on the same mined data. LoRA-alone is the right sanity control, and so is shuffled pinyin for the sound prior. Holm correction is applied within declared families. The zero-data bounds use a character-clustered bootstrap, and the paper reports *equivalence* bounds rather than treating non-significance as a null. The erasure analysis uses a shuffled-label control and says honestly that, without it, the result would have looked causal. Reviewers who value rigor will score this well.
2. **The name/word split is the paper's best idea.** It explains *why* pinyin looks competitive on names (54% vs 53%) but fails on words (25.1 points below the embeddings), with a mechanism (homophone collapse). The split shows up in the dictionary targets and in both judges. The name-only vs other judge subsets are a nice dictionary-free confirmation.
3. **A practically useful, safe recipe.** The frozen fix adds 24M parameters to NLLB-600M (49M to 3.3B), changes no existing weight, and gives byte-identical outputs on all 378 unaffected sentences. Anyone with a deployed NLLB can apply it without regression testing.
4. **Honest framing of the bigger picture.** The paper states up front that Qwen2.5-1.5B already beats every remedy. It addresses self-preference with the Gemma judge and contamination with WMT24++.
5. **Benchmark release.** It enables word-level evaluation of a problem that sentence-level metrics barely register (COMET +0.009).

## Key weaknesses

1. **Limited novelty in the positive result.** Vocabulary extension with new embeddings, frozen or adapted, is standard (Artetxe et al. 2020, among others), and the paper says so. "Give a missing character an embedding and train it on data containing it" is the expected answer. 84% of name targets and 94% of content-word targets occur in the mined training pairs, so the main remedy mostly unlocks data the model could not read. What is new is the careful negative result on structure plus the name/word analysis. That is a narrower contribution than the abstract's ordering suggests.
2. **The byte-fallback result undercuts the motivation.** If a 1.5B open LLM beats every remedy zero-shot, a reviewer will ask why to invest in patching closed-vocabulary models. The paper asserts that these models "remain cheap to run and widely deployed" but never measures it: there is no throughput, latency, memory or cost comparison of NLLB-600M + fix vs Qwen2.5-1.5B. Without that, the practical contribution reads as an epilogue for a fading model class. Expect at least one "limited relevance in 2026" review.
3. **Absolute quality is low and the evaluation is unanchored.** With the best fix, only 26.9% of NLLB-3.3B affected sentences are judged correct by Qwen (47.3% by Gemma). The two judges differ about 2x in accept rate and have kappa 0.40–0.52. The dictionary targets have odd base rates: untouched NLLB-3.3B already "translates" 49% of content words whose key character is `<unk>`, and untouched opus-mt 75%. That suggests many targets can be recovered from context or the other characters of a multi-character entry, which dilutes the metric. The opus-mt drop from 75% to 25–27% on words under pinyin/decomposition + LoRA is large and unexplained. The paper uses the judges "for comparisons, not absolute accuracy", which is defensible, but then every quantitative claim rests on proxies.
4. **The equivalence bounds are measured on a noisy proxy.** The "bounded near zero" claim for structure priors (±3 points) is a bound on a judge whose agreement with another judge is kappa ~0.45. Measurement noise attenuates true differences toward zero, so an equivalence bound on a noisy outcome is weaker than it looks. This is exactly where human calibration matters.
5. **"Never beats" is slightly stronger than the evidence.** With 1–2 pairs per character, 16 of 16 seed-averaged structure-vs-mean differences are positive (up to 1.4 points, 2.1 under Gemma), and 6 of 54 uncorrected tests are significant, all in favor of structure. The paper does say "a point or two at one or two pairs", but the abstract, the "drawing legs on a snake" framing and the conclusion ("never beats") flatten this. Also, only 17 of 19 zero-data comparisons are equivalent, yet the abstract says structure inits "are equivalent to the mean within 3 points". Radical init on NLLB-600M/1.3B has CIs up to +3.4 and +4.9. A careful reviewer will flag this.
6. **Missing obvious baselines and the obvious next remedy.**
   - For the Traditional-script test, the cheapest remedy, Traditional-to-Simplified conversion at inference (e.g., OpenCC), plus a variant-character mapping for Simplified, is not compared. It may remove a large share of the gap at zero cost.
   - Embedding-initialization methods the paper cites (FOCUS, WECHSEL, or initialization from a dictionary gloss) are not run as priors.
   - The paper itself shows trained embeddings move toward the model's embedding of the character's *gloss* (0.036, against 0.007 for radical). So a gloss/meaning prior for zero-data characters is the natural constructive follow-up, and it is missing. As written, the zero-data section only says what does *not* work.
7. **Narrow scope.** Only zh->en is tested. Generation into Chinese is untouched (new ids are masked from the output), so NLLB still cannot produce these characters, which is arguably as large a practical problem. The test data is WMT20/21 + FLORES+, which the abstract calls "recent".
8. **Presentation.** The text is dense to the point of being hard to read. Almost every sentence carries 2–4 numbers, and the structure section runs five sub-experiments in quick succession. The probing/erasure appendix and the whole-input decomposition grid are loosely tied to the main question; the paper admits the latter "shows only that decomposition is no substitute for characters", which makes it close to a strawman. Table 4 (zsbounds) mixes equivalence markers and CIs in a way that takes effort to parse. The body states that whole-input decomposition costs 0.33–0.52 COMET, but the zero-shot Qwen column of Table decomp shows a pinyin cost of only −0.187. That is fine, but it is not discussed.

### Human evaluation placeholder: how much it matters

**It matters a lot for the review outcome, and moderately for the scientific conclusions.**

- *Procedurally*, a red "[PENDING]" section in a submitted paper will be read as an incomplete submission. Some reviewers will cap their score for that alone. Worse, the contributions bullet already claims the comparison is "scored with targeted metrics, two LLM judges, **and human labels**". That claim is currently false. It must be filled in or removed before submission.
- *Scientifically*, the comparative ordering (new embeddings > pinyin+LoRA on words; pinyin ≈ embeddings on names; Qwen > all) is supported by three independent proxies that agree. Human labels are unlikely to reverse it.
- Where human labels really carry weight is (i) calibrating the judges' absolute rates, which are currently uninterpretable, and (ii) validating the ±3-point equivalence bounds. Those bounds are the paper's most distinctive claim and the one most exposed to proxy noise (Weakness 4).
- The planned design (3 blinded annotators, word-level, pre-registered analysis) is good. If finished, it would address Weaknesses 3–4 directly.

## Coherence

**Mostly coherent, but with two threads of unequal weight.** The narrative runs: gap, then remedy comparison, then "does structure help?", then the byte LLM is better anyway. It flows, and the name/word distinction ties the remedy and structure sections together through the sound-vs-structure contrast. The tension is in emphasis:

- The title and idiom frame the paper as a negative result about character structure.
- The body's most substantial and most convincing content is the remedy comparison, where structure appears only as one losing arm.
- The closing finding (replace the model with a byte-fallback LLM) partly undercuts both threads.

The paper does not contradict itself. But a reader finishing it may ask what the main message is. Is it "add embeddings to NLLB", "structure is useless for pretrained models", or "use an LLM"?

## Title/abstract promise vs. delivery

| Promise | Delivered? |
|---|---|
| "Handling OOV characters in pretrained Chinese MT" | Yes, for zh->en source side only. The target side (into Chinese) is not handled; this is acknowledged in Limitations but not in the title/abstract. |
| "Drawing legs on a snake": structure is useless | Largely yes, with a careful bounded negative. But the 1–2-pair evidence (16/16 positive averages) and the 2/19 non-equivalent comparisons mean "useless" should be "at most a point or two, only at one or two pairs". |
| "Structure-based initializations are equivalent to the mean within 3 points" | 17 of 19, not all, and on a noisy proxy judge. |
| Contribution list: "human labels" | **Not delivered** (placeholder). |
| "Holds across seeds, Traditional-script Mandarin and Cantonese, WMT24++" | Yes. The Cantonese test uses Mandarin-derived training data, which is disclosed. |
| "We release the 1,989 affected test sentences" | Promised. Fine for a submission. |
| "A byte-fallback LLM still outperforms every remedy" | Yes, and stated honestly. But it raises the relevance question above. |

## Likely reviewer disagreements

- **Rigor vs. novelty.** One camp will score 3.5–4 for thoroughness, controls, equivalence testing and honest negatives. Another will score 2–2.5 because the winning method is known vocabulary extension and the structure question matters mainly to the sub-character MT community.
- **Relevance of closed-vocabulary MT.** Some reviewers will see the paper as useful for the many NLLB/opus-mt deployments. Others will read the Qwen-1.5B result as making the problem moot. The lack of a cost comparison leaves this argument to the reviewers rather than the paper.
- **Value of the negative result.** Is "structure does not help *pretrained* models" informative, given that prior positive results were for from-scratch models? One side says yes, because it is the deployment-relevant setting. The other says it is unsurprising, because a frozen pretrained model never learned to compose components.
- **Evaluation validity.** Expect disagreement on whether pinyin-based name targets and CC-CEDICT word targets are valid. The 49% untouched base rate will attract scrutiny. So will the fact that name matching is built on pinyin, which could favor pinyin remedies. The judges mitigate this, but their kappa is moderate.
- **The pending human eval.** Some reviewers will ignore it, given three agreeing proxies. Others will treat it as an incomplete submission and score down for that alone.

## Recommendation

**Findings** (as submitted with the placeholder: low Findings / borderline).

Predicted average Overall Assessment: **3.0** (likely spread 2.5–3.5). If the human evaluation is completed and the overclaims are tempered, I would expect about 3.0–3.5. With the placeholder left in, expect 2.5–3.0.

Rationale: the paper is technically sound, carefully controlled and honest. It delivers a usable, safe recipe and a well-bounded negative result. But the positive method is standard, the practical motivation is weakened by the paper's own byte-LLM result, the core quantitative claims rest on proxies with moderate reliability, and the zero-data section diagnoses without proposing. That profile is solid Findings, not Main.

- (a) **Strongest contribution:** the controlled name/word analysis showing that sound (pinyin) recovers names but not meanings, while a per-character embedding recovers both, together with the equivalence-bounded negative on structure priors. The deployable frozen fix (byte-identical on unaffected input) is the most practically useful piece.
- (b) **Most likely reason for low scores:** "the winning remedy is standard vocabulary extension, and a small byte-fallback LLM beats it anyway". This is limited novelty plus questionable relevance, compounded by an incomplete human evaluation that the contributions already claim.
- (c) **Coherent?** Yes, in logic. The emphasis is split between a structure-negative framing (title) and a remedy-comparison body, and the LLM finding is left hanging.
- (d) **Promise vs. delivery:** delivered except for the human labels (claimed, not done), the absoluteness of "never beats" / "equivalent within 3 points", and the unstated restriction to the source side.

## Prioritized changes (minimal changes to move up one tier)

1. **Finish the human evaluation and use it as more than a checkbox.** Report judge-vs-human agreement and per-judge calibrated accuracy. Re-express the headline remedy gaps, and ideally the zero-data equivalence bounds, on the human-calibrated scale, or at least show the judges' error rates do not attenuate the bounds by much. If it cannot be finished, delete "and human labels" from the contributions and remove the placeholder. Do not submit with the red box.
2. **Add the constructive zero-data result the paper already points toward: a meaning prior.** The paper shows trained embeddings move toward the model's embedding of the character's own gloss far more than toward radical neighbours. Initialize held-out characters from the embedding of their CC-CEDICT gloss (and/or a FOCUS-style initialization from a byte LLM's representation), and run it through the same clustered-bootstrap protocol. A positive result turns the structure section from "what doesn't work" into "what does, and why structure doesn't". That is the single change most likely to lift novelty scores. Also add the cheap baselines a reviewer will ask for: Traditional-to-Simplified / variant-character mapping at inference for the Traditional test.
3. **Justify the closed-vocabulary setting quantitatively, and reframe around the comparison.** Add a short table of throughput/latency/GPU memory for NLLB-600M/3.3B + fix vs Qwen2.5-1.5B/7B on the same hardware. That turns "a byte LLM is better" into an explicit quality/cost trade-off rather than a self-inflicted relevance problem. Make the abstract and introduction lead with the name/word finding and the deployable fix, with the structure negative as the second contribution.
4. **Temper the absolute claims to match the evidence.** In the abstract, replace "equivalent to the mean within 3 points" with "17 of 19 comparisons equivalent within ±3 points; none different". Replace "never beat" with "never significantly beat; at most 1–2 points with one or two training pairs". State the zh->en source-side restriction in the abstract.
5. **Explain the target base rates.** Why does untouched NLLB-3.3B get 49% (opus-mt 75%) of content-word targets for `<unk>` characters, and why does opus-mt collapse to 25–27% on words under pinyin/decomposition + LoRA? Report a stricter variant, e.g. single-character entries only, or targets not recoverable from context, to show the word results do not depend on lenient targets.
6. **Lighten the presentation.** Move the whole-input decomposition grid and the probing/erasure material entirely to the appendix with one sentence each in the body. Use the space to explain the five structure uses more slowly and to add a figure (e.g., names vs words per remedy) in place of number-dense paragraphs.

Items 1–3 are what I would ask for to recommend Main. Items 4–6 are cheap and would remove most of the low-score triggers from careful reviewers.
