# Assessment: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

*Reviewed from main.tex with macros.tex and the table_*.tex files expanded. The PDF could not be rendered on this machine because no PDF renderer is installed, so I could not check page count, figure rendering, or layout. I did not see Figure 1 (few-shot curve) or the erasure figure. Their data are in Table fewshot and Table probemt.*

## 1. Claims and whether the evidence supports them

**C1. The coverage gap is large: NLLB has dedicated tokens for 3,719 CJK characters, and 32% of pooled WMT20/21 + FLORES+ sentences contain an `<unk>` character (§3).** This is supported, and the benchmark (1,989 sentences with name and content-word targets) is a useful artifact. The 32% figure is accurate but reads larger than it is. The unknown characters are only 3.2% of the characters in those sentences, and the paper says so. COMET moves by only about 0.01 when they are repaired. The paper does not give a WMT vs. FLORES breakdown, and that matters because WMT news is rich in names. "Five LLM tokenizers" are mentioned but never named.

**C2. One new embedding per missing character fixes both names and words, even with the model frozen; pinyin fixes names only; LoRA alone does nothing (§4, Table remedies).** This is well supported and is the most solid result in the paper. On NLLB-3.3B, names go from 16% to 47/53% and words from 49% to 72/71%. LoRA alone stays flat. Pinyin+LoRA gets names (54%) but not words (46%). The same pattern holds for opus-mt and M2M (Table remedies-app), for 600M, under both judges, and across 3 seeds. The examples caption reports 279 name targets recovered only with the new embeddings vs. 7 only without. Two caveats:
- (a) Vocabulary extension with frozen-body training is a known technique (Artetxe et al. 2020 and others, which the paper cites). The new parts are the names/words split and the controlled comparison, not the remedy.
- (b) By the judge, the best remedy reaches only 26.9% judged-correct sentences (Qwen judge) vs. 47.3% for Qwen2.5-7B. Most affected sentences are still judged wrong after the fix.

**C3. Robust across seeds, Traditional-script Mandarin, Cantonese, and post-cutoff WMT24++ (§4, Table breadth).** This is supported. Gains on Traditional Mandarin and Cantonese FLORES+ are large and significant. WMT24++ confirms the frozen fix on data released after Qwen2.5. The Cantonese test uses Mandarin-derived training data, which the paper discloses. All runs are tagged `zho_Hans`, which is also disclosed.

**C4. Character structure "never beats a plain embedding" and its effect is "bounded rather than merely non-significant" (abstract, contributions, conclusion).** This is partly supported and somewhat overstated.
- The supporting evidence is reasonable. Radical initialization is never significantly better and is significantly worse on NLLB-600M at 5 pairs (Table init). Component embeddings beat bare decomposition but trail character rows by about 19 points on names. With zero data, 0 of 19 structure-vs-mean comparisons are significant and 17 of 19 are equivalent within ±3 points.
- The equivalence margin is wide relative to the baseline: ±3 points on a mean-init rate of 6.6–11.9%, which is a relative effect of 25–45%. The paper concedes that "the meaning effects are about as large as the equivalence margin." So "bounded" really means "not larger than the gloss effect," not "near zero."
- The point estimates for structure lean positive. All three radical zero-data estimates are positive (+1.4, +0.9, +0.5), and 8 of the 12 structure cells in Table zsbounds are positive. In the few-shot setting, 6 of 54 uncorrected tests are significant and all are positive (about 2.7 expected by chance), 1 survives Holm, and 16 of 16 seed-averaged structure advantages are positive. Taken alone, a 16/16 sign pattern is unlikely under a null of no effect, even though the cells are not independent.
- §6 states this fairly: "Structure may thus give a benefit of a point or two at one or two pairs." The abstract ("none better"), contribution 3 ("never beat"), and conclusion ("never beats ... bounded near zero") do not carry that hedge. A more accurate headline would be: structure gives at most small, inconsistent gains, smaller than or comparable to meaning, and never significant after correction at zero data.

**C5. For zero-data characters, a mapped dictionary gloss is the usable prior: sound helps names, meaning helps words, structure helps neither (§6, Tables zs, zs-rob, forget).** This is mostly supported, and it is the most interesting result in the paper.
- The shuffled-gloss control is a good design choice. It shows that the gain comes from the character's own meaning, not from moving the row away from the mean.
- The weighted 2:1 prior beats the mean in 6 of 6 NLLB split/model runs. The 2:1 weighting was chosen post hoc, but that is disclosed and then tested on fresh splits.
- Mapped gloss alone is not significant on NLLB-600M overall (9.1% vs. 6.6%). It is significant only on the words subset there. "Improves judged accuracy on all three NLLB models" is therefore slightly generous for the gloss alone.
- The MADLAD-400 and Japanese claims rest only on the simulated "forgetting" protocol, where effects of +3.4 and +4.5 points close 24% and 37% of the gap to the true embedding.
- Table zs-rob also reports the weighted prior on real gaps for opus-mt (+0.0, n=57), M2M (+0.6, n=158) and MADLAD (+15.8, n=19), all non-significant. The main text says other models "have too few unknown characters to hold out," and the Limitations say zero-data is tested "on the three NLLB models only." Both statements contradict the table. The table shows null or under-powered results on non-NLLB real gaps that the text never mentions.

**C6. A byte-fallback LLM beats every remedy (§4).** This is supported and honestly reported: Qwen2.5-7B, Qwen2.5-1.5B, and Qwen on WMT24++ all lead. It also limits the practical significance of C2 and C5 (see weaknesses).

**C7. Judges are "calibrated against human labels" (contribution 2, §3 "LLM judges").** This is currently false, because §7 is a PENDING placeholder. See the note on the human evaluation below.

**Specific inconsistencies found:**
- §6 "Why structure predictors fail" says the structure predictors' character-specific part (cosine 0.09) "is no larger than the mapped gloss's (0.04)." 0.09 is larger than 0.04. Either the numbers or the claim is wrong. As written, the passage undercuts its own argument: structure predictors carry *more* character-specific signal yet do not help.
- Table zs-rob reports zero-data results for opus-mt, M2M and MADLAD, which contradicts §6 and the Limitations, as noted under C5.
- Cross-references point to the wrong sections:
  - "Characters without data are the subject of §\ref{sec:structure}" (end of §4) should point to §6.
  - "for characters without data, we resample characters instead (§\ref{sec:structure})" (§3) should point to §6.
  - The Table zsbounds caption "Pinyin trades names for words (§\ref{sec:structure})" should point to §6.
- The Table examples caption says "three held-out sentences," but the examples come from the main remedy comparison. "Held-out" is a defined term in §6 (zero-data characters), so this is confusing.
- Table init: "LoRA alone" is starred only in the 50-pair names column, even though it trails the mean initialization by 25–28 points in every column. The significance markers on that row look incomplete.
- Table zsbounds shows 12 structure cells, while the text and abstract count 19 comparisons "across models and splits." The other 7 are not shown anywhere.
- Contribution 2 says "calibrated against human labels." Nothing in the current paper supports this.

## 2. Main strengths

1. **Careful controls and statistics.** The paper uses shuffled-pinyin and shuffled-gloss controls, random-index and byte controls for whole-input decomposition, and shuffled-label erasure controls. Paired and character-clustered bootstraps are used, with the inflation factor reported (1.17). Holm correction is applied within explicitly listed families (Table stats). The paper uses equivalence testing rather than treating non-significance as absence of effect, and it reports how many uncorrected positives would be expected by chance. This is above average for an MT paper.
2. **The names vs. content-words split is a useful lens.** It cleanly explains why pinyin looks good on one metric and bad on another, and it carries over to the zero-data priors (sound for names, meaning for words).
3. **Two judges from different model families, plus targeted metrics.** The paper reports when they diverge, notably the raw gloss, where the dictionary-based metric rises 18.5 points but the judge moves only 3.8. It then chooses the more conservative metric. This is good self-auditing.
4. **The frozen fix is practical.** It changes no weights, adds about 4% parameters to NLLB-600M, and leaves unaffected outputs byte-identical (verified on 378 sentences). The Japanese side effect is noted.
5. **Breadth.** The paper covers 4 MT models plus MADLAD in simulation, three NLLB sizes for zero-data, Traditional script, Cantonese, a post-cutoff test set, multiple held-out splits, and multiple seeds.
6. **Released benchmark** with per-model unknown characters and targets.
7. **Limitations are candid.** The section covers the post-hoc 2:1 weighting, the Mandarin-derived Cantonese training data, possible Qwen contamination, and forgetting using common characters.

## 3. Main weaknesses (most important first)

1. **Judge validity is unestablished, and the zero-data conclusions depend on it (§3, §6, §7).**
   - All of §6, and the Qwen-vs-remedy comparison, rest on LLM judges. The two judges differ about twofold in accept rate. Their per-item κ is 0.40–0.52, which is moderate.
   - The §6 effects of interest are 3–6 points on base rates of 6–18%, and in places they rest on small subsets (143 name-only sentences).
   - Agreement between the judges on significance (65 of 68) is reassuring for the large §4 effects. It does not show that either judge is accurate on the small §6 effects.
   - Qwen judging Qwen output is a self-preference risk. Gemma partly mitigates it, but Gemma is a single additional judge.
   - The human evaluation is planned but absent, and the contribution list already claims it.
2. **Structure claims are worded more strongly than the evidence (abstract, §1 contribution 3, §5 intro, conclusion).** See C4. The ±3-point margin is large in relative terms. Point estimates lean positive, and few-shot seed averages are 16/16 positive. "Never beats" and "bounded near zero" should be replaced by the §6 wording ("at most a point or two, never significant after correction, smaller than meaning"). The title metaphor commits the paper to the strong version.
3. **The structure and meaning predictors are not compared on equal terms (§6 "Priors").**
   - The mapped-gloss ridge is fit on *known* characters: 3,719 well-trained embeddings mapped from the model's own gloss embeddings.
   - The structure ridges are fit on the trained embeddings of *other new characters*, which were learned from at most 50 pairs each and are therefore noisy and dominated by shared drift.
   - The paper's own diagnosis says the structure predictors "mostly learn the drift shared by all trained rows," and that diagnosis is consistent with this asymmetry.
   - A structure-to-embedding regression fit on known characters, the same target space the gloss uses, is the obvious missing control. Without it, "structure helps neither" may partly reflect the training targets rather than structure itself.
4. **Missing baselines that follow from the paper's own thesis (§4).**
   - The paper concludes that meaning (a dictionary gloss) is the right prior. It never tests the inference-time analogue of pinyin substitution: replacing or annotating the unknown character with its CC-CEDICT English gloss, with or without LoRA. That is the most direct cheap remedy implied by the conclusions.
   - Other cheap, practical baselines are also absent: variant or traditional-to-simplified normalization to a known character, and LLM pre-editing of only the affected words.
   - The positioning of the mapped-gloss prior relative to WECHSEL, which already uses bilingual dictionaries to initialize new embeddings, and FOCUS is not discussed, even though both are cited. That weakens the novelty claim of contribution 4.
5. **Practical significance is limited by the byte-fallback result (§4).** Qwen2.5-1.5B, smaller than NLLB-3.3B, beats every remedy, and Qwen leads by about 21 points even on post-cutoff WMT24++. The paper's own conclusion is that "where a model can be replaced, that is the stronger fix." The use case is therefore deployed closed-vocabulary systems that cannot be swapped out. The zero-data prior adds about 5 points of judged accuracy on top of a remedy that already trails a 1.5B LLM. The paper should argue more concretely who needs this, for example latency or cost constraints, or many-language coverage, and ideally quantify the cost advantage.
6. **The text and Table zs-rob disagree on non-NLLB zero-data results (§6, Limitations).** The table shows the weighted prior doing nothing on real-gap opus-mt and M2M, while the text says these weren't tested. Those results should be discussed rather than left in an appendix table that contradicts the prose. They may also qualify the "across a second model family" claim, which rests only on simulated forgetting for MADLAD.
7. **The whole-input decomposition and probing strands add little (§5, Tables decomp and gridnews, Appendix A).**
   - Replacing *all* characters with radicals, bytes, or codes and fine-tuning on 1,000 pairs costs 0.33–0.52 COMET. That is a near-strawman, which the paper half-acknowledges ("shows only that decomposition is no substitute for characters").
   - The erasure analysis is called inconclusive, and probe accuracy after erasure is still about 2–3 times the majority baseline (Table probemt), so the erasure was incomplete.
   - Both strands take space from the main argument.
8. **The metrics have high floors and odd behaviour (Tables remedies, remedies-app).**
   - Content-word recovery is 49% for the untouched NLLB-3.3B and 75% for untouched opus-mt, even though `<unk>` carries no information. A large part of the metric is therefore context-guessable.
   - On opus-mt, every input-substitution method (pinyin, decomposition, component embeddings) drops words from 75% to about 25%. That is a large, unexplained drop and could be a pipeline artifact.
   - The name targets were checked by hand only for the 206 that are also English words.
9. **Density and reliance on the appendix.** The paper is very compressed and runs at least six experimental strands. Many claims point to appendix tables (zsbounds, zs-rob, gemma, stats, gridnews, fewshot). Readers must reconstruct the experimental design from terse setup paragraphs. For example, the translation direction (zh→en) is never stated explicitly, and the five LLM tokenizers are not named.

## 4. Coherence as one paper

Broadly coherent. The paper has a clear question ("what helps a pretrained closed-vocabulary model with characters it cannot read?") and a clear organising lens (names need sound, words need meaning). Sections 4 → 5 → 6 build logically: first the remedy for characters with data, then whether structure adds anything, then priors for characters without data.

There is tension in the framing, though:
- The title and idiom foreground a *negative* result about structure.
- The abstract leads with vocabulary extension, a known technique.
- The most novel positive finding, the mapped-gloss prior, sits third.

The whole-input decomposition grid and the probing/erasure appendix read like remnants of an earlier, structure-centric version of the project. They could be cut or shrunk without losing anything essential. The paper would read better if it picked one headline, either "meaning, not structure, is the prior for unseen characters" or "a benchmark and controlled comparison of OOV remedies," and subordinated the rest to it.

## 5. Estimated ARR scores

- **Soundness: 3.5 / 5.** The experimental design, controls and statistics are careful and mostly support the claims. However, judge validity is unverified, the structure-vs-gloss predictor comparison is unequal, some claims are stronger than the data, and there are a few internal inconsistencies (0.09 vs. 0.04, the zs-rob scope).
- **Excitement: 2.5 / 5.** The work is solid and useful for Chinese and CJK MT practitioners, and the negative result on structure is worth recording. But the main remedy is standard, the domain is narrow, and a small byte-fallback LLM beats everything, which caps the broader interest.
- **Overall: 3 / 5 (Findings).** This is a careful, well-controlled empirical study with a useful benchmark. Its novelty and practical impact are modest, and the human evaluation that the contributions already claim is missing. Fixing the overclaims and adding the missing controls could move it to borderline main.
- **Confidence: 3.5 / 5.** I read the full source and all tables carefully. I could not view the rendered PDF or figures, and I did not verify cited related work.

**How much the missing human evaluation matters:** substantially for the zero-data section and the Qwen comparison, less for the main remedy result.
- The §4 remedy result rests on large effects (about +10 judged points, +30–37 name points) that agree across targeted metrics, two judges, COMET and MetricX. It would very likely survive.
- The §6 effects are small and judge-only, so a judge with systematic bias, such as favouring outputs containing English dictionary-like words, could create or erase them.
- Qwen-judges-Qwen self-preference is only partly addressed by Gemma.
- Contribution 2 already claims calibration.

As submitted with the placeholder, reviewers will treat the judge-based claims as provisional, and I would lower soundness by about half a point compared with a version where human labels confirm the judges. A human evaluation that disagreed with the judges on the §6 subsets would undercut contribution 4.

## 6. Three changes that would most improve the paper

1. **Complete the human evaluation and extend it to the zero-data comparison.** Do not cover only the §4 systems. Include a sample of §6 items comparing mean, radical, mapped gloss, and weighted 2:1, so the small, central §6 effects are human-validated. Report judge precision and recall against the majority label, separately for name-only and other sentences and for Qwen-generated vs. NLLB outputs, to test self-preference directly.
2. **Make the structure comparison fair and the wording match the evidence.** Fit structure-to-embedding regressions on *known* characters, the same targets as the mapped gloss, and report them alongside the current predictors. Justify the ±3-point margin in relative terms, or tighten it. Rewrite the abstract, contributions and conclusion to match §6: "structure gives at most a point or two, never significant after correction, and less than meaning." Fix the 0.09 vs. 0.04 contradiction.
3. **Add the inference-time gloss baseline and sharpen the practical case.** Test source-side gloss substitution or annotation (± LoRA), parallel to pinyin substitution, plus a variant-normalization baseline. Position the mapped-gloss prior explicitly against WECHSEL and FOCUS. Reconcile Table zs-rob with the text: discuss the null opus-mt and M2M real-gap results or drop the claim of scope. Cut or compress the whole-input grid and the erasure appendix to make room, and state concretely the deployment setting in which a patched NLLB is preferable to a 1.5B byte-fallback LLM.
