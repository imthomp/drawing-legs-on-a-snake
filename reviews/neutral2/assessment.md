# Assessment: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

**How I read it:** `paper.pdf` would not render here (no poppler), so I read `main.tex` with every macro replaced by its value from `macros.tex` and every `\input` table filled in. I could not see the two figures (`fewshot_judge.pdf`, `v2_erasure.pdf`), but Appendix Table `tab:fewshot` gives the data behind the first one. I could not check the page count, so I can't say whether the main text fits ARR's 8-page limit. Given five main-text tables, a figure and dense prose, it may not.

---

## 1. Claims and whether the evidence supports them

**Claim A: the coverage gap is real and large.** NLLB has embeddings for 3,719 of 27,584 CJK characters, and 32% of the 5,955 pooled test sentences contain a character it can't read. Of the 3,500 first-tier common characters, 1,048 are missing.
*Supported.* The counts are concrete and checkable. Comparing against M2M, opus-mt and MADLAD helps. The benchmark of 1,989 affected sentences with name and content-word targets is a useful resource.

**Claim B: one new embedding per missing character fixes both names and words, even with the model frozen. Pinyin fixes only names, and LoRA alone does nothing.**
*Well supported.* On NLLB-3.3B (Table `tab:remedies`):
- Names: 16% → 47% (frozen) and 53% (with LoRA).
- Words: 49% → 72% and 71%.
- Qwen judge: 16.4% → 23.9% and 26.9%.
- Gemma judge (Table `tab:gemma`): 31.9% → 45.7% and 47.3%.

The split between names and words is clean. Pinyin+LoRA matches on names (54%) but stays at the LoRA-alone level on words (46%). The judge numbers split the same way: 31.8 vs 30.7 on name-only sentences, 19.0 vs 26.1 on the rest. Further support:
- The gap holds on 600M, opus-mt and M2M (Appendix `tab:remedies-app`).
- It holds on Traditional-script Mandarin, Cantonese and WMT24++ (Table `tab:breadth`).
- It holds across 3 seeds.
- The byte-identical check on unaffected sentences is a nice touch.

Arithmetic I checked against the tables, all consistent:
- 71 − 46 ≈ +25.1.
- Doubling claims for the Traditional-script results: 10.6 → 24.4, 9.5 → 18.2, 20.3 → 30.5.
- 24M parameters = 23,865 × 1024, which is 4.0% of NLLB-600M.
- Throughput ratio 22.3 / 10.7 ≈ 2.1.
- Qwen's lead on WMT24++: 42.6 − 21.6 = 21.0.
- "Gap closed" in Table `tab:forget`: 2.7/12.2 = 22%, 3.4/14.2 = 24%, 4.5/12.0 = 37%.

Two caveats:
1. **The result is unsurprising.** Training new embeddings for new tokens is standard vocabulary extension, and the paper's own related work cites it. The new information is how big the effect is on names versus words, not that it works.
2. **The gains mostly rest on in-domain data the model now gets to read.** 84% of name targets and 94% of word targets appear in the mined WMT19 pairs, and the test sets are mostly WMT news. The paper says so ("What the gains rest on"). Still, much of the headline gain is the model learning these specific names and words from same-domain news. The real generalization numbers are the zero-data ones, and those are small: 11.9% → 17.9%.

**Claim C: character structure never significantly beats a plain embedding, and the bound is at most a point or two.**
*Mostly supported, but stated more strongly than the evidence allows in places.*
- Radical initialization is never better than the mean, and slightly worse on 600M (Table `tab:init`).
- Component embeddings trail plain rows by about 19–20 points on names.
- For characters with no data, 0 of 37 structure comparisons are significant (Table `tab:zs`).
- Splitting phono-semantic compounds (phonetic series, phonetic component, semantic radical) is a thoughtful design. Fitting the structure regressions the same way as the gloss regression addresses a fairness worry.

Where the claim overreaches:
- **"At most a point or two" is not what the bounds show for characters with no data.** The equivalence margin is ±3 points on baselines of 6.6–11.9%, which is a 25–45% relative margin. In Appendix `tab:zsbounds`, the radical prior's 95% CI goes up to +4.6 (1.3B) and +3.4 (600M), and those two cells are *not* marked equivalent. The "point or two" figure comes from the few-pair seed averages (≤1.4, or 2.1 under Gemma), not from the zero-data analysis. The intro bullet and Conclusion apply it to every use of structure.
- **"Never significantly beat" contradicts the paper's own few-shot results.** In "A few pairs", 1 of 54 structure-vs-mean comparisons survives Holm correction. Table `tab:fewshot` shows it: radical prior, 600M, words, 2 pairs, 14.3%* vs 10.9%, which is +3.4 points. Also, 6/54 comparisons are positive at uncorrected p<.05 (expected by chance: 2.7), and 16/16 seed averages are positive. That pattern points to a small real positive effect at 1–2 pairs. The few-shot paragraph says this honestly. The intro bullet and Conclusion should say the same thing.
- **The radical prior is weak by construction.** Its median cosine to the mean initialization is 0.86, so a null result is partly built in. The regression predictors have cross-validated R² ≤ −0.003, meaning they predict nothing. So the result shows that *these structure features carry no recoverable information about NLLB's embedding space*. That is narrower than "structure doesn't help". The gloss's R² is also tiny (0.026), and Appendix `app:fidelity` reports that the structure predictors' character-specific alignment (0.09) is *larger* than the gloss's (0.04). The paper notes this, but the story stays unresolved.
- **The whole-input grid (Tables `tab:decomp`, `tab:gridnews`) is close to a straw man.** It feeds a character-pretrained model radical, Wubi or Cangjie sequences and fine-tunes with ≤1,000 LoRA pairs, then reports radicals ≈ bytes ≈ random index. The paper concedes it "shows only that decomposition is no substitute for characters". It adds pages and little evidence. The "72 of 72 comparisons" count is also unclear. The 72-cell grid includes Morphemes, SentencePiece and Selective radicals rows, and some opus-mt selective-radical cells are not significant. If 72 means all grid cells, then not all 72 are significantly worse. If it means a subset, the subset isn't specified.
- **The probing and erasure appendix** is honest ("inconclusive about a causal role"). The main-text line "Structure is partly present and not used" rests on an inconclusive erasure result, so "not shown to be used" is the accurate wording.

**Claim D: for characters with no data, a dictionary gloss mapped into the embedding space is the useful prior ("sound helps names, meaning helps words").**
*Directionally supported. The effects are small, and some wording overreaches.*

Support:
- The shuffled-gloss control is good. Mapped gloss gives +3.8* on non-name sentences against −1.4 for the shuffled gloss.
- Pinyin on name-only sentences gives +14.7* and costs −4.5* on the rest. That is a clean double dissociation.
- The 2:1 combination beats the mean on 6/6 split×model runs (Appendix `tab:zs-rob`).
- Forgetting experiments extend the result to MADLAD-400 and Japanese (Table `tab:forget`).

Problems:
- **The abstract says the mapped gloss "improves judged accuracy on all three NLLB models".** On NLLB-600M the overall cell (9.1% vs 6.6%) is *not* significant in Table `tab:zs`. Only the words subset is.
- **The abstract implies MADLAD-400 and Japanese were tested on real gaps.** Both come only from the forgetting simulation. The Limitations section says this, but the abstract and the contributions bullet ("across ... a second model family, and Japanese") don't.
- **"Mapping matters" is not shown by the judge.** The text says the raw, unmapped gloss moves the judge by +3.8 on non-name sentences (p=0.052). The mapped gloss also gives +3.8 on non-name sentences (3.3B, Table `tab:zs`). Under the metric the paper chose to trust, mapping changes significance, not effect size. Either these are different subsets or models and the text should say so, or the case for mapping needs other evidence.
- **The 2:1 weight was chosen after seeing split 1.** This is disclosed, and two later splits partly address it.
- **The "per character" row in Table `tab:zs` / `tab:fewshot` is never defined.**
- **The effects are small in absolute terms**: +3–6 points on baselines of about 7–12%. The full-data fix reaches 23.0%, so the best prior closes roughly half the gap on 3.3B. That is useful, but the result is modest.

**Claim E: a byte-fallback LLM still beats every remedy.**
*Supported, and stated honestly.*
- It holds under both judges.
- It holds on post-cutoff WMT24++, where Qwen leads by +21.0 points.
- Qwen2.5-1.5B already beats every remedy, at 31.1% vs 26.9%.
- The throughput comparison frames when the fix still makes sense. This candor is a strength.

**Calibration against human labels.** The contributions list says the judges are "calibrated against human labels". That calibration doesn't exist yet: Section 7 is a PENDING box. In the current draft this is a factual overstatement (see the note on the human evaluation below).

**Smaller inconsistencies and presentation issues**
- **Table `tab:zs` row-label bug.** `table_zs.tex` line 22 contains a literal TAB character where `\t` of `\textquotesingle` should be. The row will render as something like "known variant ⟨tab⟩extquotesingle s row" instead of "known variant's row". The table generator apparently turned `\t` into a tab.
- **Empty midrule.** `table_remedies_app.tex` has an empty `\midrule` directly before `\bottomrule`, leaving a stray rule.
- **Inconsistent significance marks in Table `tab:init` (and `tab:init-app`).** The "LoRA alone" row is starred only in the 50-pair names column. Yet at 5 pairs (15% vs 43%) and for words (46% vs 71%) it is obviously far below the mean initialization. Either those tests weren't run, or the stars mean something the caption doesn't say.
- **"72 of 72"** is not defined clearly (see Claim C).
- **The "0 of 37" and "31 of 37" counts can't be checked.** Table `tab:zsbounds` shows only 4 structure rows × 3 models = 12 comparisons. Table `tab:zs` has 9 structure rows × 7 columns. The reader can't reconstruct where 37 comes from.
- **Gemma p-values are attached to Qwen-judge numbers.** Example: "NLLB-600M 6.6% → 4.5%, p=0.040 under Gemma".
- **Two different 47.3% figures collide.** Qwen-7B under the Qwen judge and the best remedy under Gemma are both 47.3%. The sentence "Gemma: 78.2% vs. 47.3% for the best remedy" right after "47.3% of sentences are judged correct" is confusing even though both are right.
- **Example 1 in Table `tab:examples`** shows the fixed output translating 天意 as "genius", which is a regression elsewhere in the sentence. That's fine to show, but a word of comment would help.

---

## 2. Main strengths

1. **A careful, controlled comparison** across several model families, with paired bootstrap tests, Holm correction within stated families (Appendix `tab:stats`), character-clustered bootstrap where initializations vary per character, equivalence tests, and multiple seeds and splits.
2. **Separating names from content words** is the paper's best idea. It produces clean, interpretable dissociations, such as pinyin helping names but hurting words.
3. **Good controls**: shuffled pinyin, shuffled gloss, shuffled-label erasure, random-index and byte inputs, LoRA-alone. The paper uses them to rule out generic effects instead of just reporting gains.
4. **Two judges from different families**, with an agreement analysis (65/68 significance decisions agree, none reversed). This reduces, though it doesn't remove, worries about the judge metric.
5. **Honest about scope**: it reports that byte-fallback LLMs beat every remedy, gives a deployment-cost analysis, discloses that the 2:1 weight was tuned, and describes the content-word metric's inflation for gloss input.
6. **Practical value**: a cheap frozen fix that is byte-identical on unaffected input, plus a released benchmark.

---

## 3. Main weaknesses (most important first)

1. **The headline structure claim is stated more strongly than the evidence (Intro bullets, Abstract, Conclusion vs. Section 6 and Appendix `tab:zsbounds`).** "Never significantly beats" and "at most a point or two" conflict with:
   - 1/54 Holm-significant positive few-shot results;
   - 16/16 positive seed averages;
   - zero-data CIs reaching +3.4 to +4.6 that are *not* equivalent;
   - a ±3-point margin that is large relative to 7–12% baselines.

   The data actually support something like: "no robust benefit; any effect is small and positive at 1–2 pairs, and we can't rule out a few points with no data." The title metaphor ("extra work the model does not use") also goes further than the probing evidence, which shows the radical is decodable and erasure is inconclusive.
2. **The evaluation leans on an LLM judge that has not been validated (Section 4 "LLM judges", Section 7).** All structure and zero-data conclusions use the judge metric. The two judges differ by about 2× in accept rate and agree only moderately (κ 0.40–0.52). Absolute rates look strict: Qwen-7B recovers 83% of content-word targets but is judged correct on only 47% of sentences. Agreement on *relative* comparisons helps, but the paper's own wording ("calibrate them against human labels") makes the human evaluation load-bearing, and it is missing.
3. **The new information is limited in places (Section 5).** That trained new embeddings beat `<unk>` is expected. The zero-data prior is the more novel contribution, but its gains are small (+3–6 points). The paper also never compares it with existing initialization methods it cites, such as a WECHSEL/FOCUS-style initialization or a simpler nearest-gloss-token copy. "Gloss input" is an input-side baseline, not an initialization baseline.
4. **Generalization from real gaps is narrow (Section 6, Limitations).** Real held-out characters are tested only on NLLB. Claims about other models and Japanese rest on a forgetting simulation that uses common characters, and only 4% of those sentences are name-only. The abstract doesn't flag this.
5. **The paper is overloaded and some experiments add little (Section 6 "As the whole input", Appendix A/B, Tables `tab:decomp`/`tab:gridnews`).** The whole-input grid, the erasure study and the initialization-fidelity analysis are tangential or inconclusive. The prose is very dense, with near-continuous parenthetical statistics, which hurts readability and probably the page limit.
6. **Presentation defects and gaps in reporting.** The Table `tab:zs` label bug, the stray midrule, the undefined "per character" row, the counts (37, 72) that can't be reconstructed, inconsistent stars in Table `tab:init`, and judge p-values mixed with the other judge's percentages.
7. **The metric definitions are noisy.** The name target is "a capitalized reference word that segments into pinyin". 206 of 753 targets are also English words, though a hand check found only 16 false positives. The content-word metric credits untouched models at 49% because the known half of a two-character word supplies the gloss. Both caveats are acknowledged and partly addressed (the 127 single-character targets).

---

## 4. Is it coherent as one paper?

Mostly. One question runs through it: what helps a pretrained closed-vocabulary model with characters it can't read, and does structure help? The paper has three parts:
1. a remedy comparison;
2. structure as prior, components or input;
3. priors for characters with no data.

The names-vs-words lens connects them, and the zero-data section builds properly on the finding that gains depend on training data.

The framing is off-balance, though. The title and metaphor centre the negative structure result. The most practical result is vocabulary extension (expected), and the most novel positive result is the mapped-gloss prior (small). The whole-input grid and the probing/erasure appendix read like leftovers from an earlier version of the project (decomposition as input) and dilute the focus. Cutting or moving them, and making "what prior to use for characters without data" the positive centre, would tighten the paper.

---

## 5. Estimated ARR scores

- **Soundness: 3.5 / 5.** The statistics and controls are unusually careful and most claims hold. However, the structure bound is overstated relative to the paper's own tables, the judge metric is unvalidated pending the human evaluation, and some counts and definitions can't be checked.
- **Excitement: 3 / 5.** The names-vs-words split and the mapped-gloss prior are nice. But the main fix is expected, the zero-data gains are modest, and byte-fallback LLMs already beat everything, which limits the long-term relevance.
- **Overall: 3 (Findings).** A solid, honest, carefully controlled empirical study with a useful benchmark. It would be borderline main conference (3.5) once the human evaluation is in, the claims are tightened, and a stronger initialization baseline is added.
- **Confidence: 4 / 5.** I checked the numbers carefully against the tables. I couldn't view the figures or the rendered PDF layout and page count.

**How much the missing human evaluation matters:** a lot, more than a typical "nice-to-have":
1. Every structure and zero-data conclusion uses the judge metric.
2. The two judges differ 2× in absolute rate and agree only moderately per item.
3. The paper already claims calibration against human labels in its contributions.
4. The Qwen-judging-Qwen self-preference question is explicitly deferred to the human labels.

The cross-judge agreement on significance (65/68) means I don't expect the human evaluation to reverse the main comparisons. Without it, though, reviewers will likely mark soundness down by about half a point, and the "calibrated" claim must be removed. The planned design (3 annotators, blinded, word-level, pre-registered analysis) is appropriate. Note that 60 zero-data items is small for effects of 3–6 points: it will validate the judge, not re-establish the effects.

---

## 6. The three changes that would most improve the paper

1. **Finish the human evaluation, and recalibrate the claims to match the bounds.** Report judge-vs-human agreement per system, including Qwen-7B outputs. Then rewrite the intro bullet, abstract and conclusion so the structure claim matches Table `tab:zsbounds` and the few-shot results. For example: "no robust benefit; CIs exclude gains above ~3–5 points with no data; a small positive effect at 1–2 pairs cannot be ruled out." Drop "never significantly" where one Holm-significant positive result exists, and qualify "all three NLLB models" (600M overall is not significant).
2. **Strengthen the zero-data contribution with proper baselines and real-gap breadth.** Compare the mapped gloss with standard initializations from the vocabulary-extension literature (FOCUS/WECHSEL-style, or nearest-token copy of the gloss's first subword). Resolve the raw-vs-mapped gloss question, since both show +3.8 under the judge. Define the "per character" prior. If possible, test real held-out gaps beyond NLLB, for example by pooling more test data for M2M or MADLAD, so the cross-model claim doesn't rest only on forgetting.
3. **Cut and clean up.** Move the whole-input grid and the probing/erasure material to a short appendix note, or drop them. Thin out the inline statistics in the prose. Fix the Table `tab:zs` row label (literal tab in `\textquotesingle`), the stray midrule, the inconsistent stars in Table `tab:init`, and the unexplained "37" and "72" counts. Make sure every in-text count can be reconstructed from a table.
