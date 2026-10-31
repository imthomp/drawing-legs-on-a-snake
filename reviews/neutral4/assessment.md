# Assessment: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

*How I read it:* the PDF would not render here because no PDF tool (poppler/pdftotext/pypdf) is installed. I read `main.tex` with every macro replaced by its value from `macros.tex`, along with all the `table_*.tex`, `appendix_tables.tex` and `examples_table.tex` files. I could not see the two figures (few-shot curve and erasure), but the few-shot numbers are also in Appendix Table `tab:fewshot`. I could not check page length or layout.

---

## 1. Claims and whether the evidence supports them

**C1. The coverage gap is real and large (Sec. 3).** NLLB-200 has a token for 3,719 of 27,584 CJK characters. It lacks 1,048 of the 3,500 Tier-1 common characters. 32% of the 5,955 pooled WMT20/21 and FLORES+ sentences (1,914) contain a character it maps to `<unk>`.
*Supported.* The derived numbers are internally consistent: 23,865 added rows = 27,584 − 3,719, and 24M parameters ≈ 23,865 × 1024. This is a useful and somewhat underappreciated fact. One caveat: the unknown characters make up only 3.2% of characters in affected sentences, and COMET moves by +0.009 at most for the best remedy. Sentence-level impact is therefore small, which the paper says openly.

**C2. One new embedding per missing character fixes names and content words, even with the model frozen. LoRA alone does nothing. Pinyin fixes names only (Sec. 4, Table `tab:remedies`).**
*Well supported.* The text matches the table: names 16→53%, words 49→71%, frozen 47/72%, judge 16.4→26.9% (Gemma 31.9→47.3%). Pinyin+LoRA gets 54% names but 46% words. The LoRA-alone row is a good sanity control. The result holds under:
- both judges (Table `tab:gemma`);
- MetricX (Table `tab:unk`);
- four model families for name recovery;
- Traditional script and Cantonese (Table `tab:breadth`);
- the post-cutoff WMT24++ set.

The finding is unsurprising, though: a model cannot learn from `<unk>`, and giving it a trainable slot lets it learn. It is careful confirmation of an expected result, not a discovery. Most of the gain comes from characters whose targets appear in the mined training pairs (84% and 94%), and the paper says so.

One number to double-check: the content-word lead of new embeddings + LoRA is "+25.1 pt" both over LoRA alone and over pinyin + LoRA. That is possible, since both show 46%, but it should be confirmed rather than taken as a copy.

**C3. Character structure shows "no robust benefit" in any use, and the paper bounds it (Secs. 5–6, Tables `tab:init`, `tab:zsbounds`, `tab:fewshot`, `tab:forget`).**
*Mostly supported as a negative result. The framing is somewhat stronger than the data.*
- **Zero-data setting:** 0 of 37 structure-vs-mean comparisons are significant, and 31 of 37 are equivalent within ±3 points.
  - The ±3-point margin is large next to mean baselines of 6.6–11.9%, i.e. 25–45% relative.
  - The paper itself admits the meaning effects are "about as large as the equivalence margin."
  - On the confirmatory splits, the recommended meaning prior gains only +3.9 to +5.9. So the bounds cannot rule out a structure effect of half the size of the positive result the paper promotes.
- **The point estimates lean positive.** By my count, 24 of the 33 cells in Table `tab:zsbounds` are positive: 9/11 on 600M, 10/11 on 1.3B, 5/11 on 3.3B. All 16 three-seed few-shot averages are positive (Sec. 6, "A few pairs").
- **What this supports:** "small, at most a point or two, not reliably detectable." The paper says this in its hedges. But the title, the idiom framing, and the Conclusion ("drawing legs on a snake… shows no robust benefit") lean toward "useless."
- **The whole-input experiments are a strawman.** They replace every character with radicals or input codes in a pretrained model (Table `tab:decomp`, 72/72 comparisons, ΔCOMET ≈ −0.36 to −0.53, no better than random-index inputs). The paper concedes this "shows only that decomposition is no substitute for characters," but it still counts this as one of the "five uses" in which structure fails. It should not carry weight in the headline.
- **Fair framing:** the paper says it does not test training from scratch or structure added during pretraining, which is where prior work reports gains.

**C4. A dictionary-meaning prior works for characters with no data. "Full entry, encoder-read, mapped, + pinyin recovers 92% of the gain" of full training on NLLB-3.3B (abstract, Sec. 6).**
*Partly supported. The 92% headline is optimistically biased.*
- The arithmetic checks: (22.1−11.9)/(23.0−11.9) = 92%, and 600M gives 75%.
- But Sec. 6 says the variant was "chosen among thirteen on the first held-out split," and both 92% and 75% are measured on that same split.
- On the two splits fixed in advance, the same prior gains +4.4 and +5.9 points on NLLB-3.3B, versus +10.2 on split 1. That is roughly half, a textbook winner's-curse shrinkage.
- No full-training reference is reported for splits 2 and 3, so the reader cannot compute the "recovered share" on clean data. It is likely well below 92%.
- The abstract does give the confirmatory 3.9–5.9 range. But leading with 92% overstates what a practitioner should expect.
- The same paragraph shows the simpler **static first-gloss mapped prior** falls to +0.9 and +1.6 on NLLB-3.3B splits 2/3, not significant. Yet Sec. 6 uses that prior, on split 1, to argue "meaning helps words" and for the shuffled-gloss control. Its replication failure deserves explicit discussion.
- The 2:1 weighting and the stacking choices were also tuned on split 1. The Limitations section says this, which is good.
- **Practical scope is narrow:**
  - The lead of the combined prior over the mean is gone by two training pairs on NLLB-3.3B (Table `tab:fewshot`).
  - 861 of 865 test-set unknown characters do have mined pairs (Sec. 6), so in this test distribution truly zero-data characters are almost nonexistent; the paper creates them by holding characters out.
  - The paper never estimates how often zero- or one-pair characters occur in realistic input. That is the quantity that sets how much the prior matters.

**C5. The prior generalizes across languages and model families by simulation (Table `tab:forget`).**
*Supported in the abstract, overstated in the Conclusion.*
- The gap-closed figures check out from the table: Chinese NLLB 36%, M2M 27%, Japanese 56%, German 91%, MADLAD encoder 14% (static 24%).
- The abstract's "27–56% … in Chinese and Japanese" leaves out MADLAD, but it flags MADLAD separately.
- The Conclusion says the prior "recovers most of what training data would give, in three languages and across model families." For Chinese and Japanese the measured share is 27–56% of the gap to the *original* embedding, which is not "most." On MADLAD the recommended encoder-read prior closes 14%.
- The forgetting protocol substitutes common known characters, which are unlike real gaps; the paper acknowledges this.
- German's +27.7 from subword pieces is not really "character structure." It is a different construct, and leaning on it for "structure helps when its parts are meaningful" is an extrapolation.

**C6. A byte-fallback LLM beats every remedy (Sec. 4).** Qwen2.5-7B scores 47.3% judged correct (Gemma 78.2%) against the best remedy's 26.9% (47.3%). Qwen2.5-1.5B already scores 31.1%. On WMT24++ Qwen leads by +21.0 points.
*Supported and honestly reported.* The Gemma cross-check addresses Qwen judging Qwen. But this result weakens the practical case for the paper.
- The deployment argument is thin. NLLB-600M with the fix gets 17.6% versus Qwen2.5-1.5B's 31.1%, at 2.1× the throughput.
- "NLLB-3.3B with the fix costs about as much as Qwen2.5-1.5B" comes with no number.
- Qwen is also better on general newstest (raw COMET 0.826 vs. 0.810, Table `tab:decomp`).
- The strongest case for the fix is "kept for language coverage," i.e. Chinese into low-resource target languages where LLMs are weak. That case is never tested; every experiment is zh→en.

**C7. Contribution bullet: "two LLM judges … calibrated against human labels."**
*Not supported in the current draft.* Sec. 7 is a placeholder. The Introduction and Setup state the calibration as done ("calibrate them against human labels (§7)"). Until it exists, this is an overclaim.

**Other text–table checks.** I spot-checked about 50 numbers. All matched the tables or the arithmetic, including:
- breadth ratios;
- deltas in Table `tab:zs` (+7.3, +5.2, +6.3, +14.7, −4.5 (table −4.6, rounding), +2.5, +3.0);
- the zero-data robustness table (6 of 6);
- few-shot claims (radical, NLLB-600M, 2 pairs, the only survivor; mean names ≤4.2%);
- the initialization result (−3.0 on 600M names);
- the WMT24++ lead.

I found no outright number mismatch. The problems are about selection and framing, not transcription.

**Clarity issues that cause apparent inconsistencies:**
- Two different "combined" priors appear in Sec. 6: "weighted 2:1" (static gloss + pinyin, 11.9→17.9) and "full entry, encoder + pinyin" (11.9→22.1). Only the second is in Table `tab:zs`; the first appears only in Table `tab:zs-rob` and `tab:fewshot`. Readers will confuse them.
- The "Priors" paragraph's reason for reporting the judge rather than the content-word metric is hard to follow.

## 2. Main strengths

1. **Careful controls.** These include the LoRA-with-`<unk>` control, shuffled-gloss and shuffled-pinyin controls, shuffled-label erasure controls, and structure regressions fit exactly like the meaning prior (`KPStruct`, R² ≤ 0). The last one rules out "structure lost because of how it was fit." These controls are better than typical for this literature.
2. **It reports equivalence bounds, not just non-significance.** Table `tab:zsbounds` uses a character-clustered bootstrap, and the paper notes the clustering widens intervals by 1.18×. It discloses the selection protocol and uses held-out confirmatory splits.
3. **Breadth of robustness checks.** It uses two judges from different model families (65 of 68 significance agreements), several model families, Traditional/Cantonese, a post-cutoff test set, 3 seeds, MetricX alongside COMET, and a hand check of name-target false positives.
4. **Separating names (sound) from content words (meaning)** is a clear organizing idea, and the results bear it out cleanly: pinyin helps names and hurts other words, meaning does the reverse.
5. **Practical artifacts.** The frozen fix leaves unaffected outputs byte-identical. It adds 4.0% / 1.5% parameters. The benchmark has name and word targets.
6. **Candour about limits.** The LLM baseline wins, MADLAD is a failure case, Qwen may have been contaminated, and the Cantonese training data is converted Mandarin.

## 3. Main weaknesses (most important first)

1. **The headline zero-data number comes from the selection split (Sec. 6, abstract).** "92%" (and 75%) are measured on the split used to choose among 13 variants. On fresh splits the gain roughly halves (+10.2 → +4.4/+5.9 on NLLB-3.3B). The simpler mapped-first-gloss prior, central to the "meaning helps words" argument, is not significant on either fresh NLLB-3.3B split (+0.9, +1.6). The abstract should lead with confirmatory numbers and report the recovered share on splits 2/3.
2. **No human validation; all fine-grained comparisons rest on LLM judges (Secs. 4, 6, 7).** The judges differ about 2× on absolute rates and have only moderate per-item agreement (κ 0.40–0.52). Sec. 6, Table `tab:breadth` and Table `tab:forget` are judge-only, mostly Qwen-only (Gemma deltas are given only for the headline prior). Effects of 3–6 points on a judge with κ≈0.45, on subsets as small as 143 name-only sentences, need human calibration. The paper itself describes the judges as "calibrated against human labels" before that has happened.
3. **The "structure is useless" framing exceeds the bounds (title, Conclusion, Sec. 5–6).** The ±3-point margin is about the size of the positive effects, and most point estimates are positive. The whole-input experiment is a strawman counted as evidence. The paper does not test the settings where prior work found gains (from-scratch training, structure during pretraining). Phrase it as "at most ~1–3 points; not detectable here."
4. **Weak practical motivation (Sec. 4, "When the fix is the right choice").**
   - A 1.5B byte-fallback LLM beats every remedy, and Qwen is better overall.
   - The zero-data prior stops mattering after two training pairs.
   - Nearly all real test-set unknown characters have mined pairs.
   - The deployment niche ("kept for language coverage") is asserted, not shown: there are no zh→X experiments with X a low-resource NLLB language.
   - There is no estimate of how often zero- or one-pair characters occur in realistic text.
5. **Missing zero-data baselines (Sec. 6).** FOCUS-style gloss neighbours are included. But there is no comparison to learned embedding predictors, such as the zero-shot tokenizer-transfer hypernetwork (Minixhofer et al. 2024, cited) or a definition encoder in the Hill/Bahdanau style (cited). The claim that "the map into the embedding space carries the gain" rests on +2.5 vs. +3.0, a difference that was not tested.
6. **Limited novelty of the main positive results.** Vocabulary extension with trainable rows (Artetxe et al. 2020; Pfeiffer et al. 2021) and dictionary-based embedding prediction (Hill et al. 2016) are established. The contribution is a careful application and comparison for CJK OOV in NMT, plus a negative result.
7. **Metric design favours some remedies (Sec. 4 "Targets").**
   - Name targets require exact pinyin-segmentable reference words, which favours pinyin approaches and misses Cantonese or Wade-Giles romanizations.
   - The content-word metric is inflated by gloss input (65%) and partly answered by the known half of two-character words (untouched model 49%).
   - The paper discloses both and uses the judge to compensate, which is another reason the human evaluation matters.
8. **Density and readability.** Nearly every sentence carries several numbers, there are many named variants, and the term "frozen fix" carries a lot. The probing/erasure appendix and the initialization-fidelity appendix are tangential. A reader has trouble tracking which prior is which (see the two "combined" priors above).

## 4. Coherence as one paper

It is mostly coherent around one question: what does a pretrained closed-vocabulary model need to handle characters it cannot read? The names-vs-words split ties Secs. 4 and 6 together. However, the paper carries several threads at once:
- a benchmark;
- a remedy comparison;
- a structure negative result;
- a zero-data prior method;
- a cross-lingual forgetting simulation;
- cost analysis;
- probing and erasure.

The title and idiom put the negative structure result in front. The most novel positive contribution, the dictionary prior, and the most solid one, the embedding fix, sit underneath it. The paper reads as two papers merged, "structure doesn't help pretrained MT" and "meaning priors for unseen characters," which share infrastructure but compete for space. That is workable for a long paper, but the framing should pick a lead: either the remedy comparison with the structure null as one finding, or the zero-data prior.

## 5. Estimated ARR scores

- **Soundness: 3.5 / 5.** The experiments are carefully controlled and statistically disciplined, with clustered bootstraps, equivalence bounds and confirmatory splits. But the headline zero-data figure comes from the selection split, and every fine-grained result rests on unvalidated LLM judges.
- **Excitement: 2.5–3 / 5.** It is a thorough, useful engineering study with a clean names/meaning story. The core positive result is expected, the structure result is a qualified null, and a small byte-fallback LLM beats everything, which limits the impact.
- **Overall: 3 / 5 (Findings).** A solid, honest empirical paper whose claims need recalibrating. It could reach 3.5 if the human evaluation confirms the judge rankings and the zero-data headline is restated on confirmatory splits.
- **Confidence: 4 / 5.** I checked numbers closely against the tables. I could not view the rendered PDF or figures, and I did not re-check the cited prior work.

**How much the [PENDING] items matter.**
- *Human evaluation: a lot.* Weakness 2 is the main threat to soundness, and the contributions list already claims calibration. Without it, I would expect reviewers to cap Soundness at about 3. If it comes in with acceptable agreement and confirms the system rankings, including Qwen's lead without self-preference, it lifts both Soundness and confidence.
- *Repository link: little for the score.* Anonymous code and data in the supplement would suffice. But the benchmark is listed as a contribution, so reviewers will want the data available at review time.

## 6. Three changes that would most improve the paper

1. **Restate the zero-data results on the confirmatory splits.**
   - Report full-training references for splits 2 and 3, and the recovered share there (likely around 40–55%, not 92%).
   - Make that the abstract number.
   - Discuss openly that the mapped-first-gloss prior does not replicate on NLLB-3.3B.
   - Ideally, also report the stacked or recommended prior averaged over all three splits.
2. **Complete the human evaluation and use it to validate the judge on the comparisons that matter.** That means per-system judge accuracy against humans, especially Qwen-judges-Qwen, and a check on the 3–6-point zero-data deltas. Until then, remove "calibrated against human labels" from the contributions and Setup.
3. **Recalibrate the structure claim and sharpen the practical case.**
   - Phrase the structure result as an upper bound (about 1–3 points) rather than "drawing legs."
   - Drop the whole-input strawman from the "five uses" count.
   - Add one experiment where the fix plausibly beats LLMs: Chinese into low-resource NLLB target languages.
   - Estimate how often zero- or few-pair characters appear in realistic input, so readers can judge when the dictionary prior matters.
   - If space allows, compare against a learned embedding predictor such as ZeTT.
