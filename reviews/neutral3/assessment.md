# Assessment: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

**How I read it.** The Read tool could not render paper.pdf because poppler is not installed, and no Python PDF library was available. I therefore read main.tex with every macro expanded from macros.tex, plus all the `table_*.tex` files it `\input`s. I could not see the two figures (fewshot_judge.pdf, v2_erasure.pdf). The full data for the few-shot figure is in Appendix Table `tab:fewshot`, which I did read.

---

## 1. Claims and whether the evidence supports them

**C1. The coverage gap and the benchmark (§3).**
- Claim: NLLB lacks 1,048 of the 3,500 Tier-1 characters, and 32% of the 5,955 pooled WMT20/21 + FLORES+ sentences (1,914) contain an unknown character.
- These numbers are internally consistent. For example, 23,865 added rows = 27,584 − 3,719.
- They are well motivated and practically useful. The gap is real and under-appreciated, and this is a solid contribution.
- The benchmark (1,989 sentences with name and content-word targets) is a reasonable release. Its value depends on the targets being trustworthy (see W3).

**C2. One new embedding per missing character handles names and words, even with the model frozen; pinyin handles only names (§4, Table `remedies`).** This is well supported.
- On NLLB-3.3B, LoRA with `<unk>` kept does nothing (names 16→16%, words 49→46%).
- New embeddings + LoRA reach 53% names and 71% words. Frozen new rows reach 47% and 72%.
- The judge agrees: Qwen judge 16.4→26.9%, Gemma 31.9→47.3%.
- Pinyin + LoRA ties on names (54% vs 53%) and does not help words (46%).
- The pattern replicates on NLLB-600M, opus-mt and M2M (Appendix Table `remedies-app`), on Traditional script and Cantonese (Table `breadth`), and on WMT24++.
- The "byte-identical on unaffected sentences" check (378/378) is a nice touch.
- I checked the text numbers against Table `remedies`, Table `gemma` and Table `breadth`. All match, including the +25.1 pt gaps (71−46), +3.2 (13.8−10.6), and "roughly double" / "about half".
- One caveat: "the embedding, not the fine-tuning" is right for content words. On names the frozen model is 6 points below LoRA + embeddings (47 vs 53).
- An understated finding: Table `init` shows that a **pinyin initialization with full data** beats the mean on names (60%* vs 53%) without hurting words (73 vs 71). That is the best name result for any closed-vocabulary model in the paper, yet the recommended fix uses mean initialization and the main text never says this.

**C3. The dictionary ("meaning") prior for characters with no data recovers 91% (NLLB-3.3B) / 79% (NLLB-600M) of the full-training gain, and "this holds on new held-out splits" (abstract, §6).**
- *Arithmetic checks out:* (22.0−11.9)/(23.0−11.9) = 91% and (13.6−6.6)/(15.5−6.6) = 79%.
- *Problems with the claim:*
  - **Selection on the test split.** The stacked prior was chosen "among thirteen on the first held-out split", and the 91% is measured on that same split. The confirmation on splits 2 and 3 reports only the delta of encoder-entry + pinyin over the static gloss (+4.4/+5.9 vs +0.9/+1.6). It does not report the recovery ratio. So "this holds on new held-out splits" is true of the ordering, not of the headline 91%.
  - **The denominator is the weakest full-data configuration.** It uses mean-initialized rows trained on all pairs. Table `fewshot` shows that at 50 pairs, better initializations reach 24.9% (mapped gloss + pinyin) and 24.8% (per character) on 3.3B, and 17.9% (weighted) on 600M. Against those references the recovery is about 78% and about 62%. The 91% is therefore sensitive to the choice of ceiling.
  - **Pinyin alone beats "full training" on names.** Pinyin alone reaches 23.1% on name-only sentences, against 13.3% for the "all mined pairs" reference (Table `zs`). So the reference is not a ceiling, and a "share of gain recovered" framing is fragile.
  - **The stacked prior is not the strongest on NLLB-3.3B.** The text says adding pinyin and a variant row "gives the strongest prior". On 3.3B, plain "full entry, encoder + pinyin" scores 22.1% against 22.0% for the stacked prior, and 16.1%* against 9.8% on names.
  - **The text omits the LLM definition.** It describes the stacked prior as "adding pinyin and, where one exists, a known variant's row". The table row is "+ LLM definition + variant".
  - **No Gemma recovery ratio.** Gemma gains are given (+13.0 / +10.9), but no Gemma full-training reference, so a recovery ratio under the second judge cannot be computed.
  - **Meaning priors hurt names.** Full entry with the encoder: names 3.5% vs 8.4% for the mean (n.s.). The averaged 91% hides that this prior does well on words and poorly on names.
- *What is robust:*
  - The mapped meaning prior beats the mean in 6/6 split-model runs (Table `zs-rob`).
  - The shuffled-gloss control does nothing (−1.4).
  - Encoder-read entries beat static first glosses on all three NLLB sizes.
- I checked every delta in the "Sound helps names…" and "Reading the whole entry" paragraphs against Table `zs`. They match to within rounding (e.g., −4.5 in the text vs −4.6 computed from 8.1−12.7).
- Minor: "An LLM-written definition adds little beyond the full entry (+5.8)" is misleading. +5.8 is that prior's gain over the mean, which is *less* than the full entry's +7.3. It does not add to the full entry at all.

**C4. "By simulation, the same prior closes most of the gap to the original embedding in Chinese, Japanese, and German and on a second model family" (abstract); "in three languages and across model families" (conclusion).**
- **This is overstated.** Table `forget` gives gap closed of 36% (Chinese, NLLB), 27% (Chinese, M2M-100), 56% (Japanese) and 91% (German), with MADLAD at 14% (encoder) / 24% (static).
- "Most of the gap" is true only for Japanese and German. For Chinese, the paper's actual subject, it closes about a third on both model families.
- The German case (mean 8.5% vs true embedding 72%) is a very different regime from the Chinese ones.
- **Possible build error:** `table_forget.tex` exists, but main.tex never `\input`s it, while §6 cites "Table~\ref{tab:forget}". Unless the PDF was built from a different source, the forgetting table is missing from the paper and the reference renders as "??". I could not confirm this in the PDF.

**C5. Structure shows "no robust benefit"; "we bound their effect rather than only reporting non-significance" (§5, §6, Table `zsbounds`).** This is largely supported, but the strength of the framing (title, "drawing legs on a snake", conclusion) runs ahead of the bounds.
- *Supporting evidence:*
  - 0/37 structure comparisons are significant under the Qwen judge, and 1/24 under Gemma.
  - Radical initialization with data is never better (Table `init`).
  - Component embeddings trail plain character rows by 19 pt on names.
  - Structure regressions have negative cross-validated R².
  - The shuffled-label erasure control is well done.
- *The equivalence margin is wide.* It is ±3 points on base rates of 6.6–11.9%, which is up to about 45% relative on NLLB-600M. Only 31/37 cells are equivalent. The paper itself says the meaning effects are "about as large as the equivalence margin". The first-gloss static meaning prior (+2.5 on 600M, not significant; +3.0 on 3.3B) is the same size as effects the margin cannot exclude for structure.
- *The point estimates lean positive.* In Table `zsbounds`, 24 of 33 cells are positive: 9/11 on 600M and 10/11 on 1.3B. Structure is consistently positive on words in Table `zs` (+1.2 to +2.2).
- *The few-shot claim conflicts with the table.*
  - Text: structure priors "gain at most 1.4 points averaged over seeds (0 of 8 significant…, though all 16 averages are positive)".
  - Appendix Table `fewshot` shows larger single-run gains and one significant cell: radical at 2 pairs on NLLB-600M is +2.4 overall and +3.4* on words (14.3%* vs 10.9%).
  - The text and table apparently come from different runs (seed-averaged vs a single seed), but a reader sees the contradiction.
- *An honest summary:* the evidence shows that structure effects are small (about 0–2 points) and not reliably detectable. It does not show that they are zero. The paper half-concedes this ("structure may add a point or two at one or two pairs").
- *A possibly unfair comparison:* meaning got an "encoder-read full entry" upgrade that roughly doubled its effect, but structure got no analogous upgrade. One such test would be reading the *meaning* of the semantic radical (e.g., 氵 → "water") with the encoder. So the structure/meaning contrast partly reflects how much engineering each prior received.
- *The erasure experiment does not test what it claims.* After projection, probe accuracy is still 10.5–15.8%, which is 2–3× the 5.6% majority baseline (Table `probemt`). The radical information is only partly removed, so "erasure is inconclusive" is right, but the experiment is weaker than presented.

**C6. A byte-fallback LLM still outperforms every remedy (§4).**
- This is well supported and honestly reported. Qwen2.5-7B scores 47.3% under the Qwen judge and 78.2% under Gemma. Qwen2.5-1.5B (31.1%) already beats the best remedy (26.9%). WMT24++ is used as a contamination check.
- The cost paragraph frames the practical niche fairly: 2.1× throughput for NLLB-600M + fix over Qwen-1.5B.
- One coincidence could confuse readers: Qwen-7B under the Qwen judge and the best remedy under Gemma are both 47.3%, and both appear in the same sentence.

**C7. "Calibrated against human labels" (contribution 2, §4 judges paragraph).** This is not supported yet, because §7 is a placeholder. The contribution list currently states as done something that is pending.

**Other consistency notes:**
- **Seed counts.** The text says "3 seeds". Table `hyper` lists 5 seeds, and Table `decomp` / Table `gridnews` say "mean of 5 seeds". These may be different experiments, but it is not explained.
- **Orphan floats.** Table `decomp`, Table `examples`, Figure `erasure` and Table `hyper` are included but never referenced. Table `decomp` has unexplained rows ("Morphemes", "SentPiece").
- **Example caption.** The caption of Table `examples` calls the main-experiment test sentences "held-out sentences". That clashes with the paper's own use of "held-out" for zero-data characters.
- **Limitations repeats itself.** "The judges' absolute rates differ" appears twice, in nearly identical wording.
- **A confusing paragraph.** "Mapping matters less for the judge than for the dictionary metric … We therefore report the judge" (§6, Priors) is hard to follow. The justification for preferring the judge for zero-data results should be stated directly: the content-word metric is circular with dictionary-based priors.

---

## 2. Main strengths

1. **An important, under-documented practical problem, quantified clearly.** A third of the sentences in standard zh→en test sets are affected for NLLB, including about 30% of the most common characters. The released benchmark targets the affected words instead of sentence metrics that barely move (ΔCOMET of about 0.01).
2. **The names vs. content-words split.** This principled decomposition explains why pinyin looks good on one metric and bad on another. It is used consistently in the targets, the judge subsets and the zero-data priors.
3. **Unusually careful controls and statistics.**
   - LoRA with `<unk>` kept as a sanity baseline.
   - Shuffled pinyin and shuffled-gloss priors.
   - A shuffled-label erasure control.
   - A character-clustered bootstrap for per-character manipulations, with the widening factor reported.
   - Holm correction within stated families.
   - Equivalence tests instead of bare non-significance.
   - A second judge from another model family.
   - A post-cutoff test set.
   - Byte-identity of unaffected outputs.
4. **Breadth of replication.** Four MT models, three NLLB sizes for zero-data, three held-out splits, Traditional script and Cantonese, and a cross-lingual forgetting simulation (Japanese, German) that also gives an upper bound (the true embedding).
5. **Honest negative and limiting results.** The byte-fallback LLM wins, MADLAD is an exception, Cantonese uses converted training data, and model selection happened on split 1. Most caveats are disclosed somewhere.
6. **Actionable guidance.** Add rows (cheap, safe and frozen). For characters with no data, use a known variant if there is one, otherwise an encoder-read dictionary entry plus pinyin.

---

## 3. Main weaknesses (most important first)

1. **The headline zero-data number is selected and framed generously (§6, abstract, Table `zs`, Table `fewshot`).**
   - The 91% is computed on the split used to choose among 13 variants.
   - Its denominator is the weakest full-data configuration; better-initialized full training gives about 78% / 62%.
   - The ratio is not reported on the confirmation splits or under Gemma.
   - The chosen stacked prior is not the best on NLLB-3.3B, and it halves name accuracy compared with encoder + pinyin.
   - Fix: report the recovery ratio on splits 2 and 3, under both judges, against a stated ceiling. Then lead with the split-averaged figure.
2. **The cross-lingual / cross-family claim is overstated, and the forgetting table appears to be missing from the build (abstract, conclusion, §6 "Beyond NLLB and Chinese", `table_forget.tex`).** "Closes most of the gap" is false for Chinese on both NLLB (36%) and M2M (27%), which is the paper's actual subject. Real (non-simulated) zero-data evidence beyond NLLB is null or uninformative: 33, 77 and 19 held-out characters, and n = 19 sentences for MADLAD.
3. **All zero-data and structure conclusions rest on LLM judges, and the human evaluation is pending (§4 judges, §7).**
   - Under the Qwen judge, 16% of untouched outputs and 47% of Qwen-7B outputs are accepted. Gemma accepts about twice as many.
   - Per-item agreement between judges is κ 0.40–0.52, which is moderate.
   - The paper itself says the judges are good only for comparisons. In the zero-data section, where the dictionary metric is circular, the judge is the *only* evidence.
   - Same-family concerns remain: a Qwen judge scoring Qwen-7B outputs and Qwen-written definitions.
   - Absolute claims of the form "X% judged correct" cannot be interpreted until the human calibration exists.
4. **"Structure shows no robust benefit" is rhetorically stronger than the bounds (§5, §6, Table `zsbounds`, Table `fewshot`, title, conclusion).**
   - The ±3-point margin is about the same size as the meaning effects the paper celebrates.
   - Most structure point estimates are positive.
   - Table `fewshot` contains a significant radical effect that the text's "0 of 8" summary does not mention.
   - Structure never got the encoder-read upgrade that meaning got.
   - "Small and undetected at this sample size" is defensible. "Drawing legs on a snake" (adds nothing) is not quite shown.
5. **Novelty and related work.**
   - Vocabulary extension for unreadable scripts (Pfeiffer et al. 2021) and initialization from related tokens (WECHSEL, FOCUS, Hewitt) are established. The paper says so, and its novelty is mainly the comparison, the names/words analysis and the dictionary prior.
   - The dictionary prior is close to a long line of work the paper does not cite: computing embeddings for rare or unseen words from dictionary definitions or limited context. Examples are Hill et al. 2016, Bahdanau et al. 2017 ("on the fly" embeddings from definitions), Lazaridou et al. 2017, and Schick & Schütze's attentive mimicking / BERTRAM.
   - Classic unk-replacement and post-hoc transliteration baselines (e.g., alignment-based `<unk>` replacement with pinyin) are discussed but not run.
6. **Density and coherence of presentation (whole paper).**
   - Many experiments are squeezed into very compressed prose, with frequent forward references and dozens of named prior variants.
   - The "as the whole input" grid (Table `gridnews`, Table `decomp`) measures replacing *every* character on full newstest with 50–1,000 training pairs. That is a different question from OOV handling, and its result (decomposition everywhere is catastrophic) is unsurprising.
   - The probing/erasure appendix is similar.
   - Both feel like remnants of a separate study. Several floats are orphaned and some seed counts are inconsistent.
7. **Some important findings are understated.**
   - Pinyin initialization with full data is the best name configuration (Table `init`).
   - The meaning priors hurt names (Table `zs`).
   - The practical recommendation should probably be "pinyin-initialized new rows" for trained characters and "per-character choice" for zero-data characters, not mean-initialized rows plus a stacked prior.

---

## 4. Coherence as one paper

The paper mostly holds together. The organizing question, "what does a pretrained closed-vocabulary model need to handle an unreadable character?", connects the gap, the remedies comparison, the zero-data priors and the structure foil. The names (sound) vs. words (meaning) distinction runs through the whole paper, and it is the strongest unifying thread.

The seams of a merged paper still show:
- Structure is treated both as a remedy (§5) and as a zero-data prior (§6). The verdict is spread across two sections and the conclusion.
- The full-input decomposition grid and the probing/erasure work answer different questions (is structure decodable or usable *in general*?). They could be cut or shortened to a sentence.
- The forgetting simulation is a third experimental paradigm, and it carries a headline abstract claim with what may be a missing table.

A reader leaves with a clear practical message, but has to work hard to follow the evidence. The 8-page limit is visibly strained.

---

## 5. Estimated ARR scores

- **Soundness: 3.5.** The controls, clustered bootstraps, equivalence tests, second judge and replications are better than typical. However, the headline zero-data number is selected on its own evaluation split with a favourable denominator, the cross-lingual claim is overstated, and every zero-data conclusion rests on LLM judges that have not yet been calibrated against humans.
- **Excitement: 3.** The problem is real and practical, and the names/words lens and the null result on structure are useful. But the scope is narrow (zh→en, closed-vocabulary encoder-decoders), a byte-fallback LLM beats every remedy, and the core methods are adaptations of known vocabulary-extension and definition-embedding ideas.
- **Overall: 3 (Findings).** The work is careful and useful enough to publish. With the human evaluation completed and the abstract/claims tightened to what the tables show, it would be a credible 3.5 (borderline main).
- **Confidence: 4/5.** I checked the numbers in the text against all the tables in detail. I could not view the rendered PDF or the two figures, so layout, page count and the possibly missing forgetting table are unverified.

**How much the pending items matter.**
- *The human evaluation matters a lot.* The paper already claims in its contributions that the judges are "calibrated against human labels". The zero-data and structure sections have no non-LLM evidence apart from a circular dictionary metric. The Qwen-judging-Qwen comparison is explicitly deferred to the human labels. Without them I would cap Soundness at about 3.5. A clean human evaluation with reasonable judge agreement would move it to about 4. A poor one could undermine §6.
- *The repository link* is required for reproducibility and for the benchmark contribution, but it is easy to fix and does not affect the scientific assessment.

---

## 6. The three changes that would most improve the paper

1. **Finish the human evaluation, and rewrite the claims to match the tables.**
   - Complete §7 and report judge–human agreement per system, especially the Qwen judge on Qwen outputs and on the zero-data priors.
   - Until it is done, remove "calibrated against human labels" from the contributions.
   - Change "closes most of the gap … in Chinese, Japanese, and German" to the actual figures (about a third for Chinese on two model families; more for Japanese and German).
   - Fix the missing `\input{table_forget}`.
2. **Make the zero-data headline selection-free.**
   - Report the recovery ratio on held-out splits 2 and 3 (not used for selection), under both judges, against an explicitly chosen full-data ceiling. Include the best full-data initialization, not only mean initialization.
   - Report names and words separately, since the stacked prior trades names for words.
   - Pick the recommended prior on split 1 and report it only on splits 2 and 3.
3. **Recast the structure result as a bound, and give structure a fair upgrade.**
   - State the effect plainly: structure priors are within about ±1–2 points with mostly positive point estimates. Reconcile the text with the significant radical cell in Table `fewshot`.
   - Test an encoder-read "meaning of the semantic radical / components" prior, so structure gets the same treatment that doubled the meaning prior's effect.
   - Consider a smaller margin (or a relative one) with more held-out characters or splits.
   - Use the space freed by cutting or shrinking the full-input grid and the probing appendix for this, and for the missing related work on definition-based rare-word embeddings.
