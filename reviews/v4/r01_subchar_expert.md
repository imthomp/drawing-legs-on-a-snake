# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

**Reviewer persona:** sub-character modeling for Chinese NLP (radicals, components, Wubi/Cangjie, glyph features; I have published decomposition-based MT work).

## Paper summary

The paper measures how often closed-vocabulary pretrained MT models (mainly NLLB-200, also opus-mt, M2M-100, MADLAD-400) map Chinese characters to `<unk>`. For NLLB this affects 32% of pooled WMT20/21 and FLORES+ test sentences. The authors release the 1,989 affected sentences as a benchmark with name and content-word targets. They compare remedies on the same mined WMT19 pairs: LoRA alone, pinyin substitution, decomposition into components (with and without new component embeddings), and vocabulary extension with one new embedding row per missing character. They find that vocabulary extension is the only remedy that helps both names and content words, even with the model frozen (Tables 1, 2, 9). Section 6 argues that character structure "adds nothing" in any of the forms tested: radical-neighbour initialization, component embeddings, ridge-predicted embeddings from structure, stroke or glyph features, and whole-input radical, Wubi or Cangjie encodings. Section 7 proposes a zero-data initialization: a ridge map from the CC-CEDICT gloss embedding into the character embedding space, added to the pinyin embedding. It improves LLM-judged accuracy for held-out characters with zero to two training pairs (Tables 4, 5, 6; Figure 1).

## Strengths

- **The problem is real and well quantified.** The coverage analysis in §3 is useful on its own: 3,719 of 27,584 CJK characters for NLLB, 32% of sentences affected even though only 3.2% of characters are. The released benchmark, which comes with name and content-word targets, lets future work measure the gap on the words it actually breaks, not through sentence-level COMET.
- **The name vs. content-word split is a good analytical device.** It cleanly explains why pinyin substitution looks competitive on names and fails on content words (Table 1: 54% vs. 53% names, 46% vs. 71% words). The judge reproduces the split without a dictionary (§5, name-only 31.8% vs. 30.7%, rest 19.0% vs. 26.1%).
- **The "LoRA alone does nothing" control is decisive.** Compared with the frozen-model new-embedding result (Table 1), it shows the bottleneck is representational, not a lack of data.
- **Robustness checks are good for an MT paper:** 3 seeds, Traditional Mandarin and Cantonese (Table 2), post-cutoff WMT24++, multiple held-out splits (Table 5), Holm correction, paired bootstrap.
- **The authors show unusual candour about circularity.** The CC-CEDICT gloss initialization shares a dictionary with the content-word metric, and the authors spell out the consequence (+18.5 dictionary metric vs. +3.8 judge for the raw gloss, §7). This is why they add a dictionary-free judge.
- **The shuffled-label control in the erasure analysis (Appendix A, Figure 2) is sound practice.** Without it, the probe result would have been over-read.
- **The zero-data prior is practically useful and cheap.** The weighted 2:1 mapped-gloss-plus-pinyin initialization wins in 6/6 split-model runs (Table 5).

## Weaknesses (most serious first)

1. **The one structure method that is designed to generalize to unseen characters was never tested on unseen characters (§6 "As components", §7, Table 4, Figure 1).** The motivation for component embeddings, and the argument of Saunders et al. (2020), is compositional generalization. A character never seen in training gets a representation from components that were trained inside *other* characters. In this paper, component embeddings + LoRA are evaluated only in the §5 regime (Table 1), where 84–94% of targets appear in the mined pairs for that very character. There, a dedicated per-character row has an obvious advantage: it can simply memorize the mapping. The zero-data and few-shot experiments in §7 (Table 4, Table 6, Figure 1), where a compositional method should win, compare only *initializations of a per-character row* (radical mean, ridge-predicted from structure). The component-embedding model is not among them. The headline claim that "structure never beats a plain character embedding" therefore rests on the regime least favourable to structure. In my view this is the single largest gap in the paper. Held-out characters whose components (or unknown components) are trained via other characters are exactly the test that matters.

2. **The structure predictors get a much smaller and noisier training set than the gloss predictor they lose to (§6 vs. §7).** §6 says the structure ridge regressions are fit "to the trained embeddings of the other new characters". That is roughly 600 targets, and each is itself trained from at most 50 pairs starting from the mean, so it is mostly mean plus a small delta. In contrast, the mapped-gloss ridge (§7) is "fit on known characters", i.e. on the 3,719 pretrained embeddings, which are well estimated. This asymmetry in data budget and target quality alone could explain why structure predictors "track the mean" (Table 4) while mapped gloss does not. A fair comparison fits both predictors on the same targets, ideally the known characters. The structure features can be computed for known characters just as easily (components, Kangxi radical, strokes, glyph).

3. **The structure predictors are too weak to support a strong negative claim (§6, Table 4).**
   - Linear ridge from a *rendered glyph* (raw pixels?) to a 1024-d embedding is not a glyph model. Glyce (Meng et al., 2019), cited by the authors, uses a CNN with auxiliary objectives for a reason. A pretrained vision encoder or a CNN would be the minimum.
   - Ridge from bag-of-components plus Kangxi radical ignores component *position and role* (IDS structure), and above all the semantic/phonetic distinction.
   - There is a well-established literature on learning to predict embeddings from subword structure: Mimick (Pinter et al., 2017), attentive mimicking and BERTRAM (Schick and Schütze). A small BiGRU or attention composer over IDS components, Wubi/Cangjie codes or stroke n-grams, trained to reproduce the 3,719 known NLLB embeddings, is the obvious strong structure baseline. It is cheap and it is missing.

4. **The radical prior is close to the mean initialization by construction, and it conflates semantic and phonetic components (§6, Table 3).** The prior is an IDF-weighted mean over *all* known characters that share *any* component. The authors report a median cosine of 0.86 to the global mean. In other words, the prior is mostly the mean, so it is unsurprising that it behaves like the mean. Roughly 80% of characters are phono-semantic compounds, and the two halves carry different information:
   - The semantic radical carries category (氵 water, 钅 metal, 疒 illness, 鱼 fish, 鸟 bird).
   - The phonetic component carries sound (e.g. 薛 is read like 辥; 靳 like 斤).

   The paper shows that sound is what helps names (pinyin prior, Tables 3, 4). A *phonetic-component* prior (initialize from known characters sharing the phonetic component) is a structure method that could recover part of that sound signal. A *semantic-radical-only* prior would be the right test for content words. Neither is run. The paper's own data hint at this division: in Table 4 the radical init is numerically above the mean on the words subset for all three NLLB models (7.2→9.2, 12.7→14.2 on 600M and 3.3B; 1.3B "all" 10.3→11.2), and *below* the mean on names (3.5→2.1, 8.4→4.2). In Table 6 the radical prior is significantly better than the mean on NLLB-600M words at 2 pairs (14.3%\*). So the "1 of 54 significant" comparisons is a *positive* result for structure on content words. This pattern is what one expects from a semantic-radical signal diluted by phonetic-component noise. It is the opposite of "adds nothing".

5. **"Adds nothing" is argued from non-significance in underpowered comparisons (§6, abstract, conclusion).** The zero-data words subset has 663 sentences. Many structure-vs-mean differences in Table 4 are +1.5 to +2.0 points, of the same order as the mapped-gloss gains that *are* reported as wins (e.g. +3.8\*). Failing to reject the null is not evidence of no effect. To claim "nothing", the paper needs equivalence tests (TOST) with a stated smallest effect of interest, or at least CIs on the structure-minus-mean differences. As it stands, the data support "we find no significant benefit from these structure priors". They do not support the title-level and abstract-level claim that structure "adds nothing" and is "legs on a snake".

6. **The whole-input decomposition grid (§6 "As the whole input", Tables 10, 12) cannot test the value of structure, and the paper's own controls show this.** Replacing *all* characters with radicals, Wubi or Cangjie codes in a model pretrained on characters, then giving it 1,000 LoRA pairs, measures distribution shift from pretraining, not the information content of structure. Byte input and random token indices lose about the same 0.33–0.57 COMET. That means the experiment cannot tell an informative representation from an uninformative one; it has no power to detect what structure adds. Counting this as one of the "five places" where structure fails is misleading. Either drop it from the structure argument or reframe it explicitly as "pretrained character models cannot be re-tokenized cheaply". Prior work on Wubi/radical input trained from scratch (Zhang et al., 2019; Zhang and Komachi, 2018), which the Limitations section concedes, is not addressed by this grid.

7. **The component-embedding remedy in §5 is set up to lose on capacity and architecture (§4, §5, Table 1, Table 17).**
   - Decomposition turns one character into several tokens. This changes sequence length and positions in a model that never saw such input, and the model must learn composition through LoRA at rank 16 on query/value projections only, with lr 5e-5, batch 4, 5 epochs (if Table 17 applies; the paper does not say whether these settings are shared by the coverage experiments).
   - A single-slot new embedding needs no composition at all.
   - The fair hybrid, standard in the radical-embedding literature (Sun et al., 2014; Li et al., 2015; Yu et al., 2017), is never tested. It keeps one slot per character and sets e_char = e_free + g · f(components), so structure contributes through a learned composer f and the free vector absorbs whatever data exists.
   - There is no hyperparameter search for any method; one configuration is shared across all of them.
   - Decomposition depth is not specified. 1,792 of 3,453 components are themselves unknown to NLLB (§6), which suggests one-level IDS. Recursive decomposition down to known components would remove much of that failure mode, and it is not reported.

8. **The test population is dominated by name characters, where structure is least expected to carry meaning (§3, §4, Table 4: 143 name-only vs. 663 other sentences; Table 11 examples 薛, 靳, 淀).** Rare characters in news text are mostly surnames, given names and toponyms. Their semantic radical is irrelevant to the translation, which is a transliteration. Rare characters whose radical *is* informative (chemical elements 铼 氙 钒, illnesses with 疒, fish and bird species, plant names with 艹/木) are probably a small share of the content-word targets. The paper should break the content-word results down by semantic transparency of the radical, or at least by semantic class. Without that, a reader cannot tell whether structure fails generally or only on a population where it was never expected to help.

9. **The embedding-content analysis cannot measure "shape" fairly (§6 "What the embeddings learn").**
   - The training signal is Zh→En translation, which by construction rewards meaning and sound. The delta (trained row minus init) has no reason to encode shape.
   - The quantities are not commensurable: cosine to one gloss or pinyin embedding vs. cosine to the mean of same-radical known characters.
   - The meaning measure again goes through CC-CEDICT.

   "Trained embeddings encode meaning far more than shape" may well be true, but this measurement does not show that structure would be *useless as a prior*. Those are separate claims.

10. **The erasure experiment does not erase (Appendix A, Table 16).** After projection, radical probe accuracy is still 10.5–16.2%, i.e. 2–3× the 5.6% majority baseline. A single INLP step removed only part of the information. The "inconclusive" verdict is honest, but it is weaker than stated: the intervention never removed the variable. Table 15 (mBERT/XLM-R, Japanese/Korean transfer) does not bear on any MT claim and reads like material from another project.

11. **The LLM judge is under-documented and the Qwen comparison carries a judge-family confound (§4, Appendix B).** The "Judge prompt" in Appendix B is a *pairwise A/B adequacy/fluency* prompt with a "Winner" field. §4, by contrast, describes a *binary* judge ("whether the output conveys the marked words correctly", P(yes) > 0.5). The prompt behind every judge number in Tables 1, 2, 4, 5 and 6 therefore appears not to be shown. In addition, the judge is Qwen2.5-32B and the byte-fallback reference is Qwen2.5-7B (47.3%), so a same-family preference cannot be ruled out for that row. The human evaluation (§8) is pending. It matters a great deal for the §7 structure-vs-mean comparisons, where differences of 1–2 points sit inside plausible judge noise. Until it exists, "the judge is strict in absolute terms" is an unquantified caveat on every judge number.

12. **Smaller presentation issues.**
    - §6 says "We tested five places", but only four structure uses are listed, plus an analysis. The abstract lists four.
    - The 2:1 weighting was chosen after seeing split-1 results (Limitations). This is acknowledged and partly re-validated, but split 1 is still the split reported in Table 4.
    - The paper does not state which decomposition resource (cjkvi-ids, CHISE, Unihan kRSKangXi, etc.) is used, or its coverage of the 865 rare characters. For rare characters, IDS quality varies a lot.

## Questions for the authors

1. Can you run the component-embedding model (Table 1 "component emb. + LoRA") in the §7 held-out setting, where the held-out characters' own pairs are removed but their components are trained via other characters? How many held-out characters have all components either known or trained through other characters?
2. Why were the structure ridge predictors fit on the trained embeddings of other *new* characters rather than on the 3,719 known characters, as the mapped gloss is? What happens when both are fit on known characters?
3. What exactly is the glyph feature (resolution, raw pixels vs. learned features)? Did you try any nonlinear predictor (MLP, small CNN, BiGRU over components or codes)?
4. Does the radical initialization use all components or only the semantic radical? Can you report a semantic-radical-only prior and a phonetic-component-only prior separately, especially the latter on names?
5. Which IDS/decomposition resource do you use, to what depth, and what is its coverage on the 865 NLLB-unknown characters?
6. Do the Table 17 hyperparameters (rank 16 on q/v, lr 5e-5, 5 epochs) apply to the §5 coverage experiments? Was the learning rate for new embedding rows and component rows tuned separately?
7. Can you provide equivalence tests or CIs for structure-minus-mean in Table 4 and Figure 1? What is the smallest effect you would consider meaningful?
8. What fraction of the 1,080 content-word targets involve a character whose semantic radical is transparent to the gloss? How do the structure priors do on that subset?
9. Please provide the actual binary judge prompt used in §4. Is the Appendix B prompt the one used for Table 13 only?
10. Does the component-embedding variant use one-level decomposition, and does recursive decomposition to known components change Table 1?

## Missing references

- Pinter, Guthrie, and Eisenstein (2017). *Mimicking Word Embeddings using Subword RNNs.* EMNLP. Predicts embeddings for OOV items from subunits, which is directly the missing strong structure predictor.
- Schick and Schütze (2019). *Attentive Mimicking: Better Word Embeddings by Attending to Informative Contexts.* NAACL. Also Schick and Schütze (2020), *BERTRAM: Improved Word Embeddings Have Big Impact on Contextualized Model Performance.* ACL. Both cover rare-word embedding prediction for pretrained models.
- Shi et al. (2015). *Radical Embedding: Delving Deeper to Chinese Radicals.* ACL.
- Li et al. (2015). *Component-Enhanced Chinese Character Embeddings.* EMNLP.
- Yu et al. (2017). *Joint Embeddings of Chinese Words, Characters, and Fine-grained Subcharacter Components.* EMNLP.
- Cao et al. (2018). *cw2vec: Learning Chinese Word Embeddings with Stroke n-gram Information.* AAAI.
- Liu et al. (2017). *Learning Character-level Compositionality with Visual Features.* ACL. Visual glyph features are useful specifically for rare characters.
- Su and Lee (2017). *Learning Chinese Word Representations From Glyphs of Characters.* EMNLP.
- Zhang and LeCun (2017). *Which Encoding is the Best for Text Classification in Chinese, English, Japanese and Korean?* arXiv. Compares romanization and character/byte encodings, relevant to the whole-input grid.

## Scores

- **Soundness:** 3 / 5. The coverage and remedy results (§3, §5) are well supported. The structure-negative claim (§6) and its framing are not, for the reasons above.
- **Excitement:** 2.5 / 5. Vocabulary extension for missing tokens is a known technique. The benchmark and the gloss-plus-pinyin prior are useful. The provocative structure claim would be exciting if it were established.
- **Overall Assessment:** 2.5 / 5 (borderline Findings).
- **Reviewer Confidence:** 4 / 5.

## What would raise my Overall score by one point (prioritized)

1. **Test compositional structure where it should win.** Run component embeddings (with recursive decomposition to known components) in the §7 zero-data and 1/2/5-pair settings, and compare against the weighted 2:1 prior on the same held-out characters. If a plain row with the gloss-plus-pinyin prior still wins, the structure claim becomes far more credible.
2. **Give structure a fair predictor and the same data budget as the gloss map.** Fit all predictors (structure, glyph, gloss) on the 3,719 known characters. Add a nonlinear Mimick-style composer (BiGRU or attention over IDS components, Wubi/Cangjie codes or stroke n-grams) and a pretrained glyph encoder. Report these in Table 4 and Figure 1.
3. **Separate semantic and phonetic components.** Add a semantic-radical-only prior (evaluated on content words) and a phonetic-component-only prior (evaluated on names). Break content-word results down by radical transparency or semantic class.
4. **Replace "adds nothing" with what the statistics support.** Use equivalence tests or CIs on structure-minus-mean. Drop the whole-input grid (Tables 10, 12) from the structure argument, since random indices and bytes lose as much as radicals. Tone down the title idiom and the abstract unless items 1–3 confirm the negative result.
5. **Test the hybrid single-slot method.** e_char = e_free + g · f(structure), trained jointly, with LoRA on all linear layers and a small learning-rate sweep for every method, including the component variant.
6. **Finish the human evaluation and document the judge.** Include structure-vs-mean items in the zero-data annotation set, not only mean vs. weighted vs. pinyin. Publish the actual binary judge prompt, and add a non-Qwen judge for the Qwen2.5-7B row.
