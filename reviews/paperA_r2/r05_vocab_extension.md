# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: vocabulary extension and embedding initialization (WECHSEL, FOCUS, OFA, ZeTT, Hewitt's mean init).

## Paper summary

The paper starts from a real coverage problem. NLLB-200 has single-character tokens for only 3,719 of 27,584 CJK characters and maps the rest to `<unk>`. As a result, 32% of the 5,955 pooled WMT20/21 + FLORES+ zh sentences contain at least one unreadable character, even though those characters are only 3.2% of the characters in the affected sentences. The paper compares source-side remedies on four pretrained MT models (NLLB-600M/3.3B, opus-mt, M2M-100 1.2B):

- LoRA with `<unk>` kept
- pinyin substitution, at inference or with LoRA
- decomposition into components, with and without new component embeddings
- vocabulary extension: one new embedding row per missing character, mean-initialized, trained on up to 50 mined WMT19 pairs per character, with the model frozen or with LoRA

Evaluation uses two proxies. Name recovery counts pinyin-romanized reference words. Content-word recovery uses CC-CEDICT glosses found in the reference. Two LLM judges (Qwen2.5-32B, Gemma-2-27B) also decide whether the marked words are translated correctly. The main findings:

1. Vocabulary extension fixes names and content words, even with the model frozen. Unaffected outputs stay byte-identical.
2. Pinyin recovers names but not content words.
3. LoRA without new rows does nothing.
4. Character structure never beats a plain embedding. This covers IDF-weighted radical initialization, ridge-predicted initializations from components, strokes, or glyphs, component embeddings, and whole-input decomposition. For held-out "zero-data" characters, the paper reports structure priors as statistically equivalent to the mean within ±3 judge points.
5. A byte-fallback LLM (Qwen2.5, even at 1.5B) beats every remedy.

The paper also releases a benchmark of 1,989 affected sentences with name and content-word targets. A human evaluation is announced (Sec. 7) but not done.

## Strengths

1. **A real, well-measured problem.** The coverage numbers (Sec. 3) are concrete and useful to practitioners. Many people deploy NLLB for zh→X without knowing that a third of sentences hit `<unk>`. Releasing per-model unknown characters and targets is a useful artifact.
2. **The names vs. content-words split is the most valuable analytical idea in the paper.** It cleanly separates what a sound-only remedy can deliver (pinyin: names 54% vs. 53%, but content words 46% vs. 71%; Table 1) from what needs a learned meaning. The pinyin-initialization results in Table 3 (sound helps names, costs words, and shuffled pinyin is far worse) are a nicely controlled demonstration of the same point in the initialization setting.
3. **Careful controls in places where many papers skip them.** These include LoRA-only on the same mined pairs, shuffled-pinyin initialization, shuffled-label control for erasure (App. A), character-clustered bootstrap for per-character initializations, and two judges from different families with significance agreement reported (65/68, Table 6). The equivalence-testing framing (Table 4), as opposed to "not significant", is the right instinct.
4. **The frozen, embedding-only fix has a practical deployment property**: no existing weight changes, and unaffected outputs are byte-identical (Sec. 5, "What it costs"). The property follows by construction, but it is worth stating and it matters for production.
5. **Honest reporting of the byte-fallback ceiling.** Qwen2.5-1.5B already beats every remedy. The paper checks this on WMT24++ and against self-preference by the judge.

## Weaknesses (most serious first)

### W1. The initialization comparison omits the strong baselines from the vocabulary-extension literature, so "nothing beats the mean" is only shown against weak priors.

The paper's positioning sentence (Sec. 2, "Vocabulary extension") cites Hewitt (2021), WECHSEL, FOCUS and ZeTT. None of their mechanisms is actually run. The priors tested in Sec. 6 are:

- (a) an IDF-weighted mean of known characters that share a component. Its median cosine to the mean initialization is 0.86, so by construction it is close to the mean.
- (b) ridge regressions from hand features (component/radical one-hots, stroke count, rendered glyph) to the trained embeddings of the other new characters. That is a tiny, weakly supervised "hypernetwork".
- (c) the model's own embedding of the pinyin.

The defining idea of WECHSEL, FOCUS, OFA and CLP-Transfer/trans-tokenization is to initialize a new token from an **external embedding space that already knows the token**, aligned to the target model via the overlapping vocabulary. Two concrete versions are missing:

- Character embeddings from a Chinese-capable model (Qwen2.5 has most of these characters as single tokens, as does a Chinese BERT), Procrustes-aligned to NLLB via the 3,719 shared characters.
- A FOCUS-style sparse combination over overlapping tokens.

The most glaring omission is a meaning analog of the pinyin prior. Sec. 6 ("What trained embeddings encode") shows that training moves a new row toward **the model's own embedding of the character's dictionary gloss** (cosine gain 0.036, larger than for pinyin, 0.017, and far larger than for radicals, 0.007). The authors already have CC-CEDICT glosses (they use them as targets) and already build a pinyin prior from the model's own embedding of a string. A gloss-embedding prior, and a gloss+pinyin combination, is the obvious next arm, and Sec. 6's own evidence predicts it would help in the zero- and few-data regimes. Without it, the conclusion "a missing character needs its own embedding … for characters without data its effect is bounded near zero" (Sec. 8) quietly suggests that no prior helps zero-data characters. In fact the paper has only shown that structure does not. As written, the abstract and conclusion read as if the mean were the best available initialization. That claim is not tested.

### W2. Several headline claims about structure are stated more strongly than the paper's own numbers support.

- **"Never beat a plain character embedding" (abstract, Sec. 1 contributions, Sec. 8).** In the few-pair experiment (Sec. 6, "With one to five pairs"), 16 of 16 seed-averaged structure-vs-mean differences are positive. All 6 of the uncorrected-significant cells favor structure (2.0–6.3 points). The paper itself concludes "Structure may thus give a benefit of a point or two at one or two pairs." A unanimous sign pattern is weak evidence *for* a small structure benefit at one or two pairs, even allowing for dependence across priors and models. "Never beats" contradicts the paper's own reading of this result.
- **"Bounded near zero" / "equivalent within ±3 points" (abstract, Sec. 6, Table 4).** The ±3-point margin is never justified relative to the available headroom. Mean-initialized held-out characters are judged correct at 6.6% (600M), 10.3% (1.3B) and 11.9% (3.3B). So ±3 points is a 25–45% relative effect. For calibration, the paper's own pinyin prior moves name-only sentences by +14.7 points, and mean-init rows at 50 pairs reach roughly 11 points above zero-data rows (as implied by the few-shot discussion). An equivalence margin should be set against such a reference. One option is the gap between a zero-data mean row and the fully trained row (the oracle). Then the bound can be stated as a fraction of what any initialization could possibly recover. Also, 2 of 19 cells are *not* equivalent (radical prior on 600M and 1.3B; upper CIs +3.4 and +4.9), yet the abstract states equivalence without qualification.
- **"Character structure, the field's recurring answer, is drawing legs on a snake" (Sec. 8).** The prior sub-character literature mostly targets genuinely rare characters with little or no data, often in models trained from scratch. Here, 861 of the 865 test-set unknown characters have ≥5 mined WMT19 pairs (Sec. 3, Sec. 6). These are common characters that NLLB's tokenizer happens to lack, not rare ones. Most of the paper is therefore a data-rich regime where any prior is expected to wash out (cf. Table 3 at 50 pairs/char). The zero-data experiment is a simulation: it holds out characters that *do* have data, which biases it toward relatively frequent characters. The framing should say clearly that the structure result is about this regime.

### W3. The structure priors are not the strongest structure-based hypotheses, so the negative result is weaker than claimed.

Roughly 80% of Chinese characters are phono-semantic compounds. The phonetic component predicts pronunciation, and pronunciation is exactly what the paper shows helps names. A structure prior that takes the embedding (or the pinyin embedding) of the **phonetic component** is a direct, theory-driven test of "structure as sound". So is a prior that takes the semantic component's meaning for content words. The paper's IDF-weighted mean over all characters sharing *any* component mixes these signals. It ends up near the mean (cos 0.86), so a null result is expected. The ridge "predicted" priors (Table 4) are trained on only ~4.7k trained rows minus held-out characters, with coarse features. A null from a weak predictor bounds that predictor, not "structure". At a minimum, please report how well each predictor reconstructs held-out trained embeddings (e.g., cosine to the trained row vs. cosine of the mean to the trained row). That shows whether the predictor carries any information to begin with. Pinter et al. (2017) and Schick and Schütze (2020) are the relevant prior work on predicting OOV embeddings from form and context. Neither is cited.

### W4. The key positive finding is not new to the vocabulary-extension community, and the paper does not clearly say what it adds.

That adding and training new embedding rows (frozen-body or with adapters) lets a pretrained model use data it could not read is the standard result of Artetxe et al. (2020), Chinese-LLaMA (Cui et al., 2023), Marchisio et al. (2023), and the vocabulary-expansion comparisons of Downey et al. (2023) and Mundra et al. (2024). Those comparisons also found that simple mean-style initializations are competitive once there is enough target data. The LoRA-without-new-rows control (Table 1) is a sanity check: a model that only sees `<unk>` cannot learn what `<unk>` stands for. It is not evidence. The byte-identical property follows by construction from embedding-only adaptation. The novelty therefore rests on (i) the names/content-word decomposition, (ii) the benchmark, and (iii) the structure-negative result. Item (iii) is weakened by W1–W3. The contribution list (Sec. 1) should be reframed around (i) and (ii), and the Related Work should engage with these papers' findings, not just cite them in one sentence.

### W5. The missing human evaluation (Sec. 7) matters moderately overall, and a lot for the zero-data equivalence claims.

The Sec. 1 contributions say the comparison is "scored with … human labels". That is currently untrue and must be removed or the study completed. How much it matters:

- **Main remedy ordering (Table 1): low to moderate.** It is supported by two independent automatic proxies and two judges that agree on 65/68 significance decisions.
- **Absolute claims: high.** The judges differ by about 2× in accept rate. Qwen2.5-32B accepts only 16.4% of untouched NLLB-3.3B outputs, while the name/word proxies give 16%/49%. The strict "all marked characters must be accepted" rule probably drives this.
- **The ±3-point equivalence bounds: high.** These are differences of a few points on a 6–12% base rate from a single judge (Gemma covers only 6 of the 19 cells). Judge noise of that size is exactly what human calibration would expose.

The Qwen-judge-on-Qwen-output comparison is reasonably handled by the Gemma check.

### W6. Fairness of the decomposition and whole-input arms.

All fine-tuned arms use LoRA r=16 on q/v only, for 5 epochs (Table 10). For the whole-input grid, at most 1,000 pairs are used (Table 9). Re-encoding *every* character as radicals, Cangjie or bytes for a model pretrained on characters, with 1,000 pairs and q/v adapters, is bound to fail. The −0.33 to −0.52 COMET collapse (Sec. 6, "As the whole input") says little about decomposition and nothing about structure. Calling it a "use" of structure in the five-uses framing inflates the count. The authors' own caveat ("shows only that decomposition is no substitute for characters") is right. The section should be moved to the appendix and dropped from the abstract's list. Similarly, the component-embedding arm: how are the new component rows initialized? Are components trained jointly with LoRA on the same budget? Do they get the same number of updates as character rows, given that they are shared across many characters?

### W7. Missing simple baselines from the unknown-word and vocabulary-mapping literature.

Two inference-time baselines that need no training would show how much of the 71% content-word recovery is "the model learned a meaning" versus "the data contain a dictionary":

- **Variant/near-synonym mapping.** Map an unknown character to a known variant or near-synonym (e.g., OpenCC-style or Unihan variant tables, or the known character with the highest gloss overlap).
- **Placeholder plus dictionary substitution.** Replace the word with a CC-CEDICT gloss, which the paper's own targets are built from.

94% of content-word targets occur in the mined training pairs (Sec. 5, "What the gains rest on"), so this distinction is important. The copy/pointer line (Luong et al., 2015) is cited but never instantiated.

### W8. Smaller issues

- Sec. 5, "Pinyin gets names, not words": "+25.1 pt below the new embeddings" has a sign error. Also, both reported deltas (vs. LoRA alone and vs. pinyin+LoRA) render as 25.1. Check that they are not the same macro.
- Sec. 6, "As a prior": "pinyin initializations differ far more (-0.01)". Please write "median cosine −0.01".
- The abstract says "recent WMT and FLORES+ test sets", but the sets are WMT20/21 (2020–2021) and FLORES. That is not recent in 2026.
- 23,865 rows are added, but only 4,971 are trained. About 80% of the deployed rows stay at the identical mean vector. Report what an untrained mean row does compared with `<unk>` on the zero-data sentences. Does an indistinguishable "some CJK character" vector help or hurt relative to `<unk>`? This is the practically relevant zero-data comparison, and it is not in Table 4 or Table 1.
- Seeds: "3 seeds" (Sec. 5) vs. 5 seeds in Table 10. These are presumably different experiments, but please state which.
- The name-target definition excludes names with English exonyms and non-pinyin romanizations (e.g., Cantonese/Wade-Giles for Hong Kong/Taiwan names). This matters especially for the Cantonese breadth test (Table 2).
- Only zh→X source side is covered. Since NLLB is many-to-many, the masked output ids mean the fix leaves X→zh generation of these characters impossible. The Limitations section says so, but the deployment claim in Sec. 5 should too.

## Questions

1. Did you try initializing new rows from the model's own embedding of the CC-CEDICT gloss (the meaning analog of your pinyin prior), or a gloss+pinyin mixture? Sec. 6 ("What trained embeddings encode") suggests this is where a zero-data prior should come from. If you ran it, why is it not reported? If not, why not, given that the ingredients are already in the pipeline?
2. Why not a WECHSEL/FOCUS/OFA-style cross-model initialization, using Qwen2.5 or a Chinese BERT, which has embeddings for these characters, aligned to NLLB via the overlapping characters? This is the standard baseline the cited literature would expect.
3. How was the ±3-point equivalence margin chosen? What fraction of the zero-data → fully-trained gap does it represent for each model?
4. What is the reconstruction quality (cosine to the held-out *trained* row) of each ridge predictor, compared with the mean? If it is near the mean, the Table 4 null is uninformative about structure.
5. For the few-pair runs, what is a sign test or hierarchical model across the 16 seed-averaged positive structure deltas? Would you still write "never beats"?
6. How are component embeddings initialized and how many updates do they receive, compared with character rows?
7. What does an untrained mean row do compared with leaving `<unk>`, on the zero-data sentences?
8. How many of NLLB's 865 unknown test characters have a Unihan/OpenCC variant or a simplified/traditional counterpart that *is* in the vocabulary? What does a pure variant-mapping baseline achieve?

## Missing references

- Liu, Lin, Wang, Schütze (2024). OFA: A Framework of Initializing Unseen Subword Embeddings for Efficient Large-scale Multilingual Continued Pretraining. Findings of NAACL 2024.
- Downey, Blevins, Goldfine, Steinert-Threlkeld (2023). Embedding Structure Matters: Comparing Methods to Adapt Multilingual Vocabularies to New Languages. MRL 2023.
- Mundra et al. (2024). An Empirical Comparison of Vocabulary Expansion and Initialization Approaches for Language Models. CoNLL 2024.
- Gee, Zugarini, Rigutini, Torroni (2022). Fast Vocabulary Transfer for Language Model Compression. EMNLP 2022 (Industry).
- Ostendorff and Rehm (2023). Efficient Language Model Training through Cross-Lingual and Progressive Transfer Learning (CLP-Transfer). arXiv.
- Tran (2020). From English to Foreign Languages: Transferring Pre-trained Language Models. arXiv.
- Remy et al. (2024). Trans-Tokenization and Cross-lingual Vocabulary Transfers: Language Adaptation of LLMs for Low-Resource NLP. COLM 2024.
- Marchisio et al. (2023). Mini-Model Adaptation: Efficiently Extending Pretrained Models to New Languages via Aligned Shallow Training. Findings of ACL 2023.
- Chen et al. (2023). Improving Language Plasticity via Pretraining with Active Forgetting. NeurIPS 2023.
- Pinter, Guthrie, Eisenstein (2017). Mimicking Word Embeddings using Subword RNNs. EMNLP 2017.
- Schick and Schütze (2020). BERTRAM: Improved Word Embeddings Have Big Impact on Contextualized Model Performance. ACL 2020.
- Liu, Lu, Lo, Neubig (2017). Learning Character-level Compositionality with Visual Features. ACL 2017. (Glyph-based embeddings for rare CJK characters; directly relevant to the glyph predictor.)
- Su and Lee (2017). Learning Chinese Word Representations From Glyphs of Characters. EMNLP 2017.
- Rust et al. (2023). Language Modelling with Pixels. ICLR 2023. (Pixel-based open vocabulary, alongside Salesky et al.)

## Scores

- **Soundness: 3 / 5.** The experiments that are run are careful and well controlled. But the headline structure-negative claims go beyond the evidence (W2). The initialization comparison omits the obvious strong priors, including one the paper's own analysis points to (W1). The equivalence margin is not justified (W2).
- **Excitement: 2.5 / 5.** The coverage gap and the names/words split are useful. The core positive result (add and train embeddings) is expected to anyone in vocabulary extension. The structure-negative result is interesting but, as framed, rests on weak priors in a data-rich regime.
- **Overall: 3 / 5 (Findings).**
- **Confidence: 4 / 5.** I know the vocabulary-extension and initialization literature well. I did not re-derive the Chinese-linguistics components (IDS decompositions, Cangjie/Wubi) in detail.

## What would raise my Overall by one point

1. Add a meaning prior (the model's own embedding of the CC-CEDICT gloss, and gloss+pinyin) and one external-space prior (WECHSEL/FOCUS-style, from a model that has these characters, aligned via shared characters) to the zero-data and few-pair experiments (Tables 3–4).
2. Reframe the conclusion accordingly. If a meaning prior beats the mean where structure does not, that is a much stronger and more interesting paper: "sound for names, meaning for words, structure for neither". It also turns the paper from "the mean is enough" into a positive recommendation for zero-data characters.
3. Justify the equivalence margin relative to the zero-data → trained headroom. Replace "never beats" with an accurate statement about the small, consistent 1–2-pair benefit.
4. Complete the human evaluation, or drop it from the contributions. Use it to calibrate the judges on the zero-data cells specifically.
