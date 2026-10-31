# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: has worked on sub-character modeling for Chinese NLP (radicals, components, Wubi/Cangjie, glyph features) and published decomposition-based MT papers. I read the paper hoping the structure baselines got a fair test.

## Paper summary

The paper looks at Chinese characters that closed-vocabulary pretrained MT models cannot represent. NLLB-200 has tokens for only 3,719 CJK characters, and 32% of the pooled WMT20/21 and FLORES+ zh sentences contain at least one character that NLLB maps to `<unk>`. The authors release 1,989 affected sentences. Each comes with two kinds of automatic target: "name" targets (pinyin-segmentable capitalized reference words) and "content-word" targets (CC-CEDICT glosses found in the reference). They then compare remedies on NLLB-600M/3.3B, opus-mt and M2M-100, trained on WMT19 pairs mined for the missing characters. The remedies are LoRA alone, pinyin substitution, decomposition into components (with or without new embeddings for unknown components), and vocabulary extension (one new row per missing character, model frozen or with LoRA). Scoring uses the targets, two LLM judges (Qwen2.5-32B, Gemma-2-27B) and COMET/MetricX.

Main positive finding (Section 5, Table 1): a new embedding row per character recovers both names and content words. The frozen variant leaves unaffected outputs byte-identical. Pinyin recovers names but not words, and LoRA alone does nothing. Section 6 makes the negative claim about structure. As a prior (IDF-weighted radical init, Table 3), as component embeddings, as ridge-predicted embeddings for zero-data characters (Table 4, equivalence within ±3 points), and as whole-input replacement (Tables 9/11), structure "never beats a plain embedding." A probe/erasure analysis (Appendix A) finds radical identity decodable but not causally used. A byte-fallback LLM (Qwen2.5-7B) beats every remedy. The human evaluation (Section 7) is pending.

## Strengths

1. **Real, well-quantified problem and a useful resource.** The coverage numbers in Section 3 are a concrete contribution: 3,719 / 4,944 / 6,504 characters for NLLB / M2M / opus-mt, and 32% of sentences affected for NLLB. So is the released benchmark with per-model unknown characters and split name/word targets. Separating names (transliterate) from ordinary words (translate) is sensible and is the most useful framing in the paper.
2. **Clean deployment property.** The frozen-model extension adds about 24M parameters, changes no existing weight, and leaves unaffected sentences byte-identical (378/378). That is a practical result that practitioners can act on.
3. **Statistical care above the norm for this area.** Paired bootstrap with Holm correction, character-clustered bootstrap where initializations are assigned per character, equivalence testing rather than just "not significant", seeds, and a second judge from another model family. The shuffled-pinyin control (Table 3) and the shuffled-label erasure control (Appendix A, Figure 1) are good practice. The authors also report that the erasure result is inconclusive rather than overclaiming it.
4. **Breadth checks.** Traditional-script Mandarin, Cantonese and a post-cutoff WMT24++ set (Table 2), plus four MT models.
5. **The decomposition arm is not a pure straw man everywhere.** The authors noticed that 1,792 of 3,453 components are themselves unknown to NLLB and added a component-embedding variant. They also built a zero-data split, where structure has its best theoretical case. I appreciate this.

## Weaknesses (most serious first)

**W1. The zero-data structure test (Section 6, Table 4) mostly tests a weak linear predictor, not structure. The headline equivalence claim depends on it.**
The best case for structure is a character with no training data. There, the "structure" arms are (a) an IDF-weighted mean of known characters sharing a component and (b) ridge regressions from bag-of-component / Kangxi radical / stroke-count / rendered-glyph features to trained embeddings (roughly 4.7k training points, target dimension 1,024 to 2,048). Ridge regression with many features and few targets shrinks predictions toward the mean, so it is unsurprising that "predicted" rows are equivalent to mean initialization with tight CIs ([-0.5, +1.6] and similar). The predictions may simply *be* close to the mean. The paper never shows that the predictor works in embedding space. There is no held-out R² or cosine to the true trained embedding, compared with the mean as a predictor. Without that number, a reader cannot tell "structure carries no usable information" from "this regressor extracted none of it." The composition models the field actually uses are missing: a nonlinear compositional encoder over the component/IDS sequence (MIMICK-style BiLSTM, a small transformer, or a CNN over glyphs), or a pretrained glyph encoder (Glyce/ChineseBERT features) rather than raw rendered pixels. The rendering resolution, font and pixel preprocessing are not given either. A negative claim this strong ("structure-based initializations are equivalent to the mean", abstract) needs at least one competent nonlinear composer and a sanity check that it fits held-out embeddings better than the mean.

**W2. There is no oracle upper bound for the zero-data split, so the ±3-point equivalence margin cannot be interpreted.**
On NLLB-3.3B the mean-initialized zero-data rate is about 11.9% judged-correct (Section 6). A ±3-point margin is about 25% relative to that base. More importantly, the paper does not report the score when the held-out characters get their *trained* rows (train with their pairs, same split). If the trained row is only +4 to +6 over the mean, "within ±3" is not a bound near zero. It allows structure to recover half or more of the achievable gain. Please report trained-row performance on the same 806 sentences, and express the structure effect as a fraction of the mean-to-oracle gap. The same issue applies to "no upper confidence bound exceeds 4.9 points": 4.9 points could be most of the headroom.

**W3. The few-pair result points toward structure, and the paper writes it off.**
In "With one to five pairs" (Section 6), all 16 of 16 seed-averaged structure-vs-mean differences are positive at one and two pairs. The 6 uncorrected significant cells are all positive (2.0 to 6.3 points). The comparisons are not independent, but 16 of 16 is still a consistent directional signal, and it is exactly the low-resource regime where decomposition papers claim gains. The text calls this "a point or two ... gone by five", and the abstract and conclusion say structure "never beat[s]" a plain embedding. Those statements are in tension with the paper's own data. With 5 pairs per character on NLLB-3.3B, radical init is also *higher* on content words (67% vs 65%, Table 3), though not significantly. A fair reading is "structure gives a small, consistent benefit with one or two examples and none once data exists." That is a more interesting and more defensible claim than "drawing legs on a snake."

**W4. Composition for unseen characters is set up so components cannot really compose (Section 4 "Remedies"; Section 6 "As components ...").**
As I read Section 4, the decomposed/component arms replace a missing character with a *sequence* of component tokens. The model is then asked to learn composition with LoRA rank 16 on q/v only, lr 5e-5, 5 epochs (Table 13). This puts the whole burden of composition on attention re-wiring in a pretrained encoder that has never seen such sequences, using a small adapter. Several things are not stated:
- Which decomposition resource is used (IDS from CHISE/cjkvi-ids? CJKDecomp? Unihan?).
- Whether decomposition is one level or recursive.
- Whether IDS structure operators (⿰⿱⿵...) or positions are kept.
- How known components such as 木 or 氵 are represented. Their existing embeddings encode standalone-character meanings, and bound forms like 氵/扌/忄 are often not even characters in the vocabulary.

The obvious design from the radical-embedding literature is missing: an *additive* or gated composition in which a character's row is e_char + f(components). For characters with data, the free row absorbs whatever structure misses. For zero-data characters, f(components) alone supplies the vector. The comparison is also not parameter-matched. Plain extension gets an independent d-dimensional vector per character (23,865 rows), while the component arm shares a much smaller inventory. So "components stay well behind plain character embeddings" (names +19.1 pt) partly reflects capacity and budget, not just structure.

**W5. The evaluation targets are dominated by names, where semantic structure is the wrong prior. The phonetic component is never tested.**
Of NLLB's targets, 753 are names and 1,080 are content words, and the judge reports name-only sentences separately. Most rare characters in Chinese names are phono-semantic compounds. The *semantic* radical (the "structure" the paper tests) says nothing about how 鑫 or 婧 or 堃 should be romanized. The *phonetic* component often does. The paper shows that sound is the useful prior for names (pinyin init: +8 points with 5 pairs, +14.7 on name-only zero-data sentences). It never tests a structure-based route to sound: predicting the reading from the phonetic component, or initializing from known characters that share the phonetic component. This is a decomposition method, it is well motivated, and it applies exactly where the paper finds sound helps. Without it, "structure does not help" really means "semantic-radical structure does not help on transliteration." On content words, where semantic structure *should* matter, the evidence is mixed: 67 vs 65 on 3.3B, 57* vs 61 on 600M (Table 3), and Table 4 pools splits. Please report the structure-vs-mean zero-data comparison on content-word targets / non-name sentences separately, with the oracle gap.

**W6. The "whole input" experiments (Section 6, Tables 9/11) do not bear on the structure question. Even so, the framing and the 72-of-72 count are used rhetorically.**
Replacing *all* characters with radicals/Cangjie/Wubi in a model pretrained on characters, with 0 to 1,000 fine-tuning pairs, inputs truncated at 128 tokens (Appendix B), and LoRA on q/v, will lose to raw characters. The paper itself says this "shows only that decomposition is no substitute for characters". Then it should not count toward "never beats a plain embedding" in the abstract, contributions bullet and conclusion. Radicals doing worse than random indices in 4 of 6 cells points to a lossy decomposition (e.g., collisions from a radical-only mapping) more than to anything about structure. How many distinct characters collapse to identical radical sequences in this scheme? The selective-radicals row (≈ −0.001 to −0.009) is the only fair whole-input comparison, and it is near zero.

**W7. The conclusions overreach, and the title framing goes beyond the evidence.**
"Character structure, the field's recurring answer, is drawing legs on a snake" (Section 8) is a strong statement about a field. The study design covers only: source side, pretrained models only, a 5-to-50-pair adaptation budget from one domain (WMT19 news), linear or mean-based composers, semantic rather than phonetic components, and no structure added alongside character embeddings in pretraining. The Limitations section lists some of this, but the abstract, introduction and conclusion do not carry the caveats. A more accurate statement would be: "in pretrained closed-vocabulary MT, with modest adaptation data, a free per-character embedding dominates the structure-based alternatives we tested." Section 6 "What trained embeddings encode" is also somewhat circular. The finding that trained rows sit only slightly closer to same-radical characters (0.007) says what WMT19 news pairs teach in 50 examples, not whether structure would be useful if provided.

**W8. The zero-data simulation uses frequent characters, not truly rare ones.**
861 of the 865 test-set unknown characters have at least 5 mined WMT19 pairs (Section 6: 258 held out of 861). So the zero-data condition is simulated on characters that are in fact reasonably frequent in news. Characters frequent enough to appear in news test sets may be the ones whose meaning is least predictable from components (proper-name characters, borrowed or phonetic use). Rare characters in long-tail domains (classical, technical, rare place names, Hong Kong Supplementary Character Set) may behave differently. Please discuss, or add a small evaluation on genuinely data-free characters, e.g. from a domain such as classical Chinese or HKSCS-heavy text.

**W9. Measurement granularity and the pending human evaluation.**
A sentence is judged correct only if the judge accepts *all* marked characters (Appendix B). This dilutes character-level effects, which matters most for the small structure effects in Section 6. The judges disagree on absolute rates by about 2x, and κ is only 0.40 to 0.52. The human evaluation (Section 7) would calibrate the Section 5 claims and matters moderately there, since those effects are large and the dictionary targets agree with both judges. It matters little for Section 6. The structure claims are equivalence bounds of a few points that only large automatic samples can deliver, and as planned the human study covers no structure arms at all. Its absence therefore does not reduce my concern about W1 to W5. As submitted, the contributions bullet claims "human labels" that do not exist, and this should be fixed.

**W10. Minor issues.**
- Table 8's caption mentions bold that I could not find.
- Table 9 seems to duplicate a subset of Table 11; is it referenced from the body?
- The mean-init vs. untouched (`<unk>`) rate on the zero-data sentences should be reported so readers can see whether the mean row itself helps.
- 84% of name targets and 94% of content-word targets appear in the mined pairs (Section 5). Part of the "remedy" is therefore memorizing specific named entities from WMT19, which is fine but should be stated as such.
- LoRA hyperparameters were not tuned per arm. Was the component arm, which plausibly needs more adapter capacity, tried with higher rank or with FFN targets?

## Questions

1. What decomposition resource and depth do you use? Are IDS operators retained? How are bound component forms (氵, 扌, 忄, 艹) represented when they are not in the vocabulary?
2. For the ridge predictors in Table 4, what is the held-out embedding-space fit (cosine or R² to the true trained row) compared with the mean? What is the average cosine between predicted rows and the mean row?
3. What is the judged-correct rate on the 806 zero-data sentences when held-out characters receive their trained rows (oracle), and when they stay `<unk>`?
4. Did you try a nonlinear compositional model (BiLSTM/transformer over components or strokes, CNN over glyphs, or pretrained Glyce/ChineseBERT glyph features) to predict embeddings for unseen characters?
5. Did you try additive char + component embeddings, trained jointly, rather than replacement or initialization?
6. Can you report the zero-data and few-pair structure comparisons separately on content-word targets / non-name sentences?
7. Did you consider a phonetic-component prior for names (initializing from characters sharing the phonetic component, or predicting pinyin from it)?
8. In the whole-input radical condition, how many distinct characters map to identical sequences? Does this explain radicals falling below random indices?
9. The 16-of-16 positive averages at one or two pairs: what is a sign test or a pooled clustered estimate across seeds and models? Why is this not reported as a small positive effect?
10. Is the component-embedding arm parameter- and update-matched to the plain-row arm?

## Missing references

Composition and mimicking of embeddings for unseen units (directly relevant to the zero-data predictor in Table 4):
- Pinter, Guthrie, Eisenstein (2017). Mimicking Word Embeddings using Subword RNNs. EMNLP.
- Schick and Schütze (2019). Attentive Mimicking: Better Word Embeddings by Attending to Informative Contexts. NAACL.
- Schick and Schütze (2020). BERTRAM: Improved Word Embeddings Have Big Impact on Contextualized Model Performance. ACL.

Sub-character and glyph embeddings, which the related work does not cover beyond Sun et al. 2014 and Glyce/ChineseBERT:
- Li, Li, Sun, Li (2015). Component-Enhanced Chinese Character Embeddings. EMNLP.
- Shi, Zhai, Yang, Xie, Liu (2015). Radical Embedding: Delving Deeper to Chinese Radicals. ACL.
- Yu, Jian, Xin, Song (2017). Joint Embeddings of Chinese Words, Characters, and Fine-grained Subcharacter Components. EMNLP.
- Cao, Lu, Zhou, Li (2018). cw2vec: Learning Chinese Word Embeddings with Stroke n-gram Information. AAAI.
- Liu, Lu, Lo, Neubig (2017). Learning Character-level Compositionality with Visual Features. ACL. (Visual composition explicitly aimed at rare characters.)
- Su and Lee (2017). Learning Chinese Word Representations From Glyphs of Characters. EMNLP.

Alternative encodings and open vocabulary:
- Zhang and LeCun (2017). Which Encoding is the Best for Text Classification in Chinese, English, Japanese and Korean? arXiv:1708.02657.
- Nikolov, Hu, Tan, Hahnloser (2018). Character-level Chinese-English Translation through ASCII Encoding. WMT.
- Rust et al. (2023). Language Modelling with Pixels. ICLR.

## Scores

- **Soundness: 3 / 5.** The Section 5 claims (a new row helps, pinyin helps names only, LoRA alone does nothing) are well supported. The Section 6 claims about structure are carefully computed but rest on weak composers (W1, W4), lack an oracle reference (W2), and do not match the few-pair data (W3).
- **Excitement: 2.5 / 5.** Vocabulary extension with mean init is a standard remedy, so its success is expected. The benchmark and the names/words split are useful. The negative structure result would be exciting if it were airtight, and as framed it is not yet.
- **Overall: 2.5** (borderline Findings).
- **Confidence: 4 / 5.**

Scores line: Soundness 3 | Excitement 2.5 | Overall 2.5 | Confidence 4

## What would raise my Overall by one point

1. Give structure a competent zero-data composer. Train a nonlinear model (e.g., a BiLSTM/transformer over the IDS component sequence with operators, and/or pretrained glyph features) to predict trained embeddings. Report held-out embedding-space fit against the mean. Re-run Table 4 with it, adding the **oracle trained-row** score and the `<unk>` score on the same 806 sentences, so the structure effect can be read as a fraction of the achievable gap.
2. Add the two structure variants the field would actually propose for this setting: additive char + component embeddings trained jointly, and a phonetic-component prior for names. Report all structure comparisons separately for content-word targets.
3. Rewrite the abstract, contributions and conclusion to match the evidence. Call the one-to-two-pair effect a small consistent positive. Drop the whole-input grid from the "never beats" tally. Scope the idiom claim to pretrained, closed-vocabulary, modest-data adaptation.

If (1) still shows equivalence within a margin that is small relative to the oracle gap, I would accept the negative claim and move to 3 to 3.5.
