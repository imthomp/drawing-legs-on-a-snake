# Review r08: multilingual / low-resource MT perspective

**Paper:** "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT" (ARR long paper)

**Reviewer persona:** I work on multilingual and low-resource MT. I care about breadth and generalization (models, scripts, directions), whether the test pool is representative, and how well the released benchmark is documented and how useful it is.

---

## Paper summary

The paper starts from a real gap: NLLB-200 has a token for only 3,719 of 27,584 CJK characters. In the pooled WMT20/21 + FLORES+ zh-en test sets, 32% of sentences (1,914 of 5,955) contain a character NLLB maps to `<unk>`. M2M-100 and opus-mt have far smaller gaps (262 and 115 unknown characters in the test pool), and MADLAD-400 has 67. The authors compare remedies on the source side of four pretrained models (NLLB-600M and 3.3B, opus-mt-zh-en, M2M-100 1.2B):
- LoRA with `<unk>` kept
- pinyin substitution, with and without LoRA
- inference-time and trained component decomposition
- vocabulary extension: one new embedding row per unknown character, trained on mined WMT19 pairs, with the model frozen or with LoRA

Evaluation splits targets into name targets (pinyin-segmentable capitalized reference words) and content-word targets (CC-CEDICT glosses found in the reference). Two LLM judges (Qwen2.5-32B and Gemma-2-27B) score whether the marked words are translated, and COMET-22 and MetricX-24 are also reported.

Main findings:
- New embeddings fix both names and words, and they work even with the model frozen, which leaves unaffected outputs byte-identical.
- Pinyin fixes names only.
- LoRA alone does nothing.
- Character structure (radical/IDF priors, ridge-predicted embeddings from components, strokes or glyphs, component embeddings, whole-input decomposition) never beats a plain mean-initialized embedding. For characters without data, the paper gives equivalence bounds of ±3 judge points.
- Qwen2.5-7B zero-shot (byte fallback) beats every remedy.

Breadth checks cover seeds, Traditional-script FLORES+ (Mandarin and Cantonese), and WMT24++. The authors release 1,989 affected sentences with targets. A human evaluation is announced but not done (red PENDING box). I treat it as absent.

## Strengths

1. **A real and well-quantified problem.** The coverage numbers in §3 are concrete and alarming: 32% of sentences are affected for a model that is widely used as a multilingual baseline. The paper also compares across four model families, so readers can see the problem is mostly an NLLB-specific vocabulary decision rather than a property of all closed-vocabulary MT. This is useful to the community even apart from the remedies.
2. **Names vs. content words is the right split.** Separating transliterable from translatable targets (§4, "Targets"), in the spirit of Sennrich et al. 2016, gives a clean and interpretable result: pinyin + LoRA ties new embeddings on names (54% vs. 53%) but is 25 points behind on content words (Table 1). The judge's name-only / other split reproduces this without a dictionary. This is the paper's most informative finding.
3. **Careful negative result on structure.** §6 tests structure in five roles, bootstraps by character for the zero-data case, reports equivalence bounds rather than "n.s." (Table 5), uses a shuffled-pinyin control, and adds a shuffled-label control for erasure (App. A). The few-pair section (§6, "With one to five pairs") reports a small, possibly real effect of structure at one or two pairs honestly instead of hiding it.
4. **Deployment property.** The frozen fix adds only rows, masks them from the output, and leaves unaffected outputs byte-identical (378/378). This is a practically useful and verifiable claim.
5. **Some breadth effort.** Seeds, two judge families, Traditional script, Cantonese text, and a post-Qwen-cutoff Chinese source (WMT24++) go beyond a single-test-set paper.

## Weaknesses (most serious first)

1. **The study covers one language pair and one direction, but is framed more broadly.** Every experiment is zh→en (§4 "Models"; Limitations). NLLB is a many-to-many model for 200 languages. The same 3,719-character inventory is shared by Japanese (jpn_Jpan), Cantonese (yue_Hant), and Traditional Chinese, and it also governs Chinese as a target. None of the following is tested:
   - **zh→X for any non-English target.** zh→vi, zh→th, zh→ja and zh→low-resource-X are exactly where NLLB is the default system. The name targets require an English reference containing a pinyin romanization, so the evaluation design does not carry over to non-Latin targets at all.
   - **Japanese source.** Kanji coverage under the same vocabulary is the obvious next test. It would also check the "sound helps names" result where readings are not pinyin (on'yomi and kun'yomi), and the "structure doesn't help" result in a second language that uses the same characters.
   - **X→zh / generation.** The new ids are masked from the output (§4 "Remedies"), so the fix cannot help NLLB write the 85%+ of CJK characters it cannot produce. For a many-to-many model, that is arguably the larger half of the problem. The Limitations section mentions this but does not quantify it.

   The title says "Pretrained Chinese MT", but the evidence is "pretrained zh→en MT". The abstract's opening ("Closed-vocabulary MT models cannot read many Chinese characters") should also be qualified: by the paper's own §3, MADLAD-400 misses only 67 characters and opus-mt 115. The 32% headline holds for NLLB only, and for opus-mt only 226 sentences are affected.

2. **The test pool does not exercise the long tail, so the "no data" conclusion is about simulated rarity rather than real rarity.**
   - **Unknown here means NLLB lacks the character, not that it is rare.** 861 of the 865 test-set unknown characters have mined WMT19 pairs (§6, "For characters with no training data"), and 84% of name targets and 94% of content-word targets occur in the mining data (§5, "What the gains rest on"). So the test characters are reasonably frequent Chinese characters that NLLB happens to lack. Truly rare characters are a different population: rare surname or given-name characters, Taiwanese/HK names, classical or literary text, minority place names, and Cantonese-specific characters. These are the cases sub-character work was proposed for, and they are not in the pool.
   - **The zero-data split simulates rarity by holding out frequent characters.** This is a sensible control, but the held-out characters' structure-feature distribution may differ from real long-tail characters (for example, phono-semantic compounds with rare phonetic components). The bound "structure is equivalent to the mean within ±3 points" therefore holds for "frequent characters with their data removed", not for rare characters.
   - **The pool is news plus FLORES+ only.** FLORES+ Chinese is translated from English Wikipedia, so its unknown characters likely skew toward transliterated foreign names. The paper gives no breakdown of affected sentences or targets by source (WMT20 / WMT21 / FLORES dev / devtest), by domain, or by name vs. non-name share, so I cannot judge how representative the 1,989 sentences are.

   A test on a deliberately rare-character set would directly address this, for example a names-heavy set, classical-Chinese MT data, or the ~18.9k added rows that never receive training (23,865 added vs. 4,971 trained).

3. **The breadth results rest on one automatic judge whose validity is not established, and the human evaluation that would establish it is missing.**
   - **Judge-only evidence.** Table 2 (Traditional Mandarin, Cantonese, WMT24++) reports only Qwen-32B judge rates. The Gemma judge, names, and content words are not shown there. WMT24++ tests only the frozen fix, and pinyin + LoRA is missing for 3.3B.
   - **The judges disagree substantially.** Gemma accepts about 2x as often, and per-item κ is 0.40–0.52, which is moderate at best (§4, "LLM judges"; Table 6). Qwen-7B scores 47.3% under one judge and 78.2% under the other.
   - **The equivalence claims are in judge points.** The ±3-point margin in Table 5 is defined on a judge whose accuracy against humans is unknown. A noisy judge shrinks true differences toward zero and makes equivalence easier to reach, which is a specific concern for a paper whose central structure claim is an equivalence claim.
   - **The contributions claim human labels that do not exist.** The bullet says the comparison is "scored with targeted metrics, two LLM judges, and human labels". §4 says the judges are "calibrate[d] … against human labels (§7)". With the human evaluation absent, both statements are unsupported.

   I consider the human evaluation important rather than cosmetic. It should calibrate both judges on Cantonese and Traditional items too, not just NLLB-3.3B Simplified items as currently planned, because that is where the breadth claims rest on the judge alone.

4. **The content-word target may largely measure context guessability.** The untouched model already "translates" 49% (NLLB-3.3B), 40% (600M), and 75% (opus-mt) of content-word targets whose character it cannot see (Tables 1 and 7). This means the target, defined as any reference-attested gloss of the longest CEDICT word containing the character, is often recoverable from the other characters of the word or from context. For opus-mt the remedy barely moves it (75% → 79/81%) and COMET does not change significantly. Also, pinyin input drops opus-mt words from 75% to 15%, which suggests the metric is sensitive to tokenization disruption of neighboring characters rather than to the unknown character itself. Please report content-word results restricted to (a) single-character words and (b) multi-character words where the unknown character carries the gloss. Without this, the 25-point headline gap is hard to interpret in absolute terms.

5. **The benchmark is under-documented and model-relative, which limits reuse.** §3 "Benchmark" is one paragraph. Problems:
   - **Membership depends on the model.** A sentence is in the benchmark if it is affected for one of the four studied models. A future model with a different vocabulary (or any byte-level model) faces a different "affected" subset, and the targets are tied to the studied models' unknown characters. How should a future system be scored on it? Which characters should be marked for the judge?
   - **No datasheet or statistics.** There is no target distribution, no per-source counts, no name/word overlap, no inter-annotator check of the automatically extracted targets (only the 206 name targets that are English words were checked by hand), and no description of file format or fields.
   - **English-only, pinyin-only references.** Name targets require exact pinyin spelling. This penalizes valid Wade-Giles, Jyutping or Cantonese romanizations, and Hong Kong/Taiwan name spellings. That matters for the Cantonese and Traditional extensions, and is presumably why Table 2 shows only judge numbers there.
   - **Licensing.** Licensing is asserted ("research use under the WMT terms"), but some WMT20/21 zh sources carry their own terms. Please confirm redistribution is allowed rather than releasing ids plus scripts.

6. **The comparison to an LLM confounds byte fallback with Chinese-centric pretraining.** "The byte-fallback reference" (§5) uses only Qwen2.5, a Chinese-heavy model, and attributes its lead to having "no gap". To support the conclusion that "where a model can be replaced, that is the stronger fix", the paper needs at least one of the following:
   - a byte-fallback model that is not Chinese-centric (e.g., Llama-3 or Gemma-2 of similar size)
   - a byte- or character-level dedicated MT model
   - MADLAD-400, which the paper already shows has almost no gap and is a closed-vocabulary MT model the conclusion should cover

   As it stands, the scale ablation (Qwen 0.5B/1.5B/3B) varies size but not pretraining language mix.

7. **Model breadth is thinner than the four-model framing suggests.**
   - Judge scores are given only for NLLB. opus-mt and M2M get only names, words and COMET (Table 7), on small affected sets (226 and 459 sentences; 97 and 125 name targets).
   - The zero-data experiments are NLLB-only (Limitations).
   - The newer closed-vocabulary multilingual MT systems a practitioner would consider are not examined at all: MADLAD-400 (coverage only), mBART-50, and SeamlessM4T's text model, which inherits NLLB's tokenizer as far as I know.

   Since NLLB-family results account for nearly all the evidence, the claims about "pretrained models" in general should be scoped accordingly.

8. **The Cantonese evaluation is less informative than presented.**
   - The training data is converted Mandarin (§5, "Robust across seeds and scripts").
   - The paper does not say which language code NLLB was given (yue_Hant vs. zho_Hant).
   - The paper does not break results down for the Cantonese-only unknown characters (136, of which 109 have converted pairs). For the 27 Cantonese-only characters with no pairs, does anything help? Results for Cantonese-specific grammatical characters (e.g., 嘅, 咗, 冇, 喺, if unknown to NLLB) would make a much stronger "Cantonese" claim.

9. **Minor and presentation issues.**
   - §5: "+25.1 pt below the new embeddings" has a sign/wording problem. The same 25.1 value is reported for both emb+LoRA vs. LoRA-alone and emb+LoRA vs. pinyin+LoRA. This is consistent with both being 46% in Table 1, but please confirm it is not a reused macro.
   - Table 7 (`tab:remedies-app`) has an empty `\midrule` before `\bottomrule`.
   - Table 8 (`tab:decomp`) is not referenced from the body.
   - The five LLM tokenizers "we checked" (§3) are not named.
   - Table 2 should report the number of affected sentences for each model separately for WMT24++, or confirm that the 338 holds for both NLLB sizes (they share a tokenizer, so presumably yes).
   - For the input-grid experiments (Tables 8 and 9), the 500-sentence newstest and 2,900-sentence pool in Table 11 are a different test set from §3's pool. Please say so explicitly.

## Questions

1. How many of the 1,914 NLLB-affected sentences come from each of WMT20, WMT21, FLORES dev and FLORES devtest? Do the remedy rankings hold on each source separately, especially FLORES (translated from English) vs. WMT (original Chinese)?
2. Of the 865 unknown characters, how many have fewer than 5 WMT19 occurrences? What happens on sentences whose unknown characters only fall into the ~18.9k untrained rows?
3. Have you run the frozen fix in the zh→X direction for any non-English NLLB target, even with judge-only evaluation? And Japanese→English with the same added rows, since the rows are language-agnostic?
4. What language code was used for the Cantonese and Traditional runs, and does the code choice change the untouched baseline?
5. What is the content-word recovery rate for single-character targets only?
6. How would you recommend scoring a new model, for example a model that has no unknown characters, on the released benchmark? Will you release the extraction scripts so targets can be regenerated for any tokenizer?
7. How does a non-Chinese-centric byte-fallback LLM of similar size (Llama-3-8B, Gemma-2-9B) compare? And MADLAD-400 on the NLLB-affected sentences?
8. Will the human evaluation include Cantonese/Traditional items and the zero-data condition, so that the equivalence bounds can be restated in human-calibrated units?

## Missing references

- Pfeiffer, Vulić, Gurevych, Ruder. 2021. *UNKs Everywhere: Adapting Multilingual Language Models to New Scripts.* EMNLP 2021. This is the closest prior work on `<unk>`-heavy scripts and new-token embeddings for pretrained multilingual models, including lexically-overlapping initialization.
- Muller, Anastasopoulos, Sagot, Seddah. 2021. *When Being Unseen from mBERT is just the Beginning: Handling New Languages With Multilingual Language Models.* NAACL 2021. Transliteration as a remedy for unseen scripts, which directly parallels your pinyin arm.
- Wang, K, Mayhew, Roth. 2020. *Extending Multilingual BERT to Low-Resource Languages.* Findings of EMNLP 2020. Vocabulary extension for pretrained multilingual models.
- Chau, Lin, Smith. 2020. *Parsing with Multilingual BERT, a Small Corpus, and a Small Treebank.* Findings of EMNLP 2020. Vocabulary augmentation for unseen-vocabulary languages.
- Ebrahimi, Kann. 2021. *How to Adapt Your Pretrained Multilingual Model to 1600 Languages.* ACL 2021.
- Rust, Lotz, Bugliarello, Salesky, de Lhoneux, Elliott. 2023. *Language Modelling with Pixels.* ICLR 2023. Relevant to the glyph-feature arm and the open-vocabulary discussion.
- Mielke et al. 2021. *Between words and characters: A brief history of open-vocabulary modeling and tokenization in NLP.* arXiv.
- Zhang, LeCun. 2017. *Which Encoding is the Best for Text Classification in Chinese, English, Japanese and Korean?* arXiv. Covers character, byte and romanization encodings across CJK, which bears on the whole-input grid.

## Scores

- **Soundness: 3.5 / 5.** The core comparisons are carefully controlled and statistically well handled. However, the breadth claims rest on one unvalidated judge, and the content-word metric's validity is questionable.
- **Excitement: 2.5 / 5.** Vocabulary extension working, and pinyin helping names, are expected. The structure null is well executed but narrow (one direction, simulated rarity). The benchmark could be valuable but is under-specified.
- **Overall: 3 / 5 (Findings).**
- **Confidence: 4 / 5.**

## What would raise my Overall by one point

Two things together:
1. **A second direction or language under the same protocol.** Either zh→X for at least one non-English NLLB target (judge-only is acceptable, with a small human check), or Japanese→English using the same added rows. This turns "Chinese→English" into a statement about the shared CJK vocabulary.
2. **The completed human evaluation, scoped to calibrate the claims that now rest on judges alone.** It should cover the Cantonese/Traditional items and the zero-data equivalence condition, report judge-human agreement, and restate the ±3-point bounds in human-calibrated terms.

A proper benchmark datasheet (per-source and per-model counts, target statistics, scoring instructions for new models, regeneration scripts) and a rare-character stress subset would push it further.
