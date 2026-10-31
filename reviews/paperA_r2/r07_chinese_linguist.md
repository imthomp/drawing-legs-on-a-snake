# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: computational linguist, native Chinese speaker, working on the Chinese writing system (phono-semantic compounds, radicals, heteronyms, names vs. words, Traditional/Simplified, Cantonese).

Note on materials: the PDF could not be rendered in my environment, so I reviewed the LaTeX source with all generated macros expanded (I checked that it is byte-identical to the submitted PDF build). All numbers below are as they appear in the compiled paper.

---

## Paper summary

The paper starts from a practical fact. NLLB-200 has single-character tokens for only 3,719 CJK characters, so 32% of sentences in pooled WMT20/21 + FLORES+ zh-en test data contain at least one character that becomes `<unk>`. The authors compare remedies on the Chinese source side of four closed-vocabulary MT models (NLLB-600M/3.3B, opus-mt, M2M-100). The remedies are: LoRA with `<unk>` kept, pinyin substitution, decomposition into components (with and without new component embeddings), and vocabulary extension with one new embedding row per missing character (frozen or with LoRA). They score with (a) "name" targets, meaning capitalized reference words that segment into pinyin syllables including a reading of the unknown character, (b) "content-word" targets from CC-CEDICT glosses, and (c) two LLM judges (Qwen2.5-32B, Gemma-2-27B). Their main claim is that a new embedding fixes both names and words, while pinyin fixes only names (Table 1). The result is repeated on Traditional-script Mandarin, Cantonese, and WMT24++ (Table 2). The second claim (Section 6) is that character structure does not beat a plain mean-initialized embedding in five uses: as an initialization prior, as component embeddings, as a predicted embedding for characters with no data (with equivalence bounds of ±3 points), with 1–5 pairs, and as the whole input. A byte-fallback LLM (Qwen2.5-7B) beats every remedy. The authors release 1,989 affected sentences with targets. A human evaluation (Section 7) is still pending.

## Strengths

1. **The practical finding is real and useful.** Many people do not know that NLLB maps common Chinese characters to `<unk>`. The examples in Table 7 (鹏, 涛, 畅, 淀, 薛, 叮, 咚, 靳) are mostly characters from the first tier (一级字表) of the 通用规范汉字表, not obscure ones. Showing that the deployed model breaks 海淀 into "Haizhu" (a real Guangzhou district, 海珠区) is a vivid and correct illustration.
2. **The frozen fix is cheap and has a clear deployment property.** Unaffected outputs are byte-identical (378/378). The cost is reported in parameters.
3. **Splitting names from words is the right idea.** Pinyin input lowers content-word recovery (49% to 25% on NLLB-3.3B) while raising names (16% to 45%). This is a clean and linguistically sensible dissociation, and it is the paper's most interesting empirical result.
4. **The negative result is reported with care.** It uses character-clustered bootstrap, equivalence margins, minimum detectable effects, shuffled-pinyin and shuffled-label controls, and a probe-plus-erasure analysis with a control-task baseline (Appendix A). Most "structure doesn't help" papers just report non-significance. This one bounds the effect.
5. **The breadth checks are sensible.** They include a post-cutoff test set (WMT24++), a second judge from another model family, and Traditional/Cantonese data.
6. **The benchmark release** with per-model unknown characters and targets is useful to the community.

## Weaknesses (most serious first)

### W1. The framing "structure = meaning, sound = pinyin" ignores the phonetic component, so the main negative claim about structure is narrower than stated (Sections 1, 6, Conclusion)

The paper treats "structure" as a carrier of meaning and "sound" as something only pinyin provides ("Sound, unlike structure, is a usable prior, but only for names", Section 6). For Chinese this split is false. Most characters (commonly estimated at 80%+ of the inventory) are phono-semantic compounds (形声字). Their structure carries sound through the phonetic component (声旁) as well as category through the semantic component (形旁). The paper's own examples show this. In the intro, 河/湖/海 have phonetics 可/胡/每. In Table 7, 鹏 ← 朋 (péng), 叮 ← 丁 (dīng), 咚 ← 冬 (dōng), 淀 ← 定 (dìng → diàn), 靳 ← 斤 (jīn → jìn). For exactly the name targets where the paper shows sound helps (+8 points at 5 pairs, +14.7 on name-only sentences with no data), the obvious structural hypothesis is "predict the reading from the phonetic component and initialize from that pinyin's embedding". That hypothesis is never tested.

The "radical" prior is described as "an IDF-weighted mean of known characters that share a component". It mixes semantic neighbours (鸟-chars for 鹏) with phonetic-series neighbours (棚 "shed", 崩 "collapse", 绷 "stretch" for 朋). Averaging their meaning embeddings is the wrong use of a phonetic series. Neither half is used for what it encodes. So the result "structure ≈ mean within ±3 points" (Table 5) holds for this particular operationalization. It does not hold for "character structure" in general. Yet the abstract and conclusion state the general claim, and the title idiom implies it.

To support the general claim the paper needs a structure-to-sound prior. For example, predict the reading from the phonetic component (or from IDS plus a Unihan lookup of the phonetic's reading), embed that pinyin, and compare it with the gold-pinyin and shuffled-pinyin rows already in Table 4. The authors could also separate semantic-component neighbours from phonetic-component neighbours in the IDF prior. If a phonetic-derived prior recovers a large share of the gold-pinyin gain on names, the paper's thesis flips for names. If it does not, the claim becomes much stronger. Either way this is the experiment a Chinese-writing-system reader will ask for first.

### W2. "Rare characters" is the wrong frame, and the zero-data simulation is not ecologically valid (Abstract, Sections 1 and 6)

The abstract places the work against structure methods "long proposed for rare characters". But the characters NLLB lacks are mostly common: 涛, 鹏, 畅, 薛 and 淀 are frequent in news and in personal and place names. 4,971 of the missing characters have at least 5 WMT19 pairs, and 84%/94% of name/content targets occur in the mined pairs (Section 5). This is a tokenizer-coverage artifact, not a rarity problem, and with this much data it is not surprising that a plain embedding wins.

The zero-data experiment (Section 6) holds out a *random 30% of test-set unknown characters that have mined pairs*. These are, by construction, mid-frequency characters that happen to be missing from NLLB. Truly rare characters behave differently. Examples are the well-known 生僻字 in personal names (喆, 堃, 犇, 淼, 赟, 昇, 頔, 珺, 玥), CJK Extension A/B characters, and Hong Kong (HKSCS) characters. These are disproportionately transparent compounds: 犇 = three 牛, 淼 = three 水, and 堃 = 方方土, a variant of 坤. They are exactly the setting where structure is claimed to help.

The denominator "27,584 CJK characters" (Section 1/3) is the URO plus Extension A. This makes NLLB's coverage look worse than it is in usage terms, but it also excludes Extension B, where many Cantonese and name characters live (e.g., 𨋢, 𠝹, 𡃁). Please report (a) coverage against linguistically meaningful tiers: 通用规范汉字表 levels 1/2/3 (3,500 / 6,500 / 8,105) and the Taiwan 常用國字標準字體表 (4,808). Also report (b) a frequency profile of the 865 unknown characters. Add (c) a zero-data evaluation on a set of genuinely rare characters, e.g., name characters from levels 2–3 or Extension A that have no WMT19 pairs. Until then the paper should not claim to bound structure "for characters with no training data" in general.

### W3. The targeted metrics have linguistic flaws that are not disclosed, and the human evaluation that would calibrate them is absent (Section 4 "Targets", Tables 1, 3, 7; Section 7)

**Content words.** The target is the "longest non-name CC-CEDICT entry containing" the unknown character, and any of its glosses found in the reference counts. Most Chinese words are disyllabic compounds, so the gloss is often recoverable from the *known* morpheme. Take 畅谈 in Table 7: the gloss "to talk freely / chat" can be satisfied through 谈 alone, with 畅 unread. This explains why the *untouched* model already gets 49% of content words with the character replaced by `<unk>` (75% for opus-mt, Table A2). The metric therefore does not isolate the missing character, and the size of the "+25 points" claim depends on this softness. Please report content-word results restricted to monosyllabic entries, or to entries where the unknown character is the head or the sole contentful morpheme. Also report what fraction of targets are compounds versus single characters, and what fraction are 成语 or long multi-word entries.

**Names.** "A capitalized reference word that segments fully into pinyin syllables, one of which is a reading of an unknown source character" has four problems:
- (i) **Exact-word matching penalizes romanization spacing conventions.** In Table 7 the reference has "Dingdong" and the "+ new emb." output has "Ding Dong". This is a correct rendering of 叮咚 that the metric scores as a miss. Mainland names likewise vary between "Zhaofeng", "Zhao Feng" and "Zhao-feng". The authors should normalize case, hyphens and spaces before matching.
- (ii) **The metric credits a single syllable while the name is still wrong.** Again in Table 7, "Xue Zhifeng" for 薛兆丰 earns the "Xue" target even though the given name is wrong (兆 is a known character but still mistranslated). This is consistent with the judge being much stricter on name-only sentences (≈31% vs. 53% name recovery) and should be discussed.
- (iii) **"Any reading" ignores heteronyms (多音字).** This matters most for surnames with special readings, e.g., 单 Shàn, 仇 Qiú, 区 Ōu, 解 Xiè, 朴 Piáo, 查 Zhā, 覃 Qín, 尉迟 Yùchí. If all Unihan readings are accepted, recovery is inflated. If only the most frequent reading is used for pinyin substitution, that remedy is handicapped on exactly these names.
- (iv) **The definition selects for Hanyu Pinyin names only.** It excludes Wade-Giles and Taiwanese romanizations (Tsai Ing-wen), Hong Kong Cantonese romanizations (Leung, Cheung), and, above all, *transliterated foreign names* (特朗普 → Trump, 蓬佩奥 → Pompeo). In FLORES+, which is translated from English, transliterated foreign names are probably the majority of name occurrences. Characters in such names are not name targets, and their CC-CEDICT glosses (蓬 "fluffy") will not appear in the reference, so they likely get no target at all. The intro's premise that "a character in a name can be transliterated, so its sound is enough" is false for these names. The name metric is defined so that it only counts cases where the premise holds. Please report the fraction of unknown-character *tokens* covered by any target, broken down by source (WMT vs. FLORES+) and by name type.

**Missing human evaluation.** The paper itself says the two judges disagree on absolute rates (Gemma accepts about 2× as often; κ = 0.40–0.52). The human evaluation is therefore the only independent check on any of these measures. As submitted, the contribution list in Section 1 still claims results "scored with ... human labels", and Section 4 says the judges are "calibrate[d] against human labels (Section 7)". Neither is true of this version. I treat Section 7 as absent. **It matters a lot.** The relative orderings (embedding > pinyin on words; pinyin ≈ embedding on names) are supported by three noisy instruments that agree. But every absolute statement and the content-word gap's size currently rest on a metric with a 49% floor for `<unk>` and judges with κ ≈ 0.45. In particular, the human evaluation should cover transliterated foreign names and heteronymous surnames, which the automatic targets miss. If it cannot be completed, all references to human labels must be removed.

### W4. Traditional/Cantonese experiments are under-specified and partly confounded (Section 5 "Robust across seeds and scripts", Table 2)

- **Conversion.** "WMT19 converted to Traditional characters" does not say which converter or configuration (e.g., OpenCC s2t / s2tw / s2twp / s2hk). Simplified→Traditional is one-to-many: 发→發/髮, 后→後/后, 干→乾/幹/干, 面→面/麵, 里→裡/裏/里, 台→臺/台/颱, 余→餘/余, 范→範/范 (范 is also a surname). Conversion errors land right on the characters being trained, and surnames such as 范, 余 and 叶/葉 are a known failure case. FLORES+ zho_Hant also uses Taiwan lexical norms (軟體, 網路, 計程車) that character conversion does not produce. Please state the tool and give a conversion error rate on a sample.
- **Cantonese.** It is unclear which NLLB source language code is used (NLLB has yue_Hant; using zho_Hans or zho_Hant for Cantonese input is a confound). It is also unclear how pinyin substitution is defined for Cantonese text. Mandarin pinyin for Cantonese-specific characters (嘅, 咗, 喺, 冇, 啲, 嘢, 佢, 唔) is linguistically meaningless. Hong Kong names and places are romanized in Cantonese (Tsim Sha Tsui, not Jianshazui), so Mandarin pinyin input cannot be expected to help. This may explain "pinyin+L 9.3%" (no gain) and should be said explicitly. The statement that 109 of the 136 Cantonese-only unknown characters "still have converted training pairs" suggests that these are not core Cantonese grammatical characters. Please list the most frequent Cantonese-only unknown characters and report results on sentences containing Cantonese function characters separately. Otherwise "holds in Cantonese text" mostly means "holds on FLORES+ sentences written in Traditional characters".
- **Structure was not tested where it is most transparent.** Simplification destroyed many phonetic series and component identities: 邓/鄧, 鸡/雞, 观/觀, 欢/歡 with the meaningless replacement 又; 涛/濤 (phonetic 寿/壽 → reading lost); 盘/盤; 头/頭. Traditional script is where decomposition carries the most information. None of the structure experiments (Tables 4–5) are run on the Traditional data. This is a missed opportunity and another reason the general structure claim is too strong.

### W5. Linguistic resources and terminology are not specified, which hurts reproducibility and interpretation (Sections 4, 6; Tables 4–6)

- The decomposition source is never named (IDS database: cjkvi-ids? CHISE? CHISE-IDS via BabelStone? the authors' own?). Neither is the decomposition depth (one level vs. recursive), nor how Simplified-only characters without a Kangxi entry (头, 买, 为) receive a Kangxi radical.
- The pinyin tool is not named either (pypinyin? Unihan kMandarin?). Nor is it stated whether tones are kept, or how heteronyms are resolved in context (with g2pM or similar) or not at all.
- **Terminology.** The paper switches between "radical", "component", and "Kangxi radical". The row "radical (components)" in Table 5 and "radical (structure)" in Table 4 is actually an any-shared-component prior. Linguists distinguish 部首 (a lexicographic indexing radical), 部件/偏旁 (components), 形旁/义符 (the semantic component) and 声旁 (the phonetic). The Kangxi radical of a character is often not its semantic component (e.g., 薛 under 艹, 靳 under 革). Precise terms would make clear which hypotheses were and were not tested (see W1).
- The "glyph" feature does not say which font or region. CJK glyphs differ between SC, TC, HK and JP forms (骨, 直, 角), so a rendered glyph depends on the locale.
- "Pinyin collapses homophones, so it cannot carry a character's meaning" (Section 5) is offered as the explanation but never tested. It is testable with existing outputs: split the content-word results by how many characters share the substituted syllable (toned and toneless). Heteronym errors and NLLB's SentencePiece fragmentation of Latin pinyin are competing explanations.

### W6. Several summary statements overreach or contradict the tables

- The abstract says "fine-tuning without new embeddings changes nothing", but Table 2 shows LoRA alone significantly improves Traditional Mandarin on NLLB-600M (10.6% → 13.8%*).
- "The new embeddings roughly double the judged rate" is true for NLLB-600M, but for NLLB-3.3B the ratio is about 1.5–1.6× (20.3 → 30.5; 15.3 → 25.1).
- Section 5: content words are "+25.1 pt below the new embeddings". The sign or wording is wrong.
- The title idiom implies that the legs ruin the snake, i.e., that structure *hurts*. The finding is mostly "neutral, bounded near zero" (with a small possible benefit at 1–2 pairs, Section 6). This is a stylistic point, but the conclusion's "is drawing legs on a snake" reads as a stronger claim than Table 5 supports.
- Table 7 shows source text with tokenization artifacts (`“天意 ” ，`, i.e., stray spaces before full-width punctuation). If the WMT sources were fed to the models with these spaces, that should be noted. If they were not, the displayed text should be cleaned. The reference "accidents" for 天意 also shows that WMT zh-en references are noisy. This matters for gloss-in-reference targets.

### W7. Data composition: native Chinese news mixed with translationese (Section 3)

The benchmark pools WMT20/21 news (largely Chinese-original) with FLORES+, which is translated *from English*. In translated Chinese, names are mostly transliterated foreign names, and the reference is the English original. As argued in W3(iv), the name metric's behaviour differs systematically between the two sources. Please report Tables 1 and 3 split by source.

## Questions

1. How is "outside a name" determined for content-word targets? Does it mean "not covered by a matched name target"? If so, what happens to unknown characters in transliterated foreign names (特朗普, 蓬佩奥) and Japanese names (安倍晋三)?
2. For name targets and pinyin substitution, which readings of a heteronymous character are used: all Unihan readings, the most frequent, or context-disambiguated? Are tones kept in pinyin substitution and pinyin initialization?
3. Which IDS/decomposition resource and which depth did you use? How were Kangxi radicals assigned to Simplified characters?
4. Which OpenCC (or other) configuration produced the Traditional training data, and was it region-specific (TW vs. HK)?
5. Which NLLB source-language tag was used for the Cantonese and Traditional Mandarin inputs (yue_Hant / zho_Hant / zho_Hans)?
6. Do the 3,719 "known" CJK characters count only single-character pieces? Are any characters reachable only inside multi-character pieces (and hence not `<unk>` in some contexts)? Does NLLB's NFKC normalization fold any CJK compatibility ideographs or radical-supplement code points into known characters?
7. What fraction of unknown-character tokens in the benchmark is covered by (a) a name target, (b) a content-word target, (c) neither?
8. Did you try a prior that uses only the phonetic component (or predicts the reading from it)? If the IDF prior's neighbours are split into same-semantic-component and same-phonetic-component sets, do the two halves behave differently on names vs. words?
9. With matching normalized for spacing and hyphenation ("Ding Dong" = "Dingdong"), how do the name recovery numbers change?
10. For the human evaluation: will annotators be told the convention for HK/Taiwan names and foreign names, and will the item sample be stratified so that these categories are present?

## Missing references

Sub-character and glyph embeddings for Chinese (the structure literature beyond MT, directly relevant to the "structure as prior" claim):
- Yanran Li, Wenjie Li, Fei Sun, Sujian Li. 2015. Component-Enhanced Chinese Character Embeddings. EMNLP.
- Xinlei Shi, Junjie Zhai, Xudong Yang, Zehua Xie, Chao Liu. 2015. Radical Embedding: Delving Deeper to Chinese Radicals. ACL.
- Jinxing Yu, Xun Jian, Hao Xin, Yangqiu Song. 2017. Joint Embeddings of Chinese Words, Characters, and Fine-grained Subcharacter Components. EMNLP.
- Shaosheng Cao, Wei Lu, Jun Zhou, Xiaolong Li. 2018. cw2vec: Learning Chinese Word Embeddings with Stroke n-gram Information. AAAI.
- Frederick Liu, Han Lu, Chieh Lo, Graham Neubig. 2017. Learning Character-level Compositionality with Visual Features. ACL.
- Falcon Z. Dai, Zheng Cai. 2017. Glyph-aware Embedding of Chinese Characters. Workshop on Subword and Character Level Models in NLP.

Names and transliteration (relevant to the names-vs-words premise):
- Kevin Knight, Jonathan Graehl. 1998. Machine Transliteration. Computational Linguistics.
- Haizhou Li, Min Zhang, Jian Su. 2004. A Joint Source-Channel Model for Machine Transliteration. ACL.

Heteronym disambiguation (relevant to pinyin substitution and name targets):
- Kyubyong Park, Seanie Lee. 2020. g2pM: A Neural Grapheme-to-Phoneme Conversion Package for Mandarin Chinese Based on a New Open Benchmark Dataset. Interspeech.

Tokenizer coverage and fairness (context for the coverage gap):
- Phillip Rust, Jonas Pfeiffer, Ivan Vulić, Sebastian Ruder, Iryna Gurevych. 2021. How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models. ACL.
- Aleksandar Petrov, Emanuele La Malfa, Philip H.S. Torr, Adel Bibi. 2023. Language Model Tokenizers Introduce Unfairness Between Languages. NeurIPS.

## Scores

- **Soundness: 3 / 5.** The core comparison (new embedding vs. pinyin vs. LoRA alone) is well controlled, and three noisy instruments support it. The general claim about "character structure" rests on one linguistically unmotivated operationalization (W1), on simulated rarity using common characters (W2), and on targets with undisclosed biases (W3). The promised human calibration is absent.
- **Excitement: 2.5 / 5.** The deployment lesson is useful but fairly expected once the coverage gap is pointed out: if the model cannot see a character, give it an embedding. The structure result would be exciting if it were general. As it stands it is a careful negative result for one kind of prior on mostly common characters.
- **Overall: 3 / 5 (Findings).**
- **Confidence: 4 / 5.** I know the Chinese writing-system side well and checked all Chinese text, pinyin and examples. I did not re-run any experiments.

Note on Chinese text and pinyin: 画蛇添足 *huà shé tiān zú* is correct, and the fable is retold accurately (战国策). The 氵 example (河 "river", 湖 "lake", 海 "sea") is correct. The names in Table 7 (大鹏 Da Peng, 薛兆丰 Xue Zhaofeng, 杜海涛, 靳梦佳, 海淀 Haidian) are correctly romanized in the references. I found no errors in the Chinese characters themselves. The issues are the spacing artifacts in the displayed source (W6) and what the examples reveal about the metric (W3).

## What would raise my Overall by one point

1. **Test structure as a carrier of sound** (W1). Add a phonetic-component-derived reading prior, and split the IDF prior into semantic-component vs. phonetic-component neighbours, on names and words. Run it at 0/1/5 pairs, ideally on both Simplified and Traditional data.
2. **Fix and validate the targets** (W3). Normalize name matching for spacing and hyphens. Handle heteronymous surnames explicitly. Report target coverage by name type (pinyin, non-pinyin romanization, transliterated foreign names) and by source (WMT vs. FLORES+). Report content-word results restricted to cases where the unknown character carries the matched gloss. Complete the human evaluation with these categories stratified, or remove every claim of human labels.
3. **Narrow or support the scope claim** (W2). Either add a zero-data evaluation on genuinely rare characters (level 2–3 / Extension A name characters), or rewrite the abstract and conclusion so that the structure bound is stated for "characters missing from the vocabulary but present in training data", not for rare characters in general.

With (1) and (2) done, and the human evaluation reported, I would move to 3.5–4 regardless of whether the phonetic prior helps, because the paper's central dichotomy would then be tested rather than assumed.
