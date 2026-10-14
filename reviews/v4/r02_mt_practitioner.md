# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: an industry MT engineer who runs NLLB and other closed-vocabulary models in production for Zh→En.

## Paper summary

The paper looks at Chinese characters that closed-vocabulary MT models map to `<unk>`. NLLB-200 covers only 3,719 CJK characters, and 32% of pooled WMT20/21 + FLORES+ Zh sentences contain at least one character it cannot read. On NLLB (600M/1.3B/3.3B), opus-mt and M2M-100, the authors compare several fixes: LoRA fine-tuning, pinyin substitution, component decomposition, and vocabulary extension with one new embedding per missing character, trained on up to 50 mined WMT19 pairs per character. They score with name-recovery and CC-CEDICT content-word targets and with a Qwen2.5-32B yes/no judge. The main findings are:
- New embeddings fix both names and ordinary words, even with the rest of the model frozen.
- Pinyin fixes names only.
- Fine-tuning without new embeddings does nothing.
- Character-structure priors and inputs never beat a plain embedding.

For characters with no training data, initializing from a ridge-mapped CC-CEDICT gloss embedding plus the pinyin embedding raises judged accuracy. A benchmark of 1,989 affected sentences is released. A zero-shot Qwen2.5-7B beats every remedy by a wide margin.

## Strengths

- **The problem is real and easy to miss.** The coverage count in §3 is a useful, concrete warning. An engineer running NLLB for Zh→En may not know that about a third of news sentences contain a character the model silently drops. The cross-model coverage numbers (NLLB 865, M2M 262, opus-mt 115, MADLAD 67, mBART 25 unknown characters on the same test sets) are useful when choosing a model.
- **The frozen fix is very cheap and safe to deploy, at least in principle.** In the "new embeddings (frozen)" setting only about 865 × d new parameters are trained. Existing tokens are untouched and the new ids are masked from the output. Output on unaffected sentences should therefore be bit-identical, so the fix cannot regress the other 68% of traffic. Few things in MT are this attractive to deploy. The paper does not make this point (see Weaknesses).
- **The controls are good.** Specific examples:
  - LoRA-alone on the same mined pairs is compared against new embeddings (Table 1).
  - Shuffled pinyin and shuffled gloss controls (Tables 3, 4).
  - A shuffled-label control for erasure (Appendix A).
  - A post-cutoff test set (WMT24++) is used against Qwen contamination.
  - 3 seeds and 3 held-out splits for the main comparisons.
  - Holm-corrected paired bootstrap throughout.

  Together these make the headline contrast (embedding vs. no embedding) convincing.
- **The names/words split explains the results.** It shows why pinyin substitution, a common production hack, looks good on names and fails on ordinary words (Table 1: 54% names but 46% words, the same as LoRA alone).
- **The limitations are stated honestly.** The paper discloses that the 2:1 weighting was chosen post hoc, that the content-word metric shares a dictionary with the gloss initialization, and that the LLM baseline wins.

## Weaknesses (most serious first)

1. **The new vocabulary is chosen from the test set, so the main gains are not a deployment scenario.** §4 says vocabulary extension adds "one embedding row per character the model maps to `<unk>`". From §3 and §7 ("258 of 861 test-set characters with mined pairs"), these are the unknown characters that occur in the evaluation sentences. Pairs are then mined specifically for those characters. In production I don't know in advance which characters will show up. I would have to add rows for some frequency-ranked set, or for all ~23.9k missing CJK characters, most of which have little or no mined data.
   - §7 partly addresses this, but its held-out characters are still sampled from the test-set characters.
   - The WMT24++ experiment (Table 2) is the closest thing to a realistic test. However, the paper never says how many of WMT24++'s unknown characters are covered by the 865-row fix. The remainder still go to `<unk>`, and the gap that measures what a real deployment would see is not reported.
   - What is missing: extend the vocabulary with a test-set-agnostic character list, for example the top-N missing characters by frequency in a large monolingual corpus, or every character in a standard set such as GB 2312/GB 18030 level 1–2 or Big5. Mine pairs for those. Evaluate on test sets whose characters played no role in vocabulary selection. Report coverage, mining yield and quality.
2. **The sentence-level gains are too small for users to notice, and the paper never says what should change in practice.** On affected sentences, the best NLLB-3.3B system gains +0.009 COMET and +0.31 MetricX (Table 1, Table 9). Over a full test set where only 32% of sentences are affected, that shrinks to roughly +0.003 COMET, well below the range at which I would pursue a deployment. The zero-data initialization moves COMET by at most +0.006, not significant (§7).
   - What users would notice is getting names right: name recovery goes from 16% to 53%, and Table 11 shows 279 vs. 7 name targets. But the paper buries this behind three metric families and a structure study.
   - Even the name metric is lenient. In Table 11 the "fixed" output gives "Xue Zhifeng" for 薛兆丰 (Xue Zhaofeng), which counts as a recovered target but is still a wrong name for the user. Full-name accuracy is not measured.
   - The conclusion (§9) says what a missing character "needs". It never tells a practitioner whether to deploy this, when, and over what alternative.
3. **The byte-fallback LLM wins clearly, and no cost comparison or obvious production alternative is evaluated.** Qwen2.5-7B zero-shot reaches 47.3% judged vs. 26.9% for the best fix (Table 1) and 42.6% vs. 21.6% on WMT24++ (Table 2). Its COMET gain is 4–5× larger (+0.041). For a practitioner the relevant comparisons are against:
   - (a) switching to a model that already covers the characters: MADLAD-400 3B has only 67 unknown characters vs. NLLB's 865 (§3), yet its quality on these sentences is never reported;
   - (b) routing only the affected sentences to an LLM. Detection is trivial and deterministic, since the tokenizer emits `<unk>`, so only about a third of traffic pays the LLM cost;
   - (c) cheap pipeline fixes: variant/compatibility normalization of the unknown characters to known ones, dictionary-based placeholder/terminology injection, or lexically constrained decoding with CC-CEDICT glosses.

   None of these is evaluated, and no latency, throughput or compute figures are given for any system. Without them I cannot tell whether the method is worth adopting rather than one of the alternatives. The conclusion's concession that "the remaining gap is not representation alone" is accurate but leaves the practical question open.
4. **The evaluation hinges on an unvalidated, very strict LLM judge, and the human evaluation is missing.** Absolute judged-correct rates are strikingly low:
   - 16.4% for the untouched NLLB-3.3B, which already gets 49% of content-word targets right;
   - 26.9% for the best fix;
   - single digits to low teens for most zero-data cells (Table 4).

   §4 admits the judge is "strict in absolute terms" and defers calibration to the human evaluation in §8, which is not done. Further problems:
   - The judge (Qwen2.5-32B) is from the same family as the compared Qwen2.5-7B, so self-preference bias could inflate the LLM-vs-remedy gap.
   - The P(yes) > 0.5 threshold is not justified.
   - The judge prompt printed in Appendix B is a *pairwise A/B adequacy/fluency* prompt with a "Winner" field. It does not match the §4 description, which says the judge answers "whether the output conveys the marked words correctly" via P(yes). As printed, the main metric's prompt is not reported, which is a reproducibility problem.

   Because the zero-data results (§7) rely on the judge alone (the dictionary metrics are compromised by the shared CC-CEDICT, as the authors note), the human evaluation is essential. Without it, §7 rests on an uncalibrated proxy.
5. **Costs and training settings for the main fix are not reported.** There are no GPU-hours, no wall-clock figures, and no account of the mining procedure (what counts as a "pair containing the character", any filtering, how many characters get fewer than 50 or zero pairs). The 163,651-pair training set has no clearly stated hyperparameters. Table 17 appears to describe the decomposition grid (1,000 pairs, 500 test sentences), not the coverage fix.
   - The method also depends on CC-CEDICT (license CC BY-SA, coverage gaps for rare names, place names and Cantonese-specific characters) and on in-domain parallel data that contains the rare characters. Neither the dependency nor the coverage limits are discussed.
   - The paper should state what fraction of the 865 characters have a CC-CEDICT entry and mined pairs, and how §7 behaves for characters without an entry.
6. **No regression check on unaffected sentences, and no whole-test-set numbers.** The frozen variant should be regression-free by construction, but the paper should verify and say so. That is its strongest deployment argument. The "+ LoRA" variants modify shared weights and can regress the 68% of unaffected traffic. Only affected sentences are scored (Table 1, Table 9). A production evaluation needs full-test-set COMET/MetricX and a regression rate on unaffected sentences.
7. **The structure study takes up space without informing a decision.** §6 and Appendix Tables 10, 12 and 14 test full-input replacement with radicals, Cangjie, Wubi, bytes and random indices on a pretrained model. A 0.33–0.52 COMET drop is the expected result of feeding a pretrained model inputs it has never seen. It is a strawman for the pretrained setting, and nobody in production would consider it. The negative result for structure *priors* (Tables 3, 4, Figure 1) is useful and could be stated in a paragraph. The space would be better spent on Weaknesses 1–3.
8. **The zero-data contribution is small and short-lived.**
   - On NLLB-3.3B the weighted prior's lead is gone by two pairs per character (Figure 1, Table 6).
   - Its absolute level is low: 17.9% judged vs. 11.9% for the mean.
   - The 2:1 weight was tuned after looking at split 1 (Limitations).
   - On opus-mt, M2M and MADLAD nothing is significant (Table 5).

   In practice, finding one or two parallel sentences per character is usually cheaper than building a gloss-to-embedding regression. So the setting where this helps (characters with zero parallel data but a CC-CEDICT entry) needs to be shown to be common in real traffic. The persistent name gain on NLLB-600M (Table 6, mean stuck at ≤4.2% through 20 pairs) is odd. It suggests the mean-initialized rows are not learning names on the small model, and the paper does not explain it.
9. **Minor points.**
   - The Qwen2.5-7B baseline is fairly weak for 2026. If a 7B model already wins by 20 points, the practical case only gets worse against stronger LLMs. The paper should say so.
   - The benchmark release (§3) would be more useful with a fixed split and a scoring script that implements the judge.
   - Table 9's caption mentions bold entries; please confirm they render.
   - The self-citation for MetricX's strength on Zh→En (Thompson, 2026) should be checked for anonymity compliance.

## Questions for the authors

1. Exactly which characters receive new rows in the main experiments? The test-set unknown characters, or a list chosen independently of the test sets? For WMT24++, how many of the unknown characters in its 338 affected segments are covered by the 865-row fix?
2. How many GPU-hours do mining and training take for the frozen fix and the + LoRA fix on NLLB-3.3B? What hyperparameters were used for the 163,651-pair runs?
3. Is the frozen fix's output on unaffected sentences bit-identical to the base model's? What are the full-test-set COMET/MetricX changes for each variant?
4. What exactly is the prompt for the §4 yes/no judge? The Appendix B prompt is pairwise. How was the 0.5 threshold chosen? Did you check for Qwen-family self-preference, for example by re-judging a subset with a non-Qwen judge?
5. How do MADLAD-400 3B (67 unknown characters) and a "route affected sentences to Qwen" hybrid compare on the same affected sentences, in quality and in cost?
6. What share of the 865 missing characters are variant or compatibility forms that could be normalized to characters NLLB already knows? What share lack a CC-CEDICT entry?
7. What is full-name accuracy (all characters of the name correctly romanized), as opposed to recovery of one syllable-word?
8. Why does the mean initialization on NLLB-600M fail to learn names even with 20 pairs per character (Table 6), when the frozen main fix reaches 45% names?

## Missing references

- Sato et al. (2020), "Vocabulary Adaptation for Domain Adaptation in Neural Machine Translation" (Findings of EMNLP 2020). This is vocabulary/embedding adaptation for pretrained NMT, directly relevant to the extension remedy.
- Liu et al. (2024), "OFA: A Framework of Initializing Unseen Subword Embeddings for Efficient Large-scale Multilingual Continued Pretraining" (Findings of NAACL 2024). This is embedding initialization for new tokens from existing ones.
- Hokamp & Liu (2017), "Lexically Constrained Decoding for Sequence Generation Using Grid Beam Search" (ACL 2017), and Dinu et al. (2019), "Training Neural Machine Translation to Apply Terminology Constraints" (ACL 2019). These are the standard dictionary-injection baselines a practitioner would try first with CC-CEDICT.
- Kudo & Richardson (2018), SentencePiece (EMNLP 2018 demo). Byte fallback is the mechanism that gives the LLMs "no gap" (§3) and deserves a citation.
- CC-CEDICT itself should be cited (resource URL and license).

## Scores

- **Soundness: 3.5.** The core contrast (embedding vs. none) is well controlled. However, vocabulary selection uses test-set characters, the main metric is an uncalibrated judge whose prompt is not reported correctly, and costs and regressions are not measured.
- **Excitement: 2.5.** The problem is real and the frozen fix is elegant. But sentence-level gains are below what users notice, a small LLM wins by about 20 points, and the obvious production alternatives (switching models, routing, normalization, constrained decoding) are not compared.
- **Overall Assessment: 3.0 (Findings).**
- **Reviewer Confidence: 4.**

## What would raise my Overall score by one point (prioritized)

1. **A realistic deployment setting.** Extend the vocabulary with a test-set-agnostic character list (frequency-ranked missing characters from a large Zh corpus, or a standard character set), mine pairs for those, and evaluate on test sets that played no role in selection (WMT24++ and ideally a non-news domain). Report coverage of the test-set unknown characters, mining yield, and the quality gains.
2. **Head-to-head practical baselines with cost.** On the same affected sentences, compare against:
   - (a) MADLAD-400 3B as-is;
   - (b) routing only `<unk>` sentences to Qwen2.5-7B (and to a stronger current LLM);
   - (c) variant normalization;
   - (d) CC-CEDICT terminology injection or lexically constrained decoding.

   Report quality (COMET, MetricX, judge, full-name accuracy) next to latency/throughput and training GPU-hours. Then state plainly when NLLB + new embeddings is the right choice.
3. **Complete and report the human evaluation**, calibrate the judge against it (agreement, a threshold justified by the calibration), and print the actual yes/no judge prompt. Add a non-Qwen judge on a subset to rule out family bias. This matters most for §7, which rests on the judge alone.
4. **Report full-test-set COMET/MetricX and regression rates on unaffected sentences** for each variant, and state explicitly that the frozen fix is regression-free. That is the strongest selling point for deployment.
5. **Rebalance the paper around the result that changes practice:** something like "if you must serve NLLB, add a frozen embedding row per missing character; it fixes names (16%→53%) and words at near-zero risk and cost; pinyin hacks fix only names". Compress the full-input structure study (Tables 10, 12, 14) into one paragraph.
