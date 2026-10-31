# ARR Review — "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

**Reviewer persona:** industry MT engineer deploying NLLB-class closed-vocabulary models for zh→en. I care about adoption cost, user-visible gains, regression risk, and whether LLMs make the problem moot.

(The PDF did not render as page images, so I read the LaTeX source with the macros expanded. I checked that the compiled PDF is byte-identical to the submitted one.)

---

## Paper summary

NLLB-200 has a dedicated token for only 3,719 of 27,584 CJK characters and maps the rest to `<unk>`. The paper reports that 32% of sentences in pooled WMT20/21 + FLORES+ zh test data (1,914 of 5,955) contain at least one such character, although these characters are only 3.2% of the characters in those sentences. M2M-100, opus-mt and MADLAD-400 have smaller gaps. The paper then compares source-side remedies on NLLB-600M/3.3B, opus-mt and M2M-100:
- LoRA alone with `<unk>` kept;
- pinyin substitution, at inference only or with LoRA;
- component decomposition, with or without new component embeddings;
- vocabulary extension: one new embedding row per `<unk>` character, mean-initialized, trained on up to 50 mined WMT19 pairs per character, with the base model frozen or with LoRA.

Scoring uses two automatic proxies: name targets (reference words that romanize an unknown character) and content-word targets (CC-CEDICT glosses found in the reference). It also uses two LLM judges (Qwen2.5-32B, Gemma-2-27B), plus COMET/MetricX.

Headline: new embeddings raise NLLB-3.3B name recovery from 16% to 47–53% and content words from 49% to 71–72%. Judged-correct sentences go from 16.4% to 26.9%. Pinyin helps names only. LoRA without new rows does nothing. The frozen fix leaves unaffected outputs byte-identical. The second half of the paper argues that character structure adds nothing in any of five uses: radical initialization, component embeddings, predicted embeddings for characters with no data (equivalence bounds of ±3 points), few-shot, and whole-input decomposition. Qwen2.5-7B zero-shot beats every remedy (47.3% judged correct vs. 26.9%), and so does Qwen2.5-1.5B. The authors release 1,989 affected sentences with targets. The human evaluation is pending.

## Strengths

1. **It names a real and under-documented production problem and measures it.** The coverage numbers (§3) are useful in their own right. Knowing that roughly a third of zh news sentences contain a character NLLB turns into `<unk>` is something I would want before choosing NLLB for zh→en. Comparing tokenizers across NLLB, M2M, opus-mt and MADLAD is directly useful when choosing a model.
2. **The recommended fix is very cheap to adopt.** The frozen variant adds embedding rows (24M parameters on 600M, 1.5% of 3.3B), changes no existing weight, and masks the new ids from the output. The paper verifies empirically that unaffected outputs are byte-identical (§5, "What it costs"). Very few published MT improvements can be shipped as a pure additive patch. This is the most practically valuable result in the paper.
3. **The evaluation targets the right words.** Sentence-level COMET barely moves (+0.009 on affected sentences, Table 1), and the authors say so rather than overselling it. The name/content-word split is a good diagnostic. It shows cleanly that pinyin works for names but not for meaning (Table 1: pinyin+LoRA gets 54% names but 46% words, vs. 53%/71% for new embeddings). That is a practical design insight.
4. **The controls are fair and the paper is honest about LLMs.** LoRA-alone on the same mined pairs is the right ablation. The shuffled-pinyin initialization and shuffled-label erasure controls are well chosen. The paper states plainly that a byte-fallback LLM wins, checks for self-preference with a second judge family, and runs a scale sweep (Qwen 0.5B/1.5B/3B) and a post-cutoff test set (WMT24++).
5. **The statistics are careful.** Holm correction, a character-clustered bootstrap for per-character interventions, and equivalence testing instead of "not significant" in the zero-data structure analysis (Table 5) are better than typical for the venue.

## Weaknesses (most serious first)

1. **The paper's own results undercut its practical case, and the paper never makes the engineering comparison that would settle it.** Qwen2.5-7B zero-shot is judged correct on 47.3% of affected sentences against 26.9% for the best NLLB-3.3B fix (Table 1; 78.2% vs. 47.3% under Gemma, Table 6). Qwen2.5-1.5B, under half the size of NLLB-3.3B, already beats every remedy (§5, "The byte-fallback reference"). On WMT24++ the lead is +21.0 points. The conclusion concedes "where a model can be replaced, that is the stronger fix." For a practitioner, then, the only question is when the model cannot be replaced, and the paper never describes that regime. There are no latency or throughput numbers, no memory or cost comparison between NLLB-3.3B and Qwen2.5-1.5B, and no quality comparison on *unaffected* sentences (where NLLB might still win). Nothing on the many-to-many requirement that often keeps NLLB in production is discussed. Without this, the fix reads as a patch for a model the paper itself shows is dominated. At minimum: (a) report general-domain COMET for NLLB-3.3B vs. Qwen2.5-1.5B/3B/7B on full test sets, not only affected sentences; (b) report tokens/s and GPU memory; (c) evaluate MADLAD-400 (only 67 unknown characters, §3), the obvious closed-vocabulary drop-in, and at least one MT-specialized LLM (e.g., Tower).

2. **The user-visible gain is small and is measured only by proxies; the human evaluation is missing.** The best fix moves judged-correct affected sentences from 16.4% to 26.9% (Table 1). Affected sentences are 32% of traffic, so this is about 3 points of sentences overall, and roughly 73% of affected sentences are still judged wrong. The judges are explicitly "used for comparisons, not absolute accuracy" (§4). They agree with each other only moderately (κ 0.40–0.52), and Gemma accepts about twice as often (Table 6). The automatic proxies have high floors: the untouched NLLB-3.3B already "translates" 49% of content-word targets, and opus-mt 75% (Table 7). This suggests the gloss-in-output check credits context guessing. The pending human study (§7) is therefore not a formality. It is the only measure of absolute quality and the only calibration of either judge. The Introduction already claims scoring with "human labels," which is currently an overclaim. **How much the missing human eval matters:** I think the *ranking* of remedies survives without it, because names, words, two judges, COMET and MetricX all agree. But the size of the user-visible gain, the pinyin-vs-embedding tie on names, and any claim that the fix is "worth deploying" depend on it. It should be present before acceptance at a main venue.

3. **The regression-risk claim is narrower than it is phrased.** "It can therefore be added to a deployed model without regression testing on unaffected input" (§5) rests on 378 unaffected newstest sentences. For the frozen variant this holds largely by construction. But:
   (a) **NLLB is multilingual.** The new rows are keyed on CJK code points, so Japanese (kanji) and Korean (hanja) input, and Chinese text sent with other language codes, will also route to embeddings trained only on zh→en Chinese meanings. That is a behavior change for other source languages, and it is neither tested nor mentioned.
   (b) **Regressions on *affected* sentences are not reported.** Only name-level wins and losses appear (279 vs. 7, Table 8). I need the per-sentence COMET/MetricX loss rate and the judge "flip to wrong" rate for the fixed model vs. untouched.
   (c) **The best numbers come from the LoRA variants, which change every output.** Their effect on unaffected sentences is never measured.
   (d) **About 19k of the 23,865 new rows receive no training** (only 4,971 characters meet the 5-occurrence mining threshold, §4) and stay at the mean embedding. The paper never compares a mean-initialized untrained row against plain `<unk>` for a character outside the training data. That is exactly the long-tail case production traffic will hit. The zero-data section compares priors *against the mean*, not the mean against untouched `<unk>`. It even reports that with LoRA, untrained rows get *worse* than in the frozen model (§6).

4. **Domain transfer of the fix is not established.** The training pairs come from WMT19 news. 861 of the 865 test-set unknown characters have mined pairs (§6), and 84%/94% of name/content-word targets occur in the training pairs (§5, "What the gains rest on"). The headline therefore measures in-domain recall of characters seen in training. The one partly out-of-domain test, WMT24++, shows a smaller gain (14.2% → 21.6%, Table 2) and no LoRA or pinyin comparison. Production traffic in e-commerce, social media, legal, or names-heavy domains (rare surname characters, Cantonese/HK names) will have a different distribution of unknown characters and less mined data. The paper needs to report recovery as a function of the number of training pairs per character, beyond the 5-vs-50 slice in Table 3, and to say what fraction of *test* unknown characters in a non-news domain have any WMT19 pairs.

5. **The name metric favors pinyin-shaped romanizations and may overstate the pinyin remedy.** Name targets are capitalized reference words that "segment fully into pinyin syllables" (§4). This leaves out Wade-Giles, Cantonese/Jyutping, Hong Kong and Taiwan names, and English given names, and it uses exact word match: "Da Peng" counts, "Dapeng" or "Ta-peng" may not. Any remedy that outputs Hanyu Pinyin is advantaged by design. That includes pinyin input, which reaches 45% names with *no training at all* (Table 7), a result worth highlighting for practitioners in itself. In the Traditional/Cantonese breadth test (Table 2), where non-pinyin romanizations are common, only the judge is reported, so this bias cannot be checked there.

6. **About half the paper is the structure question, which matters little to deployment.** §6 is careful work, but the "whole input" experiment is admittedly a strawman ("These inputs lose information"). Its 72-of-72 result does not add much. For a practitioner the structure section's message comes down to one sentence: don't bother with radicals. I would trade much of §6's main-text space for deployment-relevant analysis (Weaknesses 1, 3, 4). Relatedly, the main technique (new embedding rows, frozen or with LoRA) is standard vocabulary extension (Artetxe et al. 2020 and later work, all cited). The novelty lies in the empirical comparison and the benchmark, not the method. That caps excitement.

7. **Missing operational details make the fix hard to reproduce.** The paper does not report:
   - training time or compute for mining and fitting the rows;
   - how multi-character `<unk>` spans are segmented and routed;
   - whether NLLB's SentencePiece normalization (NFKC) folds any compatibility ideographs before the `<unk>` stage;
   - whether the trained embedding patches themselves are released (only the 1,989 test sentences are listed as released, §3).

   An engineer cannot apply the fix from the paper alone.

8. **The output side is out of scope, but it is the larger deployment problem for many users.** New ids are masked from the output (§4, Limitations), so en→zh NLLB still cannot *generate* the same 23,865 characters. The paper should state this plainly in the coverage section. An NLLB-based en→zh system has the same gap on the output side, and this paper does not address it.

## Questions

1. What is the latency, throughput and GPU memory of NLLB-3.3B (+fix) vs. Qwen2.5-1.5B and 3B on the same hardware? What is their quality on the *full* (affected + unaffected) test sets?
2. With the frozen fix, how does NLLB behave on Japanese and Korean inputs containing affected CJK code points? Did you consider restricting the new rows to `zho_Hans`/`zho_Hant`/`yue_Hant` source codes?
3. For characters without mined pairs, is the mean-initialized row better or worse than `<unk>`? This applies to roughly 80% of the added rows.
4. On affected sentences, what fraction get worse under the fix (COMET/MetricX per sentence; judge yes→no flips)?
5. Why was MADLAD-400 used only for coverage counts and not evaluated? It looks like the obvious "replace the model but stay closed-vocabulary" option.
6. Would a hybrid (pinyin substitution at inference for characters inside NER-detected names, plus new embeddings elsewhere) beat either alone? Your Table 3 "mean + pinyin" row suggests the two can be combined.
7. How sensitive are the gains to the mining threshold (5 occurrences) and cap (50 pairs)? What do mining and training cost in wall-clock time?
8. Will you release the trained embedding patches and the routing code, not only the benchmark?
9. For the human study: will it report absolute accuracy for the fix and for Qwen, and will it include a check of the name metric against non-pinyin romanizations?

## Missing references

- Kudo & Richardson (2018), "SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing" (EMNLP demo). The byte-fallback/`<unk>` behavior at the center of the paper comes from this tokenizer.
- Alves et al. (2024), "Tower: An Open Multilingual Large Language Model for Translation-Related Tasks." An MT-specialized LLM baseline.
- Xu et al. (2024), "A Paradigm Shift in Machine Translation: Boosting Translation Performance of Large Language Models" (ALMA, ICLR 2024).
- Hendy et al. (2023), "How Good Are GPT Models at Machine Translation? A Comprehensive Evaluation."
- Kocmi & Federmann (2023), "Large Language Models Are State-of-the-Art Evaluators of Translation Quality" (GEMBA, EAMT). Relevant to the LLM-judge methodology.
- Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (NeurIPS Datasets & Benchmarks).
- Panickssery et al. (2024), "LLM Evaluators Recognize and Favor Their Own Generations" (NeurIPS). Directly relevant to the self-preference argument in §5.
- Wang et al. (2022), "Expanding Pretrained Models to Thousands More Languages via Lexicon-based Adaptation" (ACL). Vocabulary/lexicon adaptation of pretrained models.

## Scores

- **Soundness: 3.5 / 5.** The comparisons are well controlled and well tested. The remedy ranking is convincing. Deductions: no human evaluation yet; high-floor proxies; regression claims tested narrowly; no long-tail (untrained-row) analysis.
- **Excitement: 2.5 / 5.** The coverage finding and the zero-regression patch are useful. But the method is standard vocabulary extension, the user-visible gain is modest (about 10 judged points on a third of sentences), and the paper's own LLM results suggest the problem is going away for anyone who can switch models.
- **Overall: 3 / 5 (Findings).** A careful, honest empirical paper with a useful benchmark and a deployable patch. Its practical significance is not argued against the obvious alternative, and its absolute-quality claims wait on a human study that has not been done.
- **Confidence: 4 / 5.**

## What would raise my Overall by one point

1. **A completed human evaluation.** It should report absolute word-level accuracy for untouched, the fix and Qwen, and calibrate both judges.
2. **A deployment-regime analysis.** Latency, memory and full-test-set quality (affected and unaffected) for NLLB-3.3B+fix vs. Qwen2.5-1.5B/3B/7B and MADLAD-400. It should state concretely when the fix is the right choice.
3. **A real regression analysis.** Per-sentence loss rates on affected sentences, unaffected-sentence quality for the LoRA variants, behavior on Japanese/Korean inputs, and mean-row vs. `<unk>` for characters with no training data.

If these are done and the results hold, I would see this as a solid main-conference practical paper (3.5–4). Several of these items could replace main-text space currently given to the whole-input decomposition experiment.
