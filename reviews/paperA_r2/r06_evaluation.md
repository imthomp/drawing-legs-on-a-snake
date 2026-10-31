# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: MT evaluation (automatic metrics, LLM-as-judge, human evaluation)

## Paper summary

The paper looks at Chinese characters that closed-vocabulary pretrained MT models (NLLB-200, M2M-100, opus-mt) map to `<unk>`. For NLLB, such a character appears in 32% of pooled WMT20/21 + FLORES+ sentences (1,914 of 5,955). The authors compare source-side remedies on the affected sentences: LoRA alone, pinyin substitution (with and without LoRA), decomposition into components (with and without new component embeddings), and vocabulary extension (one new embedding row per missing character, trained with the model frozen or with LoRA). There are four kinds of evaluation:
- two targeted lexical metrics: name recovery, which needs an exact match to a capitalized reference word that segments into pinyin, and content-word recovery, which needs a CC-CEDICT gloss that also occurs in the reference;
- a reference-based binary LLM judge (Qwen2.5-32B-Instruct, threshold P(yes) > 0.5), with Gemma-2-27B-it as a second judge;
- COMET-22 and MetricX-24 on the affected sentences;
- a human evaluation that is still pending.

Main findings:
1. New embeddings repair both names and content words, even with the model frozen. Pinyin repairs names only. LoRA with `<unk>` kept does nothing.
2. Character structure (radical init, component embeddings, ridge-predicted embeddings from components, strokes or glyphs, whole-input decomposition) never beats a plain embedding. For zero-data characters it is "equivalent to the mean within ±3 points."
3. Qwen2.5-7B, which uses byte fallback, beats every remedy.

The authors release the 1,989 affected sentences with their targets.

## Strengths

1. **A well-posed, practical problem with a clean intervention.** The frozen extension leaves all 378 unaffected outputs in a 500-sentence sample byte-identical to the untouched model's. That is a real deployment property, and it is checked directly rather than argued.
2. **Evaluation aimed at the phenomenon, not sentence-level averages.** The authors see that COMET barely moves (+0.009 for the best remedy on NLLB-3.3B, Table 1) because the repaired characters are a small share of each sentence. They build targeted measures for that reason. Splitting the targets into names (transliterable) and content words (must be translated) is the paper's best design decision: it is what exposes the pinyin result (54% names but 46% words, Table 1).
3. **Several measures converge on the main remedy ordering.** On the headline comparison, new embeddings vs. untouched/LoRA-alone/pinyin, the two targeted metrics, two judges from different families, COMET and MetricX (Table 5) all point the same way. The effects are large: content words +25 points, judged-correct 16.4% → 26.9% (Qwen judge) and 31.9% → 47.3% (Gemma judge). I believe the main remedy result will survive human evaluation.
4. **Statistics are better than usual for the area.** Holm correction within declared families (Table 11). A character-clustered bootstrap for the zero-data experiments, where the unit of treatment is the character (the authors report the interval inflation, about 1.17×). Equivalence testing instead of reading non-significance as absence. Seed replication. A shuffled-pinyin control (Table 3), and shuffled-label controls in the probing and erasure analysis.
5. **Honest scoping.** The authors show the byte-fallback LLM wins and say so in the conclusion. They also hand-checked name targets that are English words (16 false positives among 206).
6. **The judge prompt is given verbatim** (Appendix, "Judge prompt"), with the scoring rule (P(yes)/(P(yes)+P(no)), case-folded tokens). This makes the judge reproducible.

## Weaknesses (most serious first)

### W1. Neither judge has any validity evidence, yet the structure null result, the paper's most novel claim, rests on the judge alone, and judge noise biases toward "equivalence"
The only evidence offered for the LLM judges is that they agree with each other. Item agreement is 70–90%, κ = 0.40–0.52, which is only moderate. They also "agree on significance in 65 of 68 comparisons" (§4, Table 4). Neither number is validity evidence:
- Both judges see the same reference and the same marked source. Their errors are therefore likely correlated (e.g., both reward surface overlap with the reference). Agreement between two correlated instruments does not show that either is correct.
- Agreeing on significance is easy when effects are large (the headline effects) or exactly null (most structure comparisons). It says little about the regime that matters, effects of 1–3 points. The three disagreements are not identified.

This matters most for §6, "For characters with no training data" (Table 7). That analysis claims structure initializations are *equivalent* to the mean within ±3 points (17 of 19 cells) and that "no upper confidence bound exceeds 4.9 points." These are equivalence claims made with an instrument whose item-level error rate is unknown and plausibly large. Suppose the judge's errors are non-differential across arms. Then misclassification shrinks every between-arm difference toward zero and narrows the apparent effect, which makes equivalence *easier* to declare. For an equivalence claim, a noisy judge is anti-conservative, not conservative.

The margin is also loose relative to the baseline. The frozen mean-init judged-correct rate on held-out characters is about 12% (11.9% on NLLB-3.3B, §6 "As components…"). A ±3-point margin is therefore about ±25% relative. The paper gives no justification for 3 points and does not say whether it was fixed in advance.

What I need:
- judge–human agreement on the zero-data items specifically;
- a disattenuated or measurement-error-corrected bound, or at least a sensitivity analysis showing what true effect could hide given the judge's measured sensitivity and specificity;
- a justification of the margin in relative terms.

### W2. The planned human evaluation (§7, pending) does not cover the claims that need it most, and as written it may still be too small
The contribution list says the comparison is "scored with targeted metrics, two LLM judges, and human labels" (§1). No human labels exist yet. That sentence must not stay in a submitted version unless the study is complete.

The planned design (§7 placeholder) is three blinded annotators, word-level, NLLB-3.3B only, four systems (untouched, pinyin+LoRA, new emb.+LoRA, Qwen2.5-7B), majority vote, Fleiss' κ, judge calibration, and a pre-fixed analysis plan. That is a sound start. It has these gaps:
- **No sample size or power analysis.** Calibrating two judges per system and per subset (name-only vs. other) needs enough items per cell to estimate sensitivity and specificity with useful precision. Roughly 100+ items per system × subset is my estimate. A few dozen items in total will not do.
- **No zero-data or structure arms.** The human study covers the remedy comparison, which is already well supported by converging measures (Strength 3). It does not cover §6, which rests on the judge alone (W1). At minimum, include mean vs. radical vs. predicted-components initializations on the held-out-character sentences for one model.
- **Agreement must be reported per system, not just pooled.** The risk is *differential* judge error. Pinyin-derived outputs produce romanizations; Qwen produces fluent LLM-style text; untouched NLLB hallucinates names (e.g., "Haizhu" for 海淀 in Table 9). A pooled κ can hide a judge that is accurate on one system and biased on another. That is precisely the bias that would distort the system ranking.
- **Unspecified annotator protocol.** Do annotators see the reference? If they do, they inherit the reference-overlap bias the judge may have (W3). Do they judge each marked character separately or the sentence as a unit? What counts as an acceptable romanization (Wade-Giles, Cantonese, established English exonyms)? Who are the annotators (native Chinese speakers with English proficiency)?
- **Threshold-free calibration.** "Calibration of both judges" should mean a reliability curve or ROC/AUC of P(yes) against the human label, plus the human-optimal threshold for each judge. Gemma accepts about 2× as often as Qwen at the same 0.5 threshold, so a single fixed threshold is arbitrary for at least one of them.

How much the missing study matters: for the §5 remedy ordering, moderately. The direction is very likely right, but absolute rates and the names/words magnitudes are unvalidated. For the §6 equivalence claims and the Qwen-vs-remedy gap, a lot. Without it, the paper's evaluation story is "two uncalibrated proxies that agree with each other."

### W3. The targeted metrics and the judge disagree a lot on absolute rates, and the paper never reconciles them at the item level
On NLLB-3.3B name targets:
- untouched: 16% recovered by the name metric, but 10.4% of name-only sentences judged correct;
- new emb.+LoRA: 53% vs. 30.7%;
- pinyin+LoRA: 54% vs. 31.8%.

Qwen2.5-7B recovers 73% of names and 83% of content words but has only 47.3% of sentences judged correct (Table 1). The authors attribute this to the judge being "strict in absolute terms" (Limitations), but they never show *what* the judge rejects. Possible reasons:
(a) multi-character sentences, where every mark must pass in one yes/no;
(b) the prompt marks *characters* but asks about "the word or name", which leaves the word boundary to the judge;
(c) real target-metric false positives;
(d) judge errors.

These have very different consequences. Needed: an item-level confusion table between each targeted metric and each judge, the judged rate stratified by number of marked characters per sentence, and a manual look at a sample of disagreements. Without this, the reader cannot tell which instrument to trust when they disagree. They do disagree on the one comparison where they ought to agree: on names, pinyin+LoRA ties the new embeddings under both, but at levels about 22 points apart.

### W4. The content-word metric has a very high floor, which undermines its reading as "the model now knows the character's meaning"
A model that cannot read the character at all still gets 49% of content words (NLLB-3.3B), 40% (NLLB-600M) and 75% (opus-mt) (Tables 1, 5). Part of this is legitimate inference from context or from the other, known characters of a multi-character word (e.g., 葡【萄】 → "grape"). But the size of the floor suggests that many targets are glosses the output contains for reasons unrelated to the unknown character. Common or polysemous CC-CEDICT glosses that happen to occur in the reference would do this. The opus-mt floor of 75% on 118 targets is especially suspicious.

So the metric's dynamic range is compressed and model-dependent, and comparing "+25 points" across models is hard. Suggested fixes:
- report the floor by gloss frequency;
- exclude targets whose gloss also appears in the untouched output for a counterfactual source with the character deleted or masked;
- or restrict to single-character words / words in which the unknown character carries the meaning.

The metric is also exact lexical match against the reference-attested gloss. It will miss synonyms and inflections, and it favors systems whose lexical choices track the reference. That is a known problem with targeted term accuracy (cf. the WMT21 terminology task's discussion of exact-match term metrics).

### W5. The name metric's construction favors pinyin-producing systems
A name target must be a reference word that "segments fully into pinyin syllables," and recovery is an exact-word match (§4 Targets). The metric therefore only counts names that are romanized in standard Hanyu Pinyin in the reference. It cannot see Cantonese or Wade-Giles romanizations (relevant for the Traditional/Cantonese test in Table 2), established exonyms, or names translated rather than transliterated. Spacing variants ("Hai Dian" vs. "Haidian") and apostrophes ("Xi'an") also fail.

Pinyin substitution emits pinyin by construction, so it is structurally advantaged on exactly this metric. The headline "pinyin recovers names as well as new embeddings" (54% vs. 53%) may partly reflect that. The judge's name-only numbers (31.8% vs. 30.7%) are a useful check, but the judge sees the same pinyin-romanized reference. Report how many candidate name words were *excluded* because they do not segment into pinyin, and include a case-, space- and apostrophe-insensitive variant of the matcher.

### W6. The self-preference and LLM-style bias argument for the Qwen comparison is too quick
The primary judge (Qwen2.5-32B) scores a same-family system (Qwen2.5-7B). The paper's rebuttal is that "the Gemma judge rates Qwen even higher" (§5, "The byte-fallback reference"). But Gemma rates *everything* higher (about 2×). The relevant quantity is the Qwen-vs-remedy gap relative to each judge's scale:
- in absolute points, Gemma's gap is larger (30.9 vs. 20.4);
- as a ratio, Qwen's judge favors Qwen slightly more (47.3/26.9 = 1.76 vs. 78.2/47.3 = 1.65).

Neither shows the absence of self-preference. Both judges are also LLMs, and there is documented evidence that LLM judges prefer fluent LLM-style output over NMT output, which would inflate Qwen relative to all NLLB systems under both judges. The targeted metrics are judge-free and also favor Qwen (73%/83%), which helps the qualitative claim. Still, a third, non-Qwen judge or human labels on the Qwen arm are needed before quoting a specific gap ("+21.0 points over the NLLB-3.3B fix, +34.6 under Gemma").

### W7. The judge prompt and protocol have design problems that limit interpretability
(Appendix, "Judge prompt")
- **Singular framing, plural marks.** The prompt asks about "the Chinese word or name marked with 【】" (singular). Many sentences mark several characters, up to six in the Table 9 example. The appendix says a sentence is correct "only if the judge accepts all of them." That describes what the authors intend, not what the protocol enforces: a single next-token yes/no gives no guarantee the model checks every mark. Judging each marked span separately, or asking for a per-mark list, would fix this and would also give the word-level unit the human study plans to use.
- **Marks on characters, not words.** In 大【鹏】 or 杜海【涛】 the judge must decide whether "the word" is the character, the given name, or the full name. Mark the CC-CEDICT word or name span instead.
- **No rubric for partial correctness** (right meaning, wrong word sense; right surname, wrong given name, as in "Xue Zhifeng" for 薛兆丰 in Table 9). The binary decision silently absorbs these cases.
- **Reference shown.** This makes the judge largely a soft reference-matcher, so it is not as independent of the targeted metrics as "dictionary-free" suggests (§4). A reference-free variant on a subset would show how much the judge relies on the reference.
- **Threshold at 0.5 for both judges, with no justification**, even though Gemma accepts about 2× as often. Report threshold-free results (mean P(yes), or AUC once human labels exist) as a robustness check.
- **Judge competence on Cantonese and Traditional text (Table 2) is assumed, not tested.** Cantonese-specific characters and colloquial grammar are out of distribution for both judges, and the Cantonese row of Table 2 relies only on them.

### W8. COMET/MetricX are reported but cannot speak to the phenomenon, and the paper half-acknowledges this
Sentence-level neural metrics are known to be weakly sensitive to named-entity errors. Δ values of +0.008 to +0.022 COMET are below commonly cited thresholds for system-level distinctions humans would notice. The paper is right to downplay them, but "MetricX agrees" (§5) adds little. More useful would be a span-level metric such as xCOMET or an MQM-style LLM annotator restricted to the error spans covering the repaired characters. That would bridge the targeted metrics and sentence metrics. Please also state the MetricX-24 variant (hybrid vs. reference-based; model size).

### W9. WMT24++ is a reverse-direction, translationese test
§5 and Table 2 use WMT24++ as a contamination-safe test. The Chinese side of WMT24++ is a human translation *from* English, so zh→en here translates translationese back to the original English. Unknown characters in translated Chinese (e.g., transliterations of foreign names) differ in kind from those in native Chinese news. And the "reference" is the original source, which Qwen may have seen (the authors acknowledge this). This is still a useful robustness check, but it should be described as such and not as a clean held-out replication. Reporting the name/content-word split on WMT24++ would also help.

### W10. Smaller issues
- §5 "Pinyin gets names, not words": "content words … **+25.1 pt below** the new embeddings". The sign is wrong for "below".
- The judge column in Table 1 has no CIs, and the Gemma column in Table 4 has no significance markers. The "65 of 68" count cannot be checked from the paper.
- The name-only and "other" subset sizes are never given, but they are needed to interpret §5's tie claim (31.8% vs. 30.7%).
- Seeds: "largest standard deviation across seeds is 2.0 points on names". Please also report it for the judge.

## Questions

1. How was the ±3-point equivalence margin chosen, and was it fixed before the zero-data results were seen? How does the conclusion change with a relative margin (e.g., ±10% of the mean-init rate)?
2. What is the item-level agreement (κ, confusion matrix) between the name metric and the judge on name-only sentences, and between the content-word metric and the judge on the other sentences?
3. What share of judge rejections of Qwen2.5-7B outputs involve sentences with ≥2 marked characters? How does the judged rate vary with the number of marks?
4. Which 3 of the 68 comparisons do the judges disagree on? Are they concentrated in pinyin or Qwen arms?
5. For the human study: how many items per system and subset? Will annotators see the reference? Will the zero-data initialization arms be included? Will judge–human agreement be reported per system?
6. What is the content-word floor if targets whose gloss appears in the untouched output are excluded, or if only targets where the unknown character is the head or sole morpheme are kept?
7. How many reference name words were excluded because they do not segment into Hanyu Pinyin, especially in the Cantonese/Traditional set?
8. Which MetricX-24 checkpoint and mode were used?
9. Did you try a reference-free judge variant? How far do the system rankings move?

## Missing references

- Kocmi & Federmann (2023), "Large Language Models Are State-of-the-Art Evaluators of Translation Quality" (EAMT 2023; GEMBA). Also Kocmi & Federmann (2023), "GEMBA-MQM: Detecting Translation Quality Error Spans with GPT-4" (WMT 2023). Standard prior work on LLM-as-judge for MT.
- Freitag et al. (2021), "Experts, Errors, and Context: A Large-Scale Study of Human Evaluation for Machine Translation" (TACL). MQM, the obvious human-evaluation framework for span-level errors.
- Guerreiro et al. (2024), "xCOMET: Transparent Machine Translation Evaluation through Fine-grained Error Detection" (TACL). A span-level metric that could localize errors on the repaired characters.
- Amrhein & Sennrich (2022), "Identifying Weaknesses in Machine Translation Metrics Through Minimum Bayes Risk Decoding: A Case Study for COMET" (AACL-IJCNLP 2022). Documents COMET's insensitivity to named-entity and number errors, which directly explains the tiny ΔCOMET.
- Amrhein et al. (2022), "ACES: Translation Accuracy Challenge Sets for Evaluating Machine Translation Metrics" (WMT 2022). Includes named-entity and lexical challenge phenomena.
- Kocmi et al. (2024), "Navigating the Metrics Maze: Reconciling Score Magnitudes and Accuracies" (ACL 2024). Context for whether the reported ΔCOMET/MetricX are meaningful.
- Alam et al. (2021), "Findings of the WMT Shared Task on Machine Translation Using Terminologies" (WMT 2021). Prior work on targeted term-accuracy metrics and their exact-match limitations.
- Panickssery et al. (2024), "LLM Evaluators Recognize and Favor Their Own Generations" (NeurIPS 2024). Self-preference, relevant to the Qwen-judges-Qwen setting.
- Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (NeurIPS 2023 Datasets & Benchmarks). Judge biases in general.

## Scores

- **Soundness: 3 / 5.** The main remedy comparison is well supported by converging measures. The structure equivalence claims and the specific Qwen-vs-remedy gap rest on unvalidated judges whose noise biases toward the null and whose bias is unmeasured. The human evaluation is absent while the contributions claim it.
- **Excitement: 2.5 / 5.** The coverage gap and the released benchmark are useful. That vocabulary extension helps is expected, and the structure-doesn't-help finding is a well-executed negative result. The names/words split is the most interesting idea.
- **Overall: 2.5 / 5** (borderline Findings) in its current form, with the human evaluation missing.
- **Confidence: 4 / 5.**

## What would raise my Overall by one point

Complete the human evaluation and extend it to the claims that need it:
- at least ~100 items per system × {name-only, other}, plus the zero-data mean vs. radical vs. predicted-components arms for one NLLB model;
- per-mark (word-level) labels from native-speaker annotators, with an explicit romanization policy;
- per-system judge–human agreement (κ, sensitivity/specificity) and ROC-based calibration for both judges.

Then use the measured judge error rates to correct or stress-test the §6 equivalence bounds, and add the item-level metric-vs-judge reconciliation of W3. If human labels confirm the remedy ordering, the judges show no large differential error across systems, and the corrected zero-data bounds still exclude effects of more than a few points, I would move to 3.5. Removing "human labels" from the contribution list (§1) until the study exists is required either way.
