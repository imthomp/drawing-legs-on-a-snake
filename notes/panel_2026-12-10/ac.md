# AC meta-assessment (mock ARR, main track, long paper)

**Paper:** Form, Meaning, or Use? What a Pretrained Translation Model Needs to Learn a Character It Cannot Read
**Build read:** latex/build/main.pdf (24 pages: 8 body + refs + appendices A-F), commit `f730cd4 Analysis-first framing: abstract and intro bullets lead with form, meaning, or use; the recipe and the rewrite comparison follow`
**Role:** Area Chair, independent assessment written before seeing reviewer reports. Line numbers are PDF margin numbers.

## Summary of contribution

NLLB-200 maps 23,865 of the CJK characters (1,048 of the 3,500 most common) to `<unk>`. About 32% of pooled WMT20/21 + FLORES+ test sentences contain one (l.165-169). The paper adds one embedding row per unreadable character and trains only those rows. With parallel data this works (l.263-283). The main question is what should teach the row when a character has no parallel data. Three kinds of evidence are compared on a single frozen-model training path against a reference trained on every real pair:

- form (radical, component, stroke, and glyph priors),
- meaning (CC-CEDICT definition, used as an initialization or as training pairs),
- use (ten LLM-written example sentence pairs).

Findings:

1. Form does nothing (0 of 37 significant, 31 of 37 equivalent within ±3 points).
2. A definition recovers about half of the reference's reading gain.
3. Ten LLM examples recover about three quarters (seed-averaged 76%/77% under two LLM judges). The gain survives removing the dictionary from the teacher prompt, a format control, a pinyin control, and a second teacher.
4. In English→Chinese writing, untrained priors flood the output, while trained rows are safe. Example-trained rows are written most often.
5. In decoder-only LLMs (Qwen2.5, Llama-3.1), reading transfers but every trained new token, the real-data one included, is over-produced.

Much of the work is pre-registered, the deviations are disclosed (missed 80% bar, non-disjoint confirmation splits, non-pre-registered equivalence margin), and the robustness work is extensive.

The contribution is a careful, controlled empirical comparison with a useful negative result on form and a practical takeaway. It is not a new method. Its value depends on whether readers accept that "use" here means more than "synthetic parallel data". That is the central framing risk (see Strongest objections).

## Assessment of claims vs evidence

I spot-checked against results/:
- `coverage_stats.json`: 1,914/5,955 = 32.1% affected sentences; 23,865 unknown CJK, 3,719 known. Matches.
- `seeds.json`: confirmation `synth10_prior` 0.757 Qwen / 0.772 Gemma, CIs 0.58-0.93 / 0.62-0.94. Ten examples minus prior is +21 / +23. Pilot examples minus definitions is +40 / +42. Matches the text (l.364-369, l.439-441).
- `writing_trained.json`: per-cell def10/defsent10/synth10 recall, precision, and emissions match Table 3 (bottom).

I found no numerical discrepancies. The issues below are about strength of wording, not wrong numbers.

### Abstract

| Claim (abstract line) | Evidence | Verdict |
|---|---|---|
| 1,048 of 3,500 common characters are `<unk>`, affecting 32% of sentences (l.4-6) | §3, coverage_stats.json | Supported. "Standard test sets" means pooled WMT20/21 + FLORES+ dev/devtest. Fine. |
| Training only the new row repairs the model when parallel data exists (l.6-9) | §5: 16.4%→23.9% judged (Qwen), byte-identical unaffected outputs, LoRA without the new row does nothing | Supported. "Repairs" is strong for 16%→24% absolute judged accuracy. "Improves" is safer. |
| Form "adds nothing measurable" (l.12-13) | §6.1, Tables 9/10/14, 0/37 significant, 31/37 equivalent at ±3 pts | Supported for pretrained NLLB as a prior or with ≤2 real pairs. The ±3 margin was chosen post hoc (l.257-259), and 6 of 37 comparisons are not equivalent. The intro's "bound its effect near zero" (l.75) should say "in most comparisons". |
| Definition recovers "about half", "whether it initializes the row or becomes training data" (l.13-17) | Init: 49-60% (l.314-316). As trained pairs: 39-46% single seed, 43%/37% seed-averaged (seeds.json) | Partly. Half fits the initialization. For definitions as training data the numbers are 37-46%, so "a third to a half" is the honest range. |
| Ten LLM examples recover about three quarters (76%/77%, pre-registered run, three seeds) (l.17-21) | l.362-369, seeds.json | Numbers correct, with two caveats the abstract hides. (a) The CIs are wide (58-94%), and the seed SD is about 0.5 pts, so the "three seeds" adds little: the uncertainty comes from the characters. (b) The pre-registered 80% bar was missed in both runs. "In a pre-registered run" can read as "confirmed". Also, a second teacher (Gemma-4) reaches 95-101% (l.469-474), so "three quarters" describes one teacher, not use in general. |
| "Even when the LLM writes them without the dictionary. Use does the work." (l.21-22) | §6.4: no-dict 85-90% vs 78-85% with; examples beat definitions by 40/42 seed-averaged; definitional sentences 58-63% | Supported as "examples beat definitions under matched training". "Use does the work" is the interpretive leap (see objection 1). |
| Untrained form/definition rows flood Chinese output; example-trained rows are safe and written most often (l.23-26) | §7, Table 3; 6/7 untrained rows break in 4/4 cells; matched-training follow-up: none of 24 break | Supported. "Untrained" carries the whole first half of the sentence. Once definitions are trained they are also safe (l.526-528), so the "separates the kinds of evidence" framing (l.23) is weaker than it sounds. What separates them is recall (1-2% vs 11-18%), not safety. |
| LLM rewrite does better on names, worse on ordinary words (l.27-29) | l.381-407 | Supported on subsets under both judges. The abstract omits that overall the judges disagree in direction: under Gemma the rewrite recovers 94% and ten examples trail it by 3.0 pts, CI crossing zero. |
| In decoder-only LLMs, examples again read best; every trained row is over-produced (l.29-32) | §8, Table 4 | Supported (85% vs 15-17% Qwen cells; all 6 cells break, reference included). |

### Intro bullets

- **Form does not help (l.73-76).** Supported with the margin caveat above. Form is tested only as an untrained prior or alongside a few real pairs. It is never given as training pairs on the same path as the definitions and examples (e.g., "X is water radical + Y" sentences). Section 6.4 matches mechanism for meaning vs use, but form is left out of that match. A reviewer could say form was given the weakest delivery.
- **Meaning gives about half (l.77-81).** See above. "Definitions as training pairs ... do not do much better" understates it: they do worse (39-46% vs 49-54%).
- **Use does the work (l.82-88).** The numbers hold up. "Does not come from sentence format alone" rests on the definitional-sentence control, which is decent. But the paper itself shows that format plus coverage close much of the gap on the common subset (definitional sentences lead bare definitions by 18-19 pts overall but only 4-6 on the common subset, l.465-468). The remaining examples-vs-definitional-sentences gap (20-22 pts) is the real "use" effect, and it is smaller than the 40-point headline.
- **Untrained priors break writing (l.89-97).** Supported. The claim "several times as often" (examples vs definitions) holds: 11-14% vs 1-2% recall in the matched block. The mechanism (a tied output row placed among many contexts gets picked everywhere) is plausible but not tested.
- **A practical recipe follows (l.98-102).** "Worth roughly five to ten real pairs" compares the confirmation share against a separate, single-seed, descriptive run on different characters with a different denominator (fifty pairs, l.369-374). That is a rough analogy, not a measurement, and the bullet states it as a finding. "Safe to generate" is supported (0 of 4 cells break, l.514-516). The recipe is not shown to beat the no-training LLM-rewrite baseline under one of the two judges.
- **The reading result transfers to LLMs (l.103-107).** Supported. The writing failure in LLMs is an interesting negative result. The two logit-bias calibration attempts that both fail make it more convincing.

### Conclusion (l.608-622)

Consistent with the body. "At real-data precision" (l.618-619) is fair: 85-87% vs 76-81%. "New embeddings should be evaluated in generation as well as in reading" is the most portable take-home, and it is earned.

## Presentation

- **Framing.** The analysis-first framing (form vs meaning vs use) is the right choice and much better than leading with the recipe. It gives a general ACL reader a reason to care beyond NLLB and Chinese, and it ties to three literatures (sub-character MT, definition embeddings, few-shot/contextual embeddings). The title works. One risk: "use" invites the reading "synthetic parallel data", which deflates the conceptual claim. The paper should name and address that reading in the intro rather than let reviewers raise it.
- **Abstract.** About 215 words, over the usual 200-word guidance. It is dense with parentheticals ("76% and 77% under two LLM judges in a pre-registered run, averaged over three training seeds") and tries to cover five findings including the rewrite and LLM transfer. Suggested cut: keep coverage gap → fix → form/meaning/use result → writing result → one LLM sentence. Drop the judge/seed parenthetical and the rewrite sentence. Abstract l.23 "Writing separates the kinds of evidence further" is vague.
- **Jargon load.** The paper coins or overloads many terms: cell, split, share/recovered share, prior, start, mean row, reference, writable set, recipe row, condition, judged accuracy, pilot/confirmation. Each is defined, but in §4 all of them arrive in one dense paragraph (l.181-212). A small schematic figure (held-out characters → swap init / add training pairs → read and write → share of reference gain) would cost a quarter column and save the reader a lot.
- **Numbers density.** Sections 6.3-6.4 read like a results log: nearly every sentence carries two ranges and a CI. A general reader loses the thread. Moving half the CIs to tables and keeping one number per claim in prose would help a lot.
- **Table 1 vs text.** Table 1 is single-seed (pilot 86%/82%, all-8 81%/79%), while the abstract and text quote seed-averaged 76%/77%. The headline table does not show the headline number. Replace it with, or add, the seed-averaged row.
- **Figures.** Figure 1 (evidence types on one axis) is the best figure in the paper and carries the story. Its caption says "pilot splits", but its numbers differ from Table 1 because all conditions start from the mean row. Say so explicitly. Figure 2 (reading vs writing) is useful. Table 2 (the magnesium example) is helpful, and the paper honestly discloses how it was selected. Table 3 is hard to read: bracket ranges in five columns, and emission counts up to six digits next to percentages. Consider plotting the upper block on a log scale or collapsing it to a "breaks: yes/no" column with recall.
- **Body budget.** §5 (real data) and §3 (coverage) are efficient. §8 (LLMs) is a second paper in one page and is cramped: the calibration paragraph is hard to follow. §9 is a placeholder taking space. The Limitations section is honest and thorough but long, and parts of it are list-like.
- **Appendix.** 15 pages, 26 tables. Acceptable for ARR, but reviewers are not obliged to read it. Make sure every claim a reviewer would doubt has its key number in the body.

## Strongest objections (what reviewers will say)

1. **"Use" is synthetic parallel data, and the conclusion is unsurprising.** Each example is a Chinese sentence paired with an English translation, written by an LLM that knows the character. That is synthetic parallel data for the character in context, which also teaches the multi-character words it appears in. The finding "ten synthetic pairs beat a dictionary definition and approach real pairs" will strike many reviewers as expected (cf. MT-Patcher, synthetic-data MT). The stronger teacher reaching 95-101% sharpens this: the result tracks how much the teacher knows. The paper's counters are partial: no-dict examples still win, format and pinyin controls, and the FOCUS monolingual-use prior at 36-47%. The 20-22 point gap between examples and definitional sentences is the cleanest "use" effect, and the paper should lead with it as the isolating comparison. It should also say plainly that "use" means in-context bilingual evidence.

2. **The whole reading evaluation is LLM-judged, and the judges disagree on absolute levels.** Gemma accepts about twice as many sentences as Qwen. Qwen is both primary teacher and primary judge. Absolute effects are small: under Qwen the reference moves judged accuracy from 9% to 22%, and ten examples reach 19% (l.353-357). "Three quarters" is three quarters of a 13-point gain, with character-bootstrap CIs of ±17 points. The judges disagree in direction on the rewrite baseline. Without human labels, a skeptical reviewer will discount every share in the paper. The cross-teacher check (Gemma-4 examples outscore Qwen's own under the Qwen judge) defends against self-preference, which is good, but it does not calibrate accuracy.

3. **Practical value is modest and the motivating use case is not evaluated.** The motivation is that closed-vocabulary models are cheap and strong for low-resource languages (l.41-43). But the evaluation is Chinese↔English, where a byte-fallback 7B LLM already does better (47.3%, l.278-280). The Chinese→other-language effect is −0.4 to +1.6 chrF++ (l.282-283). Writing chrF gains are 0.0 to +0.8. The LLM-rewrite baseline, which needs no training, ties or beats the recipe under one judge. A reviewer will ask who should use this, and when.

4. **Confirmation weaknesses.** The pre-registered 80% bar was missed in both runs. The confirmation splits share 227 of 443 held-out characters (and their teacher examples) with the pilot. The form equivalence margin and dictionary-prior selection were not pre-registered. All of this is disclosed, which is to the authors' credit, but it lowers how much weight "pre-registered" can carry in the abstract.

5. **Generality.** Only Chinese characters in one MT family. The one alphabetic check (Chuvash) is mixed, and there the LLM cannot write usable examples, which shows the recipe depends on the teacher knowing the character. That is exactly the low-resource case the intro invokes (Cantonese: "examples cover fewer characters").

## Human evaluation: how much it matters

A great deal. It is the single largest acceptance risk after objection 1. Every reading number is an LLM judgment, the two judges differ by 2x in absolute acceptance, and one judge is also the teacher. A submitted paper with a visible `[PENDING]` section will be marked down by every reviewer, and an AC could treat it as incomplete. If the human study is done as planned (two native annotators, blind, stratified, primary test examples minus definitions) and confirms the ordering, it neutralizes objection 2 and adds about half a point. If it cannot be done in time, remove §9 entirely, say plainly in Limitations that no human evaluation was done, and lean on the cross-judge and cross-teacher agreement. Do not submit with the placeholder.

## Decision recommendation

**Overall assessment: 3.0 (ARR scale 1-5; "Findings" to borderline main), rising to 3.5 with a completed human evaluation and a rewritten abstract and Table 1.**
**Confidence: 4/5.** I checked the core numbers against results/ and read the full body. I did not rerun experiments.

**Main vs Findings:** As it stands, **Findings**. The experimental care (pre-registration, matched controls, two judges, two teachers, seeds, equivalence tests, honest deviations) is above the main-track median, and the form/meaning/use framing is a real conceptual hook. What keeps it from main: the central "use" result is open to the "it's just synthetic parallel data" reading, every reading number is LLM-judged with no human calibration, and the practical gains are small in absolute terms. With the human evaluation done and objection 1 confronted head-on in the intro, this is a credible main-track paper (3.5).

Soundness: 3.5. Excitement: 2.5-3. Reproducibility: 4 (code, SSOT macros, pre-registrations).

## The five changes that would most raise the score (priority order)

1. **Complete the human evaluation, or remove §9 and disclose (effort M, or S if removed).** Report human accuracy for mean row, dictionary prior, definitions, examples, and reference on the stratified sample, and the examples-minus-definitions test. Report judge-human agreement per judge, which also settles the Qwen/Gemma level disagreement and the names issue. This is the biggest single lever on soundness.

2. **Confront "use = synthetic parallel data" directly (effort S-M).** Add an intro paragraph and a §6.4 lead sentence that (a) state what "use" means operationally (in-context bilingual evidence), (b) make examples vs definitional sentences (same LLM, same input, same format, 20-22 pts apart) the headline isolating comparison, and (c) frame the teacher dependence (Qwen 76% → Gemma-4 95-101%) as a finding, not a caveat. Optional, M: add a form-as-training-pairs condition (component-description sentences through the same path) so all three kinds of evidence are matched on mechanism. That closes the "form got the weakest delivery" objection.

3. **Align the headline numbers and soften three claims (effort S).** Put seed-averaged shares, with character CIs, in Table 1, so the headline table shows the headline number. In the abstract and intro:
   - "about three quarters (CI roughly 60-94%)", without "pre-registered run" phrasing that implies confirmation;
   - "a definition recovers about half as an initialization and less as training pairs";
   - drop or demote "worth five to ten real pairs" to descriptive and say it comes from a separate run.

   Report absolute judged accuracy (9→19→22) next to shares at least once in the abstract or intro.

4. **Shorten the abstract and lighten §4/§6 prose (effort S-M).** Get the abstract to 170 words or fewer with one number per finding. Add a one-panel schematic of the protocol (held-out characters, swap vs train, read and write, share of reference gain) to replace the dense §4 definitions. Move most in-text CIs in §6.3-6.4 into Figure 1 and Table 6. Simplify Table 3's upper block (log-scale emissions or a "breaks" column).

5. **Sharpen the practical positioning (effort S-M).** State plainly when the recipe is the right tool versus an LLM rewrite (names) or a byte-fallback LLM (quality into English). Either report a Chinese→low-resource-language result that matters, or narrow the motivation sentence (l.40-43) so it does not promise what §5 shows only marginally (−0.4 to +1.6 chrF++). Give §8 a little more room by trimming the calibration paragraph to its conclusion, and present the LLM over-production result as the general lesson ("evaluate new tokens in generation"), which is the paper's most portable message.
