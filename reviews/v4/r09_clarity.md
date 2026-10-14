# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: senior reviewer focused on clarity, structure and take-home message.

## Paper summary

NLLB-200 has embeddings for only 3,719 CJK characters. The paper shows that 32% of sentences in pooled WMT20/21 + FLORES+ contain at least one character NLLB maps to `<unk>`. It then compares remedies on pretrained closed-vocabulary MT models (mainly NLLB-600M/3.3B), scoring them with two dictionary/pinyin-based targets (name recovery and content-word gloss match) and a Qwen2.5-32B "judge". Adding one trained embedding per missing character works for both names and ordinary words, even with the rest of the model frozen. LoRA on the same data without new embeddings does not, and pinyin substitution recovers only names. A second strand argues that character structure (radical-based initialization, component embeddings, structure-predicted embeddings, whole-input decomposition) never beats a plain embedding. A third strand shows that, for characters with no training data, initializing from a ridge-mapped dictionary gloss plus the pinyin embedding raises judged accuracy, with the advantage fading after about two training pairs. A 1,989-sentence benchmark is released. The human evaluation (§8) is not done yet.

## Strengths

- **Clear practical message for the remedies part.** "Give the missing character its own row; LoRA alone cannot learn what `<unk>` means" is easy to remember and useful. The frozen-model result (Table 1, "new embeddings (frozen)") isolates the embedding from the fine-tuning neatly.
- **The names vs. ordinary words split is a good organizing idea.** Pinyin helps with transliteration but not translation, and this shows up clearly in Table 1 (names 54% vs. words 46%) and again in Table 4 (pinyin: names +, words −). The split also follows the Sennrich et al. (2016) distinction.
- **Honest controls in several places.** Examples: the shuffled-pinyin and shuffled-gloss controls (Tables 3, 4), the shuffled-label erasure control (App. A, Fig. 2), random-index and byte inputs as "no-information" baselines (Table 12), the post-cutoff WMT24++ check, and a Limitations paragraph that admits the 2:1 weight was chosen post hoc.
- **Problem sizing in §3 is concrete and convincing.** The coverage gap is given per model, and it notes that byte-fallback LLM tokenizers do not have the gap.
- **Releasing a benchmark** with per-model unknown-character annotations and name and word targets is a real contribution, if documented properly.
- **Generally careful statistics.** Paired bootstrap tests with Holm correction, with the families declared in Table 18, and three seeds plus three held-out splits for the main claims.

## Weaknesses (most serious first)

1. **The abstract, intro and conclusion claim more than the paper's own tables show.** Several universal claims are contradicted, or only weakly supported, by results in the paper:
   - *"Character structure ... never beat[s] a plain character embedding"* (abstract l.021–025; §6 l.282 "it does not in any"; Conclusion l.449 "it never helps"). §6 itself reports that "1 of 54 comparisons is significant" (l.315–316). Table 6 shows the radical prior significantly *above* the mean for NLLB-600M words at 2 pairs (14.3%∗ vs. 10.9%). More fundamentally, "not significantly different" is not "adds nothing". No equivalence test, CI on the difference, or minimum detectable effect is reported. Several non-significant structure differences point the *positive* way (Table 4: radical NLLB-600M words 9.2% vs. 7.2%; NLLB-1.3B 11.2% vs. 10.3%; strokes 11.3%). Component embeddings *do* help a lot over plain decomposition (Table 1: 33/58 vs. 18/45), so "adds nothing" only holds relative to a plain new embedding.
   - *"Fine-tuning alone does nothing"* (§5 header; intro bullet l.072–073). Table 2 shows LoRA alone significantly improving Traditional Mandarin NLLB-600M (10.6% → 13.8%∗), and the text concedes "+3.2". Say "barely helps" or "does not recover the missing characters".
   - *"improves judged accuracy on every held-out split of the NLLB models"* (abstract l.029–031). Table 5 shows NLLB-3.3B Traditional at +3.5, not significant, and the "words" column for NLLB-3.3B split 2 (+1.6) and NLLB-1.3B "names" (+4.2) are not significant either. "Every split" is true only for the uncorrected direction of the "all" column on Simplified splits.
   - *"keeps its advantage when only one or two training pairs exist"* (abstract l.031–033). On NLLB-3.3B the lead is +1.9 and non-significant at two pairs (§7 l.414–415; Table 6: 21.1% vs. 19.2%, no star).
   - *"trained embeddings encode a character's meaning and sound far more than its shape"* (abstract l.025–027). The three numbers (0.036/0.017/0.007) are cosines to *different kinds of reference vectors*: an embedded English gloss, an embedded pinyin string, and a mean of same-radical neighbours. They are not obviously on a common scale, so "far more" is a comparison of unlike quantities. A probe-style or normalized comparison would be needed for that wording.
   - *"Character structure, the field's recurring answer"* (abstract l.020–021; Conclusion l.446). The cited structure work is almost entirely from-scratch training, which the paper explicitly does not test (Limitations l.458–460). The rhetoric is stronger than the scope.

   Taken together, these make the take-home message read as stronger than the evidence. All of them are cheap to fix with wording, but a demanding reader will notice.

2. **The primary metric is under-specified and not validated, and §7 rests entirely on it.** The LLM judge (Qwen2.5-32B, P(yes) > 0.5, §4 l.188–201) is the only metric for the zero-data contribution (Table 4, Table 5, Table 6, Figure 1) and the "dictionary-free" confirmation of §5. However:
   - The **prompt shown in Appendix B is not this judge.** It is a *pairwise A/B adequacy/fluency* prompt (5-point scales, "Winner: [A/B/Equal]") taken "verbatim from `src/llm_eval_v2.py`". That appears to belong to the pairwise judgments in Table 13. The yes/no "marked words conveyed correctly" prompt that drives every judged-correct number in the paper is never shown. This is a reproducibility gap and a confusing error.
   - The judge is described as "strict in absolute terms" (l.199; Limitations l.469). Under it the untouched NLLB-3.3B gets 16.4% even though 49% of its content-word targets match. The paper never quantifies how strict it is or in which direction it errs. Calibration is deferred to the pending human study (§8).
   - Qwen2.5-32B judges Qwen2.5-7B outputs (Tables 1, 2). Same-family preference is a known concern and is not discussed. It matters for the "byte-fallback LLM still does better" conclusion.
   - Name-only subsets are small (143 sentences in Table 4). Figure 1's top row visibly zigzags (e.g., NLLB-3.3B mean: 8.4 → 4.9 → 10.5 → 10.5 → 7.0 → 15.4 → 13.3). It is not stated whether the few-shot runs use one seed.

   Because of this, the pending human evaluation is **not a nice-to-have**. It is what turns the §7 result from "a Qwen judge prefers X" into "X translates better". Without it I cannot raise Soundness above 3.

3. **Labels are reused for different things, which makes the tables hard to read on their own.**
   - In Tables 1, 3, 7, 8, "names" and "words" mean *dictionary/pinyin target recovery rates* (out of 753/1,080 targets). In Tables 4, 5 and Figure 1, the same column headers mean *judge-accepted rate on name-only sentences* and *on all other sentences* (143/663 sentences). A reader skimming Table 1 then Table 4 will compare incommensurable numbers. Use distinct headers, e.g., "name tgt. / word tgt." vs. "judge: name-only / judge: other".
   - "Held-out" means *test sentences* in Table 1 ("held-out sentences that contain one"), Table 9 and Table 11, and *held-out characters with training pairs removed* in §7, Table 4 and Table 6. It means yet a third thing (probe test characters) in App. A and Table 16. Reserve "held-out" for §7.
   - The main method has at least seven names: "vocabulary extension", "new embeddings", "new rows", "one new embedding per missing character", "the fix", "the frozen-model fix", "the main fix", "the coverage fix" (Table 9, Table 18). Pick one name and one abbreviation.
   - The judge metric is variously "judged accuracy" (abstract), "judged rate" (l.255), "judged-correct sentences" (l.226) and "sentences judged correct" (Table 2). Pick one.
   - "Name-only sentences" is defined in a parenthesis in §4 (l.197–198) and then used as a table column 2 pages later without reminder. "Mapped gloss" appears in the intro (l.084) four sections before its definition (§7 l.363–367). "Kangxi radical" is used in §6 (l.308, 329) but only explained in App. A (l.702–703). "IDF-weighted mean" (l.286) is not defined at all. "unseen" in Table 3 (names absent from the 5-pair budget) is a fourth notion of novelty.

4. **The story reads as two and a half papers, and the appendix still carries parts of an earlier one.** Remedies (§5) and zero-data initialization (§7) connect well through the names/meaning split. §6 (structure) is a negative-results paper built from a mix of setups:
   - The whole-input results use a *different* setup (newstest, 500/100/2,900 split, 1,000 LoRA pairs, 5 seeds, Table 17) that is never introduced in §4.
   - Appendix Tables 10, 13, 14 and 15 are **never referenced from the body**. Table 13 (pairwise Llama/Aya/Qwen judgments vs. SentencePiece/morphemes) and Table 14 (Zh→Ja) are not about OOV characters at all. Table 15 probes mBERT/XLM-R on Japanese/Korean characters, which has no connection to the MT question. "Morphemes" and "SentPiece" rows in Tables 10/12 are never explained.
   - Table 10 duplicates a subset of Table 12 and says "All sizes: Appendix Table 12" although it is itself in the appendix.
   - Table 9 restates Table 1 and Table 7 with *different row names* ("LoRA, unk. → radicals" vs. "decomposed input + LoRA"; an extra inference-only radicals row absent from Table 1).
   - Table 5 (zero-data robustness) is floated into Appendix A ("Probing and Erasure"), so it sits in the wrong section.

   Meanwhile §6 contains "Sound helps names, with little data" (l.341–351), which is not about structure and really sets up §7. **Suggested restructure:** §5 Remedies → §6 What should the new row start from? (structure / sound / meaning priors at 5 and 50 pairs, then zero data, then few pairs; i.e., merge Table 3 with §7) → §7 Why structure doesn't help (whole input, component embeddings, what embeddings learn, probe/erasure in brief). Then cut or label as "supplementary, different setup" Tables 13–15 and Figure 2.

   §6 also miscounts itself. It promises "five places" (l.282) but lists four uses plus an analysis. The abstract, intro bullet (l.077–080) and conclusion all list four.

5. **Several numbers in the prose appear in no table, and two counts do not match.**
   - §5 judge numbers on subsets: "31.8% vs. 30.7%", "26.1% vs. 19.0%", "+1.4", "−8.9∗" (l.240–243).
   - The seed SDs (l.247–249).
   - The raw (unmapped) gloss result: "+18.5" content words and "+3.8, p = 0.052" judge (l.370–373). This is confusingly the same magnitude as the *mapped* gloss "+3.8∗" at l.385, and the same p = 0.052 as the COMET result at l.396. Please double-check these and put them in a table.
   - The radical/pinyin init cosines (0.86 / −0.01, l.293–295).
   - The benchmark size: the abstract and §3 say 1,989 released sentences, but the affected set for NLLB is 1,914 (§3 l.138; Table 1 caption). The difference (union over models?) is never explained.
   - "Of its segments, 338 contain..." for WMT24++ is fine. But "None of the five LLM tokenizers we checked" (l.141–143) does not name them.

6. **Table and figure conventions vary.**
   - **Star meaning changes from table to table.** Table 1's caption attaches ∗ only to ΔCOMET, but stars also appear in the judge column, and the names/words columns carry *no* stars even though the text reports p-values for them (l.220, 235–237). Table 3 stars the *baseline* row ("LoRA alone ... 16%∗"), which is odd when ∗ means "differs from mean init". Table 5 uses "Holm p < 0.05 within run". Table 9 uses "within each metric". Unify these and state the direction (stars appear on both improvements and degradations, e.g., Table 1 pinyin input 11.9%∗).
   - **Percent vs. points.** Names/words are given as integer %, judge values as one-decimal %, and ΔCOMET as raw. The prose mixes "pt", "points", bare "+1.4", and stars inside running text ("−8.9∗", "+14.7∗points"). Table 5 mixes % and point differences in one row. Adopt one convention: "pp" for differences, % for rates, and no stars in prose (give p or "significant").
   - **Table 2:** "–" (not run) is not explained. The Qwen row ("42.6% (zero-shot)") is placed so that it is unclear which test set it refers to (WMT24++ only, per l.277). The column order differs from Table 1. The table is set in a very small font.
   - **Model order** flips between tables: 3.3B before 600M in Tables 1/3, 600M first in Tables 4/5/6.
   - **Table 9** caption says "Bold: best name recovery per model", but bolding is applied only to names, and NLLB-600M bolds 48% while pinyin+LoRA is 42%. That is fine, but the caption should also say the MetricX rows are *negated*. It does say so later, which is good.
   - **Figure 1:** the caption promises filled vs. hollow markers for significance, but they are not distinguishable at print size. The legend has only three series, while Table 6 has seven. The y-axes of the panels differ, which hides the fact that the name-only panels have far fewer sentences.
   - **Figure 2 / Tables 10, 12:** "Newstest" is undefined.

7. **The Qwen comparison and the contamination argument are thin.** WMT24++ (§5 l.270–278) is English-original WMT24 text translated into the other languages. Using it Zh→En means the "source" is translationese and the *reference* is the English WMT24 source, which was public in mid-2024, before Qwen2.5's release. "Released after Qwen2.5" is therefore true of the Chinese side only. The claim "test-set contamination does not explain its lead" is plausible but stated too confidently. Also, the Qwen ΔCOMET of +0.041 in Table 1 sits under the NLLB-3.3B columns. Against which untouched baseline is it computed?

8. **Citation and reference problems.**
   - M2M-100 is cited as "(NLLB Team et al., 2022)" (l.129). The correct source is Fan et al. (2021).
   - FLORES+ is cited to Goyal et al. (2022) (Flores-101). FLORES-200 is NLLB Team (2022), and FLORES+ is the OLDI-maintained successor.
   - Duplicated "arXiv:2502.12404. Preprint, arXiv:2502.12404." (Deutsch et al.) and the same duplication for MADLAD-400.
   - "chinese llama and alpaca" needs capitalization.
   - "Thompson (2026)" is the only support for MetricX-24 being "the strongest metric for Zh→En" (l.204–205). Cite WMT24 metrics shared-task results as well, and check the anonymity implications of this sentence.

9. **Benchmark documentation is too thin for a claimed contribution.** §3 gives two sentences on the benchmark. There is no statement of licence (WMT and FLORES+ terms differ), target-extraction quality (how many name targets are actually names; precision of "capitalized word that segments into pinyin syllables", which will also match ordinary English words like "Long", "Bin", "Fang", "Dan"), or how the content-word targets were validated. If the benchmark is a headline contribution, give it an appendix with target precision on a manual sample.

## Line-level edits

- l.001–034 (abstract, about 230 words): trim to about 170. Drop the list of four structure variants (keep "no structure-based variant beat a plain embedding"). Replace "never beat" with "did not significantly beat". Replace "on every held-out split" with "on all three Simplified-script splits of both NLLB models". Replace "keeps its advantage when only one or two training pairs exist" with "its advantage fades after about two training pairs". Add one number for the main remedy (e.g., content words 46% → 71%). At present the abstract has no result number apart from the gap and the benchmark size.
- l.005–006: "recent WMT and FLORES+ test sets": WMT20/21 are not recent in 2026. Say "WMT20–21 and FLORES+".
- l.052–058: the idiom paragraph is charming but takes up valuable first-page space before the contributions. Shorten it to one sentence, or move it after the bullet list.
- l.065–085: the contribution bullets are good. Add one numeric anchor to each.
- l.072–073: "fine-tuning alone does nothing" → "fine-tuning alone leaves them unrepaired".
- l.129: "M2M-100 (NLLB Team et al., 2022)" → "(Fan et al., 2021)".
- l.144–150: state why 1,989 ≠ 1,914.
- l.153–155: "M2M-100 1.2B, and MADLAD-400 3B; Qwen2.5-7B-Instruct": bad justified spacing (visible gaps). Rephrase or use `\mbox`.
- l.196: "P(yes) > 0.5": say which token probabilities, which prompt (show it), and temperature.
- l.199–201: "calibrate it against the human labels of §8": currently a forward reference to nothing. Remove it until §8 exists.
- l.212–213: "(16.4% → 16.1%; NLLB-600M 9.7% → 9.6%)" duplicates Table 1. Cut it.
- l.236: "+25.1 pt below" → "25.1 pp below" (a signed "+" with "below" is contradictory). Also check that "+25.1" at l.220 (vs. LoRA alone) and l.236 (vs. pinyin+LoRA) really are identical. Both baselines round to 46%, but identical deltas to one decimal deserve a check.
- l.243, 383–386: remove stars from running text.
- l.282: "five places" → "four".
- l.294–295: "(-0.01)" uses a hyphen, not a minus sign, and is ambiguous as written. Say "median cosine −0.01".
- l.337–340: "A linear probe can still recover the Kangxi radical" needs the accuracy and baseline here (about 17–20% vs. 5.6%). Otherwise "can still recover" oversells it.
- l.348: "With 50 pairs the initializations mostly converge" refers to Table 3. Say which ones do not (NLLB-3.3B pinyin names 60%∗).
- l.372–373: the "a gap we attribute to the content-word targets reading the same dictionary" argument is important. Put the raw-gloss row in Table 4.
- l.409–410: "Characters in deployment are rarely completely absent; they are rare." Nice line, keep it.
- l.425–429: the explanation of why few-shot runs score below §5 belongs in a footnote.
- l.446–451 (Conclusion): "is drawing legs on a snake ... it never helps beyond a plain embedding" → "did not help beyond a plain embedding in any setting we tested".
- l.455–457: "so the remaining gap is not representation alone": unclear. Do you mean model scale and pretraining data? Say so.
- App. B l.736–738: replace the pairwise prompt with the actual yes/no judge prompt (keep the pairwise one only if Table 13 stays). Remove the source-file path.
- Table 1 caption: "on held-out sentences that contain one" → "on test sentences containing at least one `<unk>`-mapped character". Add a significance marker for names and words, or state that they are tested in the text.
- Table 3 caption: define "mean" (mean-of-known-CJK initialization) and say that the "LoRA alone" row is a reference, not an initialization.
- Table 4: rename "names"/"words" to "name-only sent." / "other sent.". Explain why NLLB-1.3B has only "all".
- Table 11: closing quotes render as ”genius” (both right quotes). Underlining is not visible at print size, so consider bold.
- Table 18: "p-values (coverage) ... normal approximation" vs. "percentile bootstrap" for others. Explain why the two procedures differ.

## Questions for the authors

1. What is the exact prompt of the Qwen2.5-32B yes/no judge, and is the Appendix B prompt the one used for Table 13 only?
2. How strict is the judge? On a sample, what share of outputs where both dictionary targets are matched does it still reject, and why?
3. Are the few-shot curves (Figure 1 / Table 6) single-seed? The name-only series fluctuates by ±5 pp between adjacent budgets.
4. What is the precision of the name-target extractor? How often does a capitalized reference word that segments into pinyin syllables turn out not to be a transliterated name?
5. Why 1,989 released sentences vs. 1,914 affected for NLLB?
6. Can you report the equivalence margin (or a 95% CI on the difference) for the structure-vs-mean comparisons, so that "adds nothing" can be read as "at most X pp"?
7. For WMT24++, how do you rule out contamination through the English reference side (WMT24 English sources were public before Qwen2.5)?
8. Does the Qwen2.5-32B judge favour Qwen2.5-7B outputs? Would a different-family judge give similar Qwen-vs-NLLB gaps?
9. Why does Traditional-script NLLB-3.3B (Table 5) not benefit from the weighted prior while mapped gloss alone does (+4.3∗)?
10. What are Tables 13–15 for in this paper?

## Missing references

- Fan et al. (2021), "Beyond English-Centric Multilingual Machine Translation", JMLR. This is the correct citation for M2M-100.
- The NLLB Team (2022) paper for FLORES-200 is already in the bibliography and should be cited for FLORES+ together with (or instead of) Flores-101.
- For the WMT24++ contamination argument and the MetricX claim: Freitag et al. (2024), the WMT24 metrics shared-task findings.
- Optional: Gee et al. (2022), "Fast Vocabulary Transfer for Language Model Compression" (EMNLP Industry), on initializing new embeddings from decompositions of old tokens. It is closely related to the component-based initialization.

## Scores

- **Soundness: 3 / 5.** The core remedy finding is well supported, with seeds, frozen-model isolation and multiple models. The structure-null claims rest on non-significance without equivalence analysis. The zero-data result relies on a single, uncalibrated, partly undocumented LLM judge, and the human evaluation is pending.
- **Excitement: 3 / 5.** The finding is practical and well framed, but expected. Vocabulary extension with trained rows is standard. The structure-null result is useful for the community. The gloss-mapping initialization is a modest variant of known mapping-based initializations (WECHSEL/FOCUS/ZeTT-style).
- **Overall Assessment: 3 / 5 (Findings).** The clean remedy story would be enough for Findings. To reach the main conference it needs a validated judge (the human study), tighter claims, and a restructure that makes it one paper rather than three.
- **Reviewer Confidence: 4 / 5.**

## What would raise my Overall score by one point (prioritized)

1. **Finish the human evaluation**, and report judge–human agreement, the judge's error direction, and human-scored versions of the two headline contrasts: new embeddings vs. pinyin+LoRA on words, and weighted 2:1 vs. mean at zero data. This is the single most important item. If humans confirm the §7 ordering, the main weakness disappears.
2. **Bring every summary claim in line with the tables.** Replace "never", "nothing", "every" and "keeps its advantage" with the bounded statements the data support. Add equivalence bounds or difference CIs for the structure comparisons so that the negative result is a quantified null.
3. **Fix the judge documentation:** give the actual prompt, decoding, and how P(yes) is read off, and add a different-family judge (or at least a check on the Qwen outputs) for the Qwen comparison.
4. **Restructure** as in Weakness 4: merge Table 3 and §7 into one "initialization" section, slim §6 to the negative result, and remove or clearly label the off-topic appendix tables (10, 13–15, Fig. 2). Unify terminology, column headers and star/unit conventions across all tables.
5. **Document the benchmark:** target-extractor precision on a manual sample, licence, and how 1,989 relates to 1,914, with an appendix datasheet.
6. Run the few-shot curves with 3 seeds, or show CIs in Figure 1, so that the "fades after two pairs" claim is not read off single noisy runs.
