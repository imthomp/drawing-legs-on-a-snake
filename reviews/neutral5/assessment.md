# ARR Review: "Drawing Legs on a Snake: Meaning, Not Structure, for Chinese Characters a Pretrained MT Model Cannot Read"

Track: Main conference, long paper. Area: MT and multilinguality.

## 1. Summary of claims

Closed-vocabulary MT models, NLLB-200 in particular, map many common Chinese characters to `<unk>`. NLLB lacks 1,048 of the 3,500 tier-1 characters, and 32% of pooled WMT20/21 and FLORES+ sentences contain at least one. The paper compares remedies for pretrained models, scoring names and ordinary words separately with dictionary/pinyin targets and two LLM judges. It makes four claims:

- (a) One new trainable embedding row per missing character fixes both names and words, even with the model frozen. Pinyin substitution fixes only names.
- (b) Character structure (radicals, components, glyphs, strokes, phonetic components) gives no robust benefit in any of four uses, and the paper bounds the effect.
- (c) For characters with no training data, the best initialization is the character's full dictionary entry, read by the model's own encoder, linearly mapped into embedding space, plus pinyin. It recovers about half (49–60%) of the full-training gain on two held-out splits fixed in advance, and it generalizes in a "forgetting" simulation to other models and languages.
- (d) A byte-fallback LLM (Qwen2.5-7B) beats every remedy into English but not into low-resource target languages.

The authors also release a 1,989-sentence benchmark.

## 2. Are the claims supported? Consistency checks

### Claim (a): new embeddings work, pinyin covers only names. Mostly supported.

- Table 1 (NLLB-3.3B): LoRA alone leaves names at 16% → 16% and words at 49% → 46%. New embeddings + LoRA reach 53% names and 71% words, and the judge goes from 16.4% to 26.9%. The frozen variant is close: 47% names, 72% words, 23.9% judge. Pinyin + LoRA gets 54% names but only 46% words, and on judged name-only sentences it ties the embeddings (31.8% vs. 30.7%). The pattern holds on NLLB-600M, opus-mt and M2M (Table 10), under Gemma (Table 5), on Traditional script and Cantonese (Table 2), and on post-cutoff WMT24++ (Table 2: 14.2% → 21.6%). The cross-checks I recomputed all match:
  - +25.1 pt over LoRA alone and over pinyin + LoRA. Both are at 46%, so the identical value is consistent.
  - 24M parameters is 4.0% of NLLB-600M (23,865 rows × 1024).
  - Gemma's lenience ratio is about 2× (31.9/16.4 = 1.95, 22.0/9.7 = 2.27, 78.2/47.3 = 1.65). "About 2.0" is fine as an average, but the ratio varies across systems.
- Caveat: absolute judged accuracy stays low. The best remedy gets 26.9% of affected sentences fully correct on the unknown words, against 47.3% for Qwen2.5-7B. The paper sensibly treats judges as comparative only. Even so, every headline in §5 and §7 rests on a Qwen-family judge (plus Gemma) with no human calibration yet.
- The content-word metric is inflated whenever a remedy puts the dictionary into the input; the paper notes this for gloss input. The 127 single-character targets (39% vs. 72%) are the cleanest evidence and deserve more prominence.

### Claim (b): structure shows no robust benefit. Supported within scope; framed too broadly.

- Table 7 / §7: 0 of 37 structure-vs-mean comparisons are significant, and 31 of 37 are inside a ±3-point equivalence margin. I counted 27 daggers in Table 7 plus 4 off-table cells, so 31 checks out if all 4 are equivalent. §6: the radical initialization is never better than the mean (Table 6). It is significantly worse on NLLB-600M at 5 pairs, on names (−3 pt, 34% vs. 37%) and on words (57% vs. 61%, also starred). The text mentions only the names drop.
- **The equivalence margin is not tight.** ±3 points is a large relative margin against mean baselines of 6.6–11.9% (25–45% relative). The text concedes "the meaning effects are about as large as the equivalence margin." A margin that would also classify part of the positive result as "equivalent" is weak evidence of absence.
- In the few-pair setting, "all 16 averages are positive, so structure may add a point or two at one or two pairs." That is an honest disclosure, but it softens "no robust benefit." The three-seed averages behind it are not tabulated.
- **Scope overclaim.** The Conclusion says: "Character structure, the field's recurring answer, is drawing legs on a snake: it shows no robust benefit over a plain embedding." The evidence covers only (i) pretrained closed-vocabulary models, (ii) structure used as an embedding prior or component input for OOV characters, and (iii) about 250 held-out characters. The prior work being rebutted (Zhang & Komachi 2018; Han et al. 2021; Wang et al. 2022) trained from scratch, which Limitations acknowledges. The title, idiom framing and conclusion read as a general verdict on the field's approach. The conclusion sentence should carry its own scope qualifier.

### Claim (c): dictionary-meaning prior for zero-data characters. Supported, with reporting gaps.

- Split 1 numbers are internally consistent. In Table 3, full entry + encoder + pinyin gives 22.1% vs. 11.9% (mean) and 23.0% (all pairs) on NLLB-3.3B, which is 92% recovery. On NLLB-600M it gives 13.3% vs. 6.6% and 15.5%, which is 75%. The +3.0 → +7.3, +2.5 → +5.2 and +4.1 → +6.3 deltas all match Table 3.
- The authors handle selection well. They chose among 13 variants on split 1, then report 49–60% on two splits fixed in advance and say they stand by that number. They also report a pre-registered variant that failed (Appendix C). This is good practice.
- **The confirmatory numbers behind the abstract's headline are not tabulated.** The abstract says the prior "adds 3.9–5.9 points of judged accuracy on two held-out splits fixed in advance." The body gives only NLLB-3.3B (+4.4 and +5.9). The 3.9 (presumably NLLB-600M) appears nowhere in the paper. Table 8 shows splits 2 and 3 only for the static gloss + pinyin ("weighted 2:1") prior, not for the recommended encoder-read prior. The 49%/60%/54% recovery figures and the Gemma 39–60% are also untabulated. The result the paper "stands by" should have its own table.
- **Abstract vs. Table 4 mismatch.** The abstract says "the same prior closes 27%–56% of the gap … in Chinese and Japanese." Two problems:
  - "Same prior" in the abstract means encoder-read entry plus pinyin. Table 4's "gloss, encoder" column and its caption ("gap closed by the encoder gloss") do not mention pinyin, and pinyin is a separate column. Either the column includes pinyin and the caption should say so, or the abstract describes a different prior than the one measured.
  - The 27–56% range omits MADLAD-400. There the encoder prior closes 14% (Table 4), and the best prior (static) closes 24%, still below the stated floor. The clause "though on MADLAD-400 a simpler static encoding works better" hides that the range does not cover MADLAD at all. Suggested wording: "14–56% (24–56% with the better of the two encodings)."
- **The "helps across three languages and model families" claim (Conclusion) is weaker than stated.** Real zero-data characters are tested only on NLLB. On opus-mt, M2M and MADLAD, "no comparison there is significant" (Table 8: n = 57, 158 and 19 sentences). Japanese and German are tested only on NLLB-600M, and only by simulation. Cross-family evidence is simulated on M2M and MADLAD, and on MADLAD the recommended encoder prior is the weaker option.
- **Inference overreach on the FOCUS-style prior.** The paper writes: "A FOCUS-style prior … helps less (NLLB-3.3B +2.5\*, NLLB-600M +1.2 points overall), so the map into the embedding space, not only the gloss, carries the gain." The correct comparison is against the static mapped first gloss, which uses the same gloss. That is +3.0 vs. +2.5 on NLLB-3.3B and +2.5 vs. +1.2 on NLLB-600M, with no test of the difference. The conclusion does not follow.
- Minor count ambiguity: "only 0.2% of the test-set unknown characters have none" (mined pairs). Yet 861 of 865 unknown characters "have mined pairs," which leaves 4/865 = 0.46% without. Presumably some have 1–4 occurrences. Clarify the denominators.

### Claim (d): Qwen wins into English but not into low-resource targets. Partly supported; framing misleading.

- The Qwen lead into English is solid: 47.3% vs. 26.9% (Qwen judge), 78.2% vs. 47.3% (Gemma), and +21.0 on WMT24++. Qwen2.5-1.5B already beats every remedy (31.1%). This substantially weakens the practical case. The authors argue throughput (2.1× Qwen2.5-1.5B) and language coverage.
- The abstract says Qwen does not win into low-resource languages, "where the fix, trained only on Chinese–English pairs, carries over unchanged." But in Table 11 the fix changes chrF++ by −0.4 to +1.6, and only 2 of 10 cells are significant. The fix "carries over" only in the sense that it does not break anything. The NLLB-over-Qwen advantage into Amharic, Zulu and so on exists for the untouched NLLB as well, so it is not evidence for the remedy. NLLB-3.3B also beats Qwen-7B into French (48.5/49.7 vs. 47.6), so the effect is "Qwen2.5-7B is weak out of English," not something specific to low-resource languages. Suggested rewording: "the fixed NLLB keeps NLLB's advantage over the LLM into non-English targets, and the Chinese–English-trained rows do not hurt (and slightly help) there."
- Only whole-sentence chrF++ is used for non-English targets, with no word-level or judge evaluation, so the claim cannot be checked at the word level where the fix operates.

### Other cross-checks

- **Table 3 label mismatch.** The Table 3 row "predicted from components" (NLLB-600M 8.1% = +1.5, NLLB-1.3B 11.0% = +0.7, NLLB-3.3B 12.8% = +0.9) matches Table 7's "known chars: components" row (+1.5/+0.7/+0.9). It does not match Table 7's "predicted: components" row (+0.5/+0.4/−0.1). Table 9's "pred. structure" matches the latter. One name is used for two different priors; rename the Table 3 row.
- Terminology for the pinyin-combined priors is inconsistent:
  - "static gloss + pinyin" (text)
  - "weighted 2:1" (Table 8, Table 9, Figure 1)
  - "mapped gloss + pinyin" (Table 9, a different row: 17.2% vs. 17.9%)
  - "per character" (Table 9, never defined in the main text)
  - "full entry, encoder + pinyin" (Table 3)

  Readers cannot easily tell which one is recommended or which one Table 8 robustness covers.
- Four quantities match exactly:
  - Qwen2.5-7B under the Qwen judge: 47.3% (Table 1).
  - Best remedy under the Gemma judge: 47.3% (Table 5).
  - Mean initialization on NLLB-3.3B: 11.9% in the zero-data table.
  - The text's "Mapped gloss … +3.8\* on the rest" (Table 3: 16.4 − 12.7 = 3.7) and "pinyin lowers the rest (−4.5\*)" (Table 3: 8.1 − 12.7 = −4.6). These are presumably rounding differences.

  None of these is an error, but the 47.3/47.3 coincidence invites confusion in the "Qwen 78.2% against 47.3% for the best remedy" sentence.
- The Table 13 caption says "Bold: best name recovery per model," and the bold is present. Table 13 largely duplicates Tables 1 and 10.
- The byte-identical-output check ("all 378 unaffected outputs are byte-identical") holds by construction when existing weights are frozen and only `<unk>` spans are rerouted. It is a sanity check, not evidence.

## 3. Strengths

1. **A clear, real, well-quantified problem.** One third of test sentences carry an NLLB `<unk>` character, and 1,048 of the 3,500 most common characters are missing. Few people know this about a widely deployed model, and the coverage numbers for M2M, opus-mt and MADLAD give useful context.
2. **The name vs. content-word split is well motivated** (following Sennrich et al.) and changes the conclusions: pinyin looks as good as embeddings on names and fails on words. The paper shows this with a targeted metric and two judges.
3. **Unusually careful statistics and controls:**
   - Holm correction within declared families (Table 19).
   - Character-clustered bootstrap for per-character interventions.
   - Equivalence testing instead of reading non-significance as absence.
   - Shuffled-gloss and shuffled-pinyin controls.
   - A shuffled-label erasure control (Appendix A) that overturns what a naive probe/erasure would have suggested.
   - Three seeds.
   - Selection on split 1 with confirmation on two splits fixed in advance, plus disclosure that a pre-registered variant failed.
4. **The mapped dictionary-gloss prior is simple and practical.** It needs only a dictionary and a ridge map fit on known characters. It beats a FOCUS-style baseline and recovers about half the full-training gain on held-out characters.
5. **Breadth of robustness checks:** Traditional script, Cantonese, post-cutoff WMT24++, four MT models, second-judge agreement on 65 of 68 significance decisions, and the forgetting simulation with an upper bound (the original embedding). The German compound result, where structure helps when the parts are meaningful words, is a good positive control: the design can detect structure effects when they exist.
6. **A frank Limitations section,** including disclosure of the selection-inflated 92% figure.
7. A released benchmark with name and word targets.

## 4. Weaknesses (ranked by impact at review)

1. **No human validation of the primary metric (judge) yet, and the absolute judged rates are low and judge-dependent.** All §5 and §7 conclusions use LLM judges. The primary judge is from the same family as the strongest system (Qwen2.5-32B judging Qwen2.5-7B). The judges differ by about 2× in acceptance rate and agree at κ 0.40–0.52, which is moderate. Many §7 effects are 3–7 points on 806 sentences. Without human calibration, reviewers will doubt that a 3–5 point judged gain is a real translation improvement.
   *Fix:* complete the planned annotation. The human evaluation needs to show:
   - (i) inter-annotator κ of at least moderate level;
   - (ii) judge-vs-human agreement per system, especially no differential bias favoring Qwen output or embedding outputs;
   - (iii) the ranking untouched < pinyin + LoRA ≈ embeddings on names and embeddings > pinyin on words reproduced by humans;
   - (iv) on the 60 zero-data items, encoder-entry + pinyin > mean, with radical ≈ mean.

   The zero-data comparison at n = 60 will be badly underpowered for 4–6 point effects. Either enlarge it to 200 or more items, or frame it as judge calibration (per-item agreement) rather than a re-test of the effect.
2. **Practical significance is undercut by the byte-fallback LLM and by alternative models.** Qwen2.5-1.5B already beats every remedy. MADLAD-400 lacks only 42 tier-1 characters and 67 test characters, so a practitioner could switch models. The paper never reports MADLAD's own translation quality on the NLLB-affected sentences. The "deployed system that can't be replaced" use case is plausible but asserted, not demonstrated. The low-resource-target argument shows that NLLB beats Qwen-7B, not that the fix matters there (2/10 significant).
   *Fix:* report MADLAD-400 (and possibly NLLB with a byte-fallback tokenizer patch) on the affected sentences with the same judge. Reword the abstract's low-resource claim as described in §2(d). Add a word-level or judge evaluation for one or two non-English targets, for example French, where reference-based judging is easy.
3. **The headline zero-data confirmation result is not tabulated, and the abstract contains numbers not found in the body.** The "3.9" lower bound and the 49/60/54% recovery figures and their Gemma counterparts are untraceable. Table 8 covers a different prior. The abstract's "same prior closes 27–56%" does not match Table 4 (pinyin unclear; MADLAD 14% excluded).
   *Fix:* add a table, or extend Table 8, giving per split × model × judge the mean, the encoder-entry + pinyin delta, the all-pairs reference and the recovery share. Make the abstract's ranges cite exactly those cells.
4. **The negative structure claim is broader than the evidence, and its equivalence margin is loose.** A ±3-point margin against 6.6–11.9% baselines is about the size of the positive meaning effects. All 16 three-seed few-pair averages favor structure, and radical init significantly hurts NLLB-600M at 5 pairs. The rebutted prior work is from-scratch training.
   *Fix:* scope the conclusion and title rhetoric to pretrained OOV repair. Report the equivalence margin in relative terms, or use a tighter margin with pooled splits for more power. Tabulate the three-seed few-pair averages. Keep "no robust benefit" but drop "structure helps neither" as a blanket statement (contributions list and Conclusion).
5. **Density and terminology hurt readability, and the main text is at the page limit with no room for the human evaluation.** Section 7 has about 13 priors, several near-synonymous names ("weighted 2:1," "static gloss + pinyin," "mapped gloss + pinyin," "per character"), and many inline numbers per sentence. Table 3 mislabels a structure prior. Page 8 is full, and the human-evaluation section will need at least a third of a column plus a table.
   *Fix:* define each prior once in a small table with a single canonical name, and use those names everywhere. Move the FOCUS, variant, LLM-definition and stacked analyses to the appendix. Merge the Table 13 duplicates. Drop some parenthetical numbers from prose.
6. **The proxy targets are tied to the remedies.** The name metric requires exact pinyin-segmentable words, which pinyin input can copy straight through. The content-word metric reads CC-CEDICT, the same dictionary as the gloss priors. The paper notes this and switches to the judge for §7. However, Table 1 and §5 still lean on these metrics, and the "words 49% untouched" baseline is inflated by two-character words.
   *Fix:* make the 127 single-character content-word targets a column in Table 1, or the primary word metric.
7. **Mechanistic claims are thin.** "Training moves a new character's embedding toward … its own dictionary gloss" uses cosine differences of 0.036 vs. 0.007. These are tiny effects, and the paper does not interpret their magnitude. The FOCUS inference is unsupported (§2c).
   *Fix:* test the mapped-vs-FOCUS difference directly, or drop the causal sentence. Add context for what a 0.036 cosine shift means, for example a percentile against random rows.
8. **Generality beyond NLLB rests on simulation.** Real zero-data tests use only NLLB, and on the other three models nothing is significant. Forgetting replaces common characters, which differ from real rare gaps; the paper acknowledges this.
   *Fix:* pool the real held-out characters across opus-mt, M2M and MADLAD with a mixed model, or report effect-size CIs so readers can see the evidence is inconclusive, not negative.

## 5. ARR scores

- **Soundness: 3.5 / 5.** The experimental design and statistics are better than typical, with controls, equivalence tests, clustered bootstrap and confirmatory splits. But the central metric is an unvalidated same-family LLM judge with modest inter-judge agreement, several abstract numbers are not traceable to tables, and some claims (structure "helps neither," low-resource "carries over," cross-family generality) outrun the evidence.
- **Excitement: 3 / 5.** The coverage-gap finding and the dictionary prior are useful, and the careful negative result on structure will interest Chinese MT researchers. But the setting is narrow (NLLB-style closed vocabularies, Chinese source), and a 1.5B byte-fallback LLM beats every remedy, which limits impact.
- **Overall Assessment: 3 / 5 (Findings).** A solid, honest, carefully controlled empirical paper with a practical takeaway. Without the human evaluation, and with the practical motivation weakened by LLMs and by MADLAD's near-complete coverage, it sits at the Findings level. It could reach 3.5 (borderline main) if the human evaluation confirms the judge and the reporting gaps are closed.
- **Reviewer Confidence: 4 / 5.** I checked most numbers across abstract, text and tables and am familiar with vocabulary extension and Chinese MT. I did not see code or data.

**Venue judgement:** Findings in its current form. It is main-conference viable only if (1) the human evaluation validates the judge-based conclusions, including no self-preference toward Qwen output, (2) the abstract's ranges are traceable and accurately scoped, and (3) the practical-relevance argument is strengthened, at least by comparison against MADLAD-400 on the same sentences.

## 6. Three changes that would most raise the scores (priority order)

1. **Complete the human evaluation and use it to calibrate both judges per system.** Report Fleiss' κ, judge–human agreement per system (especially for Qwen2.5-7B output), and whether the human majority reproduces the main §5 orderings. Enlarge or reframe the 60-item zero-data portion, since it cannot detect 4–6 point effects. *Feasibility:* already planned; annotator time only. It is the single largest Soundness gain.
2. **Fix traceability and scoping, with no new experiments needed:**
   - a table of the confirmatory splits for the recommended prior (the source of 3.9–5.9 and 49–60%);
   - an accurate abstract range for the forgetting results (include MADLAD, state whether pinyin is in the encoder column);
   - a reworded low-resource claim;
   - a scoped structure conclusion;
   - Table 3 relabeled and one canonical prior name each;
   - the FOCUS inference removed or tested.
   *Feasibility:* writing plus existing results; a few hours.
3. **Strengthen the practical case:**
   - run MADLAD-400 3B (or another near-full-coverage closed-vocabulary model) on the 1,914 NLLB-affected sentences with the same judges;
   - add a word-level judge on one non-English target (for example French, using the existing outputs);
   - report the latency/memory comparison more fully, against the Qwen sizes that beat the fix.
   *Feasibility:* modest inference-only runs on existing outputs and models. No training needed.

## 7. Presentation problems

- **Page limit:** the main text fills exactly 8 pages with the human evaluation still a placeholder, so roughly 0.3–0.5 page must be cut. Good candidates: the "What it costs" and "When the fix is the right choice" detail, the FOCUS/variant/LLM-definition discussion, and the "Structure as components" paragraph in §7.
- **Terminology proliferation** for priors, as listed in §2: "weighted 2:1," "static gloss + pinyin," "mapped gloss + pinyin," "per character" (undefined in the main text), "full entry, encoder + pinyin," "stacked."
- **Table 3 / Table 7 naming mismatch:** "predicted from components" vs. "known chars: components" vs. "predicted: components."
- **Sentence density:** many sentences in §5 and §7 carry four to eight numbers each, for example the "Reading the whole entry" paragraph. Readers lose the thread. Put the numbers in tables and keep the deltas that carry the argument.
- **Garbled sentence in the contributions list:** "recovers about half of what training data would give on splits fixed in advance, confirmed and, by simulation, across languages and model families."
- **Appendix tables are referenced out of order** (Tables 5, 6, 12, 7, 8, 13, 9, 11 …), and Table 13 duplicates Tables 1 and 10. Consider merging.
- **Table 2 layout:** the Qwen2.5-7B row is awkwardly placed, and dashes for untested cells make the table look sparse. The WMT24++ rows use the frozen fix while the others use both variants; say so in the column header.
- **Table 4:** state whether "gloss, encoder" includes pinyin. "Sound: reading" for Japanese is ambiguous (on'yomi or kun'yomi?).
- **Figure 1:** small, with four panels and three priors. The radical prior stops at 5 pairs without a visual cue beyond the caption.
- **The idiom framing** (title, intro, conclusion) is memorable, but "the field's recurring answer is drawing legs on a snake" reads as a sweeping dismissal of from-scratch work the paper does not test. Tone it down or add a scope qualifier in the same sentence.
- **Anonymity/reproducibility placeholders:** the repository link is "[PENDING]." The judge prompt is cited "verbatim from src/llm_word_judge.py," which is fine, but make sure the anonymous link exists at submission.
- **Minor:** "Untouched models already score well on this metric (49% on NLLB-3.3B)." "Well" is odd for 49%; say "non-trivially." The Table 18 max-length entry shows 128, also stated in Appendix C; fine.
