# Area Chair assessment (independent; mock ARR panel 2026-12-08c)

Paper: "Parts, Definitions, or Usage? What a Pretrained Translation Model Needs to Learn a Character It Cannot Read" (long, main track)
Sources read: latex/build/main.pdf (built 2026-12-08 18:16; PDF line numbers below), latex/main.tex, latex/macros.tex, latex/table_*.tex, notes/prereg_confirmation.md, notes/prereg_review_experiments.md, notes/prereg_followup_experiments.md, results/confirmation_decision.json, results/cluster_sensitivity.json. Earlier panels were not read.

## Summary of contribution

NLLB-200 maps 1,048 of the 3,500 tier-1 Chinese characters to `<unk>`, and these characters appear in 32% of standard test sentences. The paper adds one embedding row per unreadable character, freezes the rest of the model, and asks what should train a row when the character has no parallel data. Its method headline: ten LLM-written example pairs per character recover about three quarters of the gain from training on every real pair (77%/77% on the pre-registered confirmation splits, under two LLM judges). The analysis compares three kinds of evidence on the same frozen path:
- **Parts** (radical, components, glyph): null, with equivalence bounds.
- **Definitions** (CC-CEDICT): about half the gain as an initialization, and no more when used as training pairs.
- **Usage** (LLM examples): the gain survives removing the dictionary from the prompt, and it beats definitional sentences and a FOCUS-style monolingual prior. A second teacher reaches roughly 100%.

A writing (En->Zh) study shows that untrained priors flood the decoder output. Trained rows are safe, and usage rows are written most often. A transfer study in frozen decoder-only LLMs replicates the reading order but finds every trained row over-produced in generation, and two calibration fixes do not repair this.

My view: the controlled evidence comparison and the read/write asymmetry are the real contributions. The method on its own (train new rows on synthetic pairs, model frozen) is close to standard vocabulary extension plus LLM data augmentation. It will be judged as obvious unless the paper sells it as the practical output of the analysis.

## What works

- **Unusually careful experimental hygiene.** The paper pre-registers its decision rules, says honestly when those rules were missed (main.tex:121 "formally neither confirms"; Limitations main.tex:180), and labels descriptive analyses throughout. It runs two judges from different families (65/68 agree on significance), uses character-clustered bootstraps, and runs a contamination check (1 near-duplicate in 1,583 sentences). Reviewers in this area rarely see this much rigour.
- **Confounds are taken apart by pre-registered arms.** Section 6.4 (PDF 373-448) separates information from mechanism (mean start for all arms; dictionary removed from the prompt; definitions as pairs). It then adds sentence-format, pinyin-leak, teacher and monolingual-prior controls. The FOCUS-style arm (PDF 434-445) directly answers the "why not WECHSEL/FOCUS" objection.
- **The writing result is the most original finding.** An untrained prior that helps reading (dictionary prior: about 50% of the reading gain) floods generation at precision of at most 0.54%, while trained rows write at 80%+ precision (Table 4; PDF 459-504). The pre-registered prediction that trained definition rows would still break generation failed, and the paper says so (PDF 488-491). Figure 1 is clear.
- **The deployment angle is concrete.** The fix adds 1.5% parameters and leaves 378/378 unaffected outputs byte-identical (PDF 265-267). LoRA with `<unk>` kept does nothing (Table 1).
- **The numbers trace to source.** Every number is a macro. Spot checks of results/confirmation_decision.json against Table 2 per-cell values (e.g. Qwen nllb-3.3B_s3 synth10_prior 0.906, prior 0.635) are consistent.

## Concerns

### Major

**M1. The abstract and intro overstate what was pre-registered and confirmed.**
- The intro bullet says ten LLM examples recover about three quarters "across two pre-registered runs" (main.tex:60; PDF 077-081). The pilot pre-registered *twenty* examples as its primary arm. The ten-example arm was noticed after the fact (main.tex:121; notes/prereg_confirmation.md "Why"). Only the confirmation run pre-registered ten.
- The abstract reports "(77% and 77% in a pre-registered confirmation run)" (PDF 015-017; main.tex:49) without saying that the run fell short of its pre-registered bar (Qwen at least 80%). The decision was formally NOT CONFIRMED. A reader of the abstract will infer confirmation, then find the opposite at PDF 345-348. That reads as spin, even though the body is honest.
- Fix: "77% under both judges in a pre-registered run (below its 80% bar; 81%/79% pooled with the pilot, descriptive)".

**M2. "The trained row is safe to generate" is not tested on the recipe's row.**
- The abstract (PDF 018-020) and intro bullet 1 (main.tex:60) claim the recipe row is safe to generate. The recipe row starts from the dictionary prior, trains on ten pairs, and is trained Zh->En.
- Table 4 never tests that row.
  - The upper block's usage row is *20* examples from the prior start, trained into Chinese (notes/prereg_review_experiments.md A).
  - The lower block is ten examples from the *mean* start, trained on pairs "reversed to English->Chinese" (notes/prereg_followup_experiments.md e).
- So "the row" that writes safely is a different row, trained in the other direction. No experiment trains one row on both directions and evaluates both.
- Writing is also evaluated only on the pilot splits, and with a writable set restricted to the trained rows plus the test characters (PDF 476-480; Limitations PDF 636-638).
- Fix: either run the recipe row trained on both directions and evaluate reading and writing, or phrase the claim as "rows trained on LLM examples in the En->Zh direction write at real-data precision".

**M3. The page limit is exceeded, and placeholders remain.**
- The Conclusion runs three lines onto page 9 (PDF 602-604). This is a desk-reject risk.
- §10 Human Evaluation is a red `[PENDING]` placeholder in the body (PDF 580-586; main.tex:172). Filling it will need roughly a third of a column more.
- Appendix D has `[PENDING: annotator recruitment...]` and a pending code URL (main.tex:235).
- All reading claims rest on two LLM judges. The paper itself says the human evaluation "calibrates them" (Limitations PDF 617-619). Without it, a careful reviewer will discount the absolute and relative numbers. This is also the strongest lever on the outcome.

**M4. The method is novel only relative to its framing.**
- Training only new embedding rows with the transformer frozen is Artetxe et al. (2020).
- Using LLM-written data for an MT model's weak spots is MT-Patcher (Li et al. 2024).
- Few-shot usage-to-embedding is CoLLEGe, HiCE and BERTRAM. Definition embeddings are DefinitionEMB.
- The paper's distinguishing claims are three:
  1. One training path, varying only the evidence.
  2. Tokens a deployed MT model cannot read at all.
  3. Writing evaluation.

  The related work (main.tex:72) states this, but only in one sentence at the end.
- The reframe that leads with the method invites the "obvious recipe" review. The title still leads with the analysis, so the two framings are visibly in tension (title vs abstract sentence 3).
- Recommendation: put the analysis first, with the recipe as its practical output. Say explicitly that no learned generator (CoLLEGe-style) is needed, because plain gradient training of one row on ten examples already reaches about 77-100%. Consider one sentence on why a hypernetwork comparison is out of scope (encoder-decoder MT; no pretrained generator exists).
- Missing related work a reviewer may raise:
  - Zero-shot tokenizer transfer (Minixhofer et al. 2024) and OFA-style initialization.
  - Vocabulary extension for Chinese in LLMs (e.g. Chinese-LLaMA).
  - Dictionary-at-inference MT (e.g. Ghazvininejad et al. 2023 dictionary prompting; Zhong and Chiang 2020). These are the inference-time alternative to the "gloss input" rows in Table 1.

**M5. The causal story ("usage itself teaches the row") has a rival reading: teacher knowledge.**
- The evidence the paper itself provides points to the teacher's knowledge as the active ingredient:
  - Examples written without the dictionary do at least as well (85-90% vs 78-85%).
  - A stronger teacher does better (95-101%).
  - In Cantonese, where the LLM does not know the characters, usage does no better than the prior (PDF 562-579).
- On this reading, the LLM is distilling its own translation of the character into the row, delivered as parallel sentences. That is not quite "usage as an evidence type".
- The format controls (definitional sentences 58-63%, pinyin-forbidden 58-61%) help separate the two, but they are run with the same teacher. Also, the follow-up arms' coverage-matched usage-vs-definitional-sentence gap is not reported. Only definitional-vs-bare (4-6 points) is (PDF 425-427). Since the gap shrinks a lot after coverage matching for the definition comparisons, readers need the matched usage-vs-definitional-sentences number.
- Suggested framing: "an LLM's knowledge of the character, delivered as translated usage". Report the matched usage-vs-definitional-sentence contrast.

**M6. Non-monotonicity: ten examples beat twenty, and this is unexplained.**
- Twenty examples are worse than ten by 15 points on the confirmation splits under Qwen (62% vs 77%, Table 2). The pre-registered follow-up "left the gap unexplained" (PDF 354-358).
- A paper whose thesis is that usage teaches the row must address why more usage hurts. Possible causes:
  - Fixed epochs giving more steps per row (overfitting).
  - Lower quality of the second ten examples. Ruled out: the second ten alone score 78-82%.
  - Seed noise.
- I could not find training-seed replicates for the main usage arms. Only the structure few-shot grid uses 3 seeds. If ten vs twenty is within seed variance, say so with numbers. If not, the "five to ten real pairs" and "three quarters" estimates inherit that instability.

### Minor

- **m1. "Worth roughly five to ten real pairs" is inconsistent with the paper's own numbers, and descriptive.** Ten real pairs recover 63-76%, five recover 56-71% (descriptive, single seed, other characters, Qwen only; main.tex:121; PDF 348-353). Ten LLM examples recover 77% (confirmation) and 86% (pilot), which is at or above the ten-real-pair range. So the stated range undersells, or the two are not comparable; either way it needs a sentence. The abstract does not flag it as descriptive (PDF 017-018).
- **m2. "Sound" is listed among rows that flood the output.** The abstract says "Untrained rows built from parts, sound, or definitions flood the output (6 of 7...)" (PDF 030-033). The sound (pinyin) row is the seventh, and it is never emitted (Table 4; PDF 469). The intro bullet gets this right ("the last is never emitted", main.tex:63). Fix the abstract wording.
- **m3. Limitations contradicts §8.** Limitations says "a bias fit on LLM-written text did not stop usage rows from being over-produced ... and we did not try ordinary text" (main.tex:180; PDF 630-634). §8 reports a second pre-registered fix fit on Chinese Wikipedia sentences (main.tex:163; PDF 554-559). This is a stale sentence. The next sentence, "Its follow-up without pinyin covers fewer characters" (PDF 634-635), has a dangling "Its": it refers to the definitional-sentence arm, not the LLM. Move it next to the definition-arm sentence.
- **m4. Abstract antecedent mismatch.** "In a corpus of a hundred thousand pairs, 15% of these characters never occur" (PDF 006-008): "these" grammatically refers to the 1,048 tier-1 characters. §3 computes the 15% over test-set unreadable characters (main.tex:79).
- **m5. Abstract length.** About 260 words, against ACL's 200-word guidance, with about 20 numbers. "77% and 77%" looks like a typo. "Writing separates initialization from training" (PDF 030) is cryptic before the reader knows what writing means here. "Reading gain" and "matched reference" are undefined at first use.
- **m6. The recipe's initialization is unstated.** The headline 77% uses the dictionary-prior start (Table 2). The mean start with ten examples gives 85%/78% in Table 3, against 86%/82% from the prior start in the pilot (Table 2). The prior start therefore adds roughly nothing once usage is trained, which mirrors the LLM finding (PDF 529-530). Say this. It simplifies the recipe (no dictionary needed at all, consistent with the no-dictionary arm).
- **m7. "About all of the gain with a stronger teacher" rests on pilot splits only.** The abstract (PDF 027-029) and Conclusion (PDF 597-598) rely on Table 3, which uses the pilot splits. On those splits Qwen-teacher examples score about 8 points higher than on the confirmation splits (86 vs 77). The Gemma-4 number is not replicated on fresh splits. Soften it to "95-101% on the pilot splits".
- **m8. The cluster sensitivity is large.** Merging co-occurring characters moves interval endpoints by up to 15 points (PDF 229-231). "Changes no conclusion" needs a pointer to which CIs come closest to zero.
- **m9. Low absolute levels.** The reference moves judged accuracy from 9% to 22% (Qwen, confirmation; PDF 341-345), so "three quarters" means about 10 absolute points. That is disclosed in the body. Put one absolute number in the intro so that the shares are not read as large absolute gains.
- **m10. Table 5 problems.**
  - It mixes the four pre-registered Qwen reading cells with six writing cells that include descriptive Llama cells.
  - Its caption mentions "n/a = never emitted", but no n/a appears in the table.
  - The "definition start" there is the gloss, not the NLLB dictionary prior, so "as in NLLB" (PDF 528-529) is a loose analogy.
- **m11. CJK rendering and the text layer.** The idiom and the river/lake/sea characters (PDF 062-064, 108) come out blank in poppler, and pypdf extracts garbage code points (FandolSong is embedded, but with no usable ToUnicode). They may render in Acrobat, but check the ARR PDF in two viewers. The CJK text is not searchable or copyable. Consider Noto Serif CJK, which the preamble prefers if available.
- **m12. The motivating Cantonese case does not show the method working.** The intro motivates with Cantonese (PDF 055-057), but §9 shows usage helps no more than the prior, and the teacher covers only 14/27 characters. Either caveat this in the intro or drop Cantonese from the motivation.
- **m13. The generality check is negative and sits only in Limitations.** On Chuvash, "no row without data beats leaving the letter unknown" (PDF 609-613). The title and abstract are already scoped to Chinese, which is fine, but one clause in the abstract or conclusion scoping the claim would pre-empt a reviewer.
- **m14. Unsupported motivating claim.** "Closed-vocabulary models remain widely deployed because they are cheap and strong into low-resource languages" (PDF 048-050) needs a citation or a pointer to Appendix Table 16. Table 1 shows Qwen2.5-7B far ahead into English (47.3% vs 23.9%), so a reviewer will ask why not just use the LLM. Bring the low-resource argument forward.

### On the LLM section (§8): does it help or hurt?

**It helps a little and hurts more in its current size and placement.**
- **Help:** the reading order (usage far above definitions, 85% vs 15-17%) replicates in a different architecture. That supports generality of the analysis.
- **Hurt, reason 1: the setting is artificial.** The LLM can already read these characters, and its native path beats the new-token reference by 1.7-2.0x (PDF 531-532). So no practitioner would add these tokens.
- **Hurt, reason 2: writing fails for every trained row,** the real-data reference included (PDF 537-541). Both pre-registered calibration fixes fail to remove the over-production (PDF 548-561). Two failed fixes take two-thirds of a column and the abstract's closing sentence (PDF 036-040). The paper therefore ends its abstract on a negative side result, which weakens the main story.
- **Recommendation:** keep a 4-5 line "reading transfers; writing does not, even for real data" paragraph in the body and move calibration to the appendix. Drop calibration from the abstract and replace it with the scope or human-evaluation result. This also recovers about a third of a column toward fixing M3.

## Consistency check

| Claim (where stated) | Where supported | Verdict |
|---|---|---|
| 1,048/3,500 tier-1 unreadable; 32% of sentences affected (abstract 003-006) | §3 main.tex:79; PDF 160-166 | OK |
| 15% of "these characters" never occur in 100k pairs (abstract 006-008) | §3 PDF 172-176: 15% of *test-set unreadable* characters | Problem (antecedent; m4) |
| Ten LLM examples recover about 3/4; 77%/77% (abstract 012-017) | Table 2 confirmation; main.tex:121 | Numbers OK. Problem: the missed pre-registered 80% bar is not mentioned (M1) |
| "Across two pre-registered runs" (intro main.tex:60) | Pilot primary was 20 examples; ten was post hoc (main.tex:121) | Problem (M1) |
| Ten examples are worth about 5-10 real pairs (abstract 017-018; intro) | Descriptive single-seed run, PDF 348-353; 10 real = 63-76% vs 77-86% | Problem: undersells or not comparable; not flagged descriptive (m1) |
| Trained row is safe to generate (abstract 018-020; intro 082-083) | Table 4: rows trained En->Zh; 20-ex prior start, or 10-ex mean start | Problem: not the recipe row (M2) |
| Parts recover nothing measurable (abstract 022) | §6.1: 0/37 significant, 31/37 equivalent within ±3 (margin not pre-registered) | OK (descriptive status disclosed in body only) |
| Definition: about half as init; 39-46% as pairs; 58-63% as definitional sentences (abstract 023-026) | Tables 2, 3 | OK; "no more" for 58-63% is loose (it is numerically above 49-54%; no test) |
| No-dict examples do at least as well; second LLM 95-101% (abstract 026-029) | Table 3 (pilot splits only) | OK as stated; pilot-only (m7) |
| Untrained parts/sound/definition rows flood output, 6/7, precision at most 0.5% (abstract 030-033) | Table 4 upper; sound = never emitted | Problem: "sound" mislisted (m2) |
| Usage rows written most often, 11-18% vs 1-2% (abstract 033-035) | Table 4 lower (three usage arms pooled into the range) | OK |
| LLM: usage reads best; every trained row over-produced; bias reduces but does not remove (abstract 036-040) | Table 5; §8 PDF 523-561 | OK (Gemma-judge cell: def start + usage 90% > usage 85%, within CI) |
| Usage drives the gain, meeting the pre-registered criterion (intro 084-089; §6.4) | prereg B rule; Table 3 | OK |
| "We did not try ordinary text" (Limitations 630-634) | §8: Wikipedia-fit bias was tried | Problem (stale; m3) |
| Unaffected outputs byte-identical (§4, §5) | 378/378, input side only; Limitations caveat | OK |
| Conclusion: usage "all of it with a stronger teacher" | Table 3 pilot only | Soften (m7) |
| Conclusion: usage is written "at real-data precision" | Table 4 lower 84-90% vs 76-81% | OK |
| Human evaluation calibrates the judges (Limitations) | §10 PENDING | Problem (M3) |
| Page limit (8 pages of body) | Conclusion ends on p.9, line 604 | Problem (M3) |

## Predicted outcome and score

- **Predicted meta-review:** Findings, with some chance of main if the human evaluation lands cleanly and M1/M2 are fixed.
- **Overall assessment:** 3.0 (Findings) as submitted. 3.5 is reachable with the changes below.
- **AC confidence:** 3.5/5. I am confident on rigour and consistency; less so on how reviewers will weigh the novelty of a "train new rows on synthetic data" method.
- **Expected reviewer split:** one 3.5 (rigour, honesty, the writing finding), one 3.0 (incremental method; LLM judges only), one 2.5 (novelty vs vocabulary extension and CoLLEGe; ten-vs-twenty; the LLM section is negative).
- **If submitted with the PENDING section or a page-9 overflow:** a desk reject is possible.

## Top changes, ranked

1. **Complete the human evaluation and fit the 8 pages** (M3). Replace §10 with the usage-minus-definitions result under human labels and a judge-agreement number. Cut §8 calibration to the appendix to make room. Fix the page-9 overflow and remove every PENDING marker. Without this, the paper's central measurement rests only on LLM judges, and that is the first objection every reviewer will raise.
2. **Make the abstract and intro exactly match pre-registration status** (M1, m1, m2, m4, m7):
   - "pre-registered run, below its 80% bar".
   - Drop "across two pre-registered runs".
   - Mark the 5-10 real pairs claim as indicative, or restate it ("comparable to about ten real pairs, descriptive").
   - Remove "sound" from the flooding list.
   - Scope "about all of the gain" to the pilot splits.
   - Bring the abstract to about 200 words.
3. **Test the actual recipe row in both directions** (M2). Run one row trained on ten LLM examples in both directions and evaluate reading and writing, ideally on the confirmation splits. Otherwise rephrase the safety claim to the row that was tested. This is a cheap run and closes a claim a careful reviewer will catch.
4. **Address ten > twenty and seed variance** (M6). Add training-seed replicates (3 seeds) for synth10 and synth20 on a few cells, or a steps-matched twenty-example arm. Report whether the gap exceeds seed noise.
5. **Sharpen positioning and the causal framing** (M4, M5). Lead with the analysis and present the recipe as its output, or retitle to match the method headline; pick one. Add the matched usage-vs-definitional-sentences contrast. Frame the active ingredient as LLM knowledge delivered as translated usage. Add ZeTT/OFA, Chinese-LLaMA vocabulary extension, and dictionary-at-inference MT to Related Work with one line each on the difference. Fix the stale Limitations sentence (m3).
