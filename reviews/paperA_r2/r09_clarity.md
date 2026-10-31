# ARR Review: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer persona: senior reviewer focused on clarity and presentation (r09)

Note on how I read it: no PDF renderer was available, so I read `latex/main.tex` and every `\input` table with all macros from `latex/macros.tex` expanded. I checked that `latex/main.pdf` is byte-identical to the submitted `paperA.pdf`. The page placements below come from `main.aux`: the body ends on about page 7 of 14, Table 1 and Table 2 are on page 4, Table 3 on page 5, and Table 4 on page 6.

---

## Paper summary

Closed-vocabulary MT models do not cover much of the CJK block. NLLB-200 has tokens for 3,719 of 27,584 CJK characters, and the paper reports that 32% of the pooled WMT20/21 + FLORES+ Chinese test sentences contain at least one character that NLLB maps to `<unk>`. The paper then compares source-side remedies on NLLB-600M/3.3B, with opus-mt and M2M-100 in the appendix:
- LoRA alone;
- pinyin substitution;
- sub-character decomposition, with or without component embeddings;
- vocabulary extension: one new embedding row per missing character, trained on WMT19 pairs mined for those characters, with the base model frozen or with LoRA.

The paper scores names and ordinary words separately, because names can be transliterated and words must be translated. It uses three automatic measures: pinyin-matched name targets, CC-CEDICT content-word targets, and two LLM judges (Qwen2.5-32B and Gemma-2-27B).

Main findings:
- New embeddings recover both names and words; pinyin recovers only names; LoRA without new rows does nothing.
- The frozen variant leaves unaffected outputs byte-identical.
- In five settings, character structure never beats a plain embedding. The five are: radical-based initialization, component embeddings, ridge-predicted embeddings for characters with no data, few-shot, and whole-input decomposition.
- For characters with no data, structure-based initializations are claimed to be equivalent to the mean within ±3 judge points.
- Qwen2.5-7B, which has byte fallback and so no gap, beats every remedy, including on WMT24++.
- A benchmark of 1,989 affected sentences is released.
- A human evaluation is announced but not done (red PENDING box, §7).

## Strengths

1. **The problem is real, and the paper shows its scale well.** "32% of sentences contain a character NLLB cannot read, yet these are only 3.2% of characters in those sentences" is a strong framing. It explains at once why sentence-level metrics hardly move (ΔCOMET +0.009) while targeted metrics move a lot (content words 49% → 71%). The examples in Appendix Table 10 make the case vividly: 鹏, 薛, 淀 (as in 海淀 Haidian), 涛 and 畅 are everyday characters, not obscure ones.
2. **The names-vs-words split is the paper's best idea, and it pays off.** It turns a muddy "pinyin sort of helps" result into a clean dissociation (Table 1: pinyin+LoRA names 54% vs. new-emb+LoRA 53%; words 46% vs. 71%). The two judges reproduce the same split on name-only vs. other sentences. A reader leaves with a mechanism, not just a leaderboard.
3. **The null result on structure is bounded rather than asserted.** It uses a character-clustered bootstrap (and reports the factor by which clustering inflates the SE), an explicit equivalence margin, MDEs, and a shuffled-pinyin control. The probing appendix uses a shuffled-label erasure control that turns a would-be positive claim into "inconclusive". This is unusually careful work.
4. **Honest about the ceiling.** The byte-fallback LLM is in the main table and the conclusion says plainly that replacing the model is the stronger fix. The paper also checks contamination with WMT24++ and checks self-preference with a judge from a different model family.
5. **Deployment framing.** The frozen fix changes no existing weight and leaves every unaffected output byte-identical. That is a clear, practically useful property, stated with its cost (24M params, 4.0% of NLLB-600M).
6. **Reproducibility.** The judge prompt is given verbatim, the Holm families are spelled out (Table 14), the hyperparameters are listed, and the benchmark will be released with license terms.

## Weaknesses (most serious first)

### W1. Several headline sentences say more than the paper's own tables show
This is the main presentation problem. Each item below is a sentence that a reader will quote, and each conflicts with a number elsewhere in the paper.

- **Abstract: "structure-based initializations are equivalent to the mean within 3 points."** Table 4 marks only 10 of the 12 structure cells as equivalent (†). The radical prior is *not* equivalent on NLLB-600M (+1.4 [−0.5, +3.4]) or on NLLB-1.3B (+0.9 [−3.0, +4.9]). The text says "17 of the 19", which the abstract rounds up to "all".
  - Edit: "...structure-based initializations never differ significantly from the mean, and 17 of 19 comparisons are equivalent to it within ±3 points."
- **Abstract / Intro / Conclusion: "never beat a plain character embedding"** and "its effect is bounded near zero." §6, "With one to five pairs", reports that 16 of 16 seed-averaged structure-vs-mean differences are positive, and 6 of 54 uncorrected tests are significant, all positive. A sign test on 16/16 gives p ≈ 3×10⁻⁵. The paper's own reading is "a benefit of a point or two at one or two pairs". That is a small positive effect, not "never". A clarity reviewer has to flag this because the snake metaphor in the title rests on "never".
  - Edit to the Conclusion: "...it never beats a plain embedding by more than a point or two, and only with one or two pairs per character."
- **Abstract: "fine-tuning without new embeddings changes nothing."** Table 2 shows LoRA alone on Traditional Mandarin, NLLB-600M, going from 10.6% to 13.8%, and the result is starred (significant). §5 also says LoRA "add[s] at most +3.2 points".
  - Edit: "...changes little (at most 3 points)."
- **§5, "roughly double the judged rate."** This holds for NLLB-600M (10.6 → 24.4; 9.5 → 18.2) but not for NLLB-3.3B (20.3 → 30.5; 15.3 → 25.1, i.e., 1.5–1.6×).
  - Edit: "raise the judged rate by 1.5–2.3×" or "by 10–14 points".
- **Contributions, bullet 2: "scored with targeted metrics, two LLM judges, and human labels."** There are no human labels (§7 is pending). The same issue appears in §4: "calibrate them against human labels (§7)".
- **Conclusion: "cheap and safe to deploy."** "Safe" here means only that unaffected sentences are unchanged. On affected sentences the fix can still hurt: 7 name targets are lost, and Table 10, example 1, translates 天意 as "genius".
  - Edit: "...cheap, and it cannot regress unaffected input."
- **§3: "recent WMT and FLORES+ test sets."** WMT20/21 are five or six years old.
  - Edit: drop "recent", or say "WMT20–21 and FLORES+".
- **Contributions: "a post-cutoff test set."** Only the Chinese side of WMT24++ postdates Qwen2.5, and the paper itself notes the English side was public. "Post-cutoff" is too strong.
  - Edit: "a test set whose Chinese side postdates Qwen2.5."

### W2. The ±3-point equivalence margin is never justified, and Table 4 lacks the context needed to read it
The structure null result (the "legs" in the title) rests on Table 4, and Table 4 cannot be read on its own:
- It gives the deltas but not the **baseline level**. §6, "As components for characters with no data", shows the mean-initialized held-out rate is only 11.9% (NLLB-3.3B) and 6.6% (NLLB-600M). On those bases, ±3 points is ±25–45% in relative terms. "Bounded near zero" (Conclusion) is not an honest gloss of a margin that large.
- It has no **ceiling or oracle row**: the judged rate when the held-out characters get their *trained* embeddings. Without it, a reader cannot tell whether 3 points is a tenth of the achievable gain or half of it. This one number would make the null result interpretable.
- It does not say **which judge** is used. From §6 I infer Qwen2.5-32B.
- It does not show the **splits** behind "19 comparisons across models and splits". The table has 15 cells, of which 12 are structure cells, so the reader cannot check "17 of 19".
- The stated **MDE** ("about 1.8 points") is hard to reconcile with CIs as wide as [−3.0, +4.9] in the same table. Say what MDE is computed for (median over cells? overall sentences only?).
- The margin itself needs a rationale: a pre-registered value, a fraction of the trained-embedding gain, or the seed SD. One sentence would do, plus a citation for TOST-style equivalence testing.

### W3. With the human evaluation absent, the claims rest on proxies, and the paper still talks as if it were present
How much this matters: **moderately to substantially**.
- The *relative* comparisons in §5 are corroborated by three independent proxies that agree in direction (targets, Qwen judge, Gemma judge), so I would believe them without humans.
- The two judges disagree **2× in absolute accept rate** and agree only at κ 0.40–0.52.
- The main judge belongs to the same family as the strongest system (Qwen2.5-32B judging Qwen2.5-7B).
- The equivalence claims in §6 depend on the *Qwen judge alone*, with a margin defined in that judge's points. If the judge is noisy against humans, a ±3-point "equivalence" partly reflects judge noise.

So the human study is not decorative. It is what would let a reader interpret absolute rates, the size of Qwen's lead (+21 vs. +34.6 points depending on the judge), and the equivalence margin.

As submitted, the paper has a body section that is just a red box, plus two forward references to it (Contributions bullet 2; §4 "LLM judges"). For the ARR version, either finish it, or delete §7 and both references and add a Limitations sentence saying the judges are not validated against humans. An empty section in the body counts against the paper more than an honestly stated limitation would.

Concretely, §4 needs a short "judge validity" result even without the human study. For example: judge acceptance on name targets vs. exact-match name recovery, as a convergent-validity check you can already compute.

### W4. Terminology drifts, and one term ("held-out") means two different things
- **"Held-out"** is used for (a) the evaluation sentences ("held-out sentences that contain one", in the captions of Table 1 and Table 8; "held-out newstest") and (b) the 30% of characters whose training pairs are removed in the zero-data experiment (§6; Table 4 caption, "held-out characters"). A reader moving from Table 1 to Table 4 will wonder whether Table 1 is also a zero-data experiment.
  - Edit: use "test sentences" (or "affected test sentences") for (a), and keep "held-out characters" only for (b).
- **The phenomenon** goes by: "out-of-vocabulary characters" (title, Table 1 caption), "unknown characters", "missing characters", "characters NLLB cannot read", "`<unk>`-mapped characters", and "the gap". Pick one technical term (I suggest "unknown character": a character the tokenizer maps to `<unk>`), define it once in §3, and use it everywhere.
- **The no-data condition** goes by: "characters without data", "characters with no training data", "zero-data" (Table 14), "no data", and "unseen". Worse, "unseen" in Table 3 means something else: "names absent from that budget's training pairs". Rename that column "names, no pair" or similar.
- **The remedy** goes by: "vocabulary extension", "new embeddings", "the fix", "the frozen fix", "new embeddings only" (Table 8), and "new embeddings (frozen)" (Table 1). The same system has different row labels in Table 1 vs. Table 8: "decomposed input + LoRA" vs. "LoRA, unk. → radicals", and "component emb. + LoRA" vs. "LoRA, unk. → radicals + comp. emb.". Table 3 says "radical (structure)" while Table 4 says "radical (components)". Use one row vocabulary across every table.
- **"Byte-fallback"** (Abstract, §4, §5): Qwen2.5 uses byte-level BPE, which is not the same as SentencePiece byte fallback. Say "byte-level tokenizer" or define the term.
- **"Kangxi radical"** is used in §6 before it is defined in Appendix A. Move the one-clause definition to its first use.

### W5. The tables are not self-contained, and their conventions are inconsistent
- **Table 1.**
  - Precision is mixed: names and words are integer percentages, the judge column has one decimal, and ΔCOMET has three decimals; "0" in the untouched row vs. "0.000" elsewhere. Use one decimal for all percentages, or integers for all of them.
  - Significance stars appear only on judge and ΔCOMET, but §5 bases its argument on *names/words* contrasts with p-values ("+25.1 pt, p<0.001"). Either star names and words too, or say in the caption that those tests are in the text.
  - The caption does not say which judge is used.
  - The caption says "held-out sentences" (see W4).
  - It gives "1,914 sentences" for NLLB only, so the reader has to infer that the same 1,914 apply to both NLLB sizes. Say "(1,914, the same for both NLLB sizes, which share a vocabulary)".
- **Table 3.**
  - The 50 pairs/char columns duplicate Table 1 (the "mean" row is "new embeddings + LoRA"). Say so in the caption.
  - Stars appear on names but never on words in those columns. Were the words columns tested?
  - The "LoRA alone" row has stars that mean "differs from mean init". That is a different comparison from the other stars in the same column, and it should get its own symbol.
- **Table 4.** See W2: add the baseline level, the oracle row, and the judge, and show the name-only/other splits or drop "across splits".
- **Table 2.** Columns are named "untouched / LoRA / pinyin+L / emb. / emb.+L" while Table 1 uses full names, and the "--" cells are unexplained. Say "not run" in the caption. Also, WMT24++ appears only in the frozen setting.
- **Table 6 (remedies-app)** has an empty `\midrule` directly above `\bottomrule` (leftover from the deleted Qwen row). Delete it.
- **Table 9 (decomp)** mixes a LoRA column pair and a zero-shot column pair under one "Raw (COMET)" row. This makes the opus-mt/NLLB-600M vs. NLLB-3.3B/Qwen columns non-comparable, and nothing marks that. Split it, or bold the condition headers.
- Four floats are **never referenced** anywhere: Table 9 (`tab:decomp`), Table 10 (`tab:examples`), Table 13 (`tab:hyper`) and Figure 1 (`fig:erasure`). The label `app:probe` is also defined but unused. Every float should be referenced from the text, or deleted.
- The judge prompt sits under "Additional Tables" (Appendix B) but is cited as "prompt in Appendix B". Give it its own subsection, "B.x Judge prompt".
- The build log reports an overfull hbox of 17pt in `appendix_tables.tex` (the statistics table).

### W6. Body vs. appendix: the body has room, and some of it is used in the wrong place
The body ends on about page 7 of a long paper, so there is roughly a page to spare. I would move material as follows:
- **Promote** two examples from Table 10 into §3 or §5. Readers do not know that characters as common as 淀 (Haidian) and 薛 (Xue) are unknown to NLLB, and one example does more to motivate the paper than a paragraph. Also promote the count "279 name targets recovered only with new embeddings vs. 7 only without", which is a clean, intuitive headline.
- **Promote** a 2-line judge-agreement summary (from Table 5) into §4, since every judge-based claim depends on it.
- **Demote** "As the whole input" (§6) to the appendix, or shrink it to one sentence. The paper itself says it "shows only that decomposition is no substitute for characters", and this has been known since the from-scratch literature. The "radicals worse than both byte and random-index in 4 of 6 cells" claim rests on differences as small as 0.003 COMET. Do not state it as a finding.
- **Demote or shorten** "What trained embeddings encode" (§6). Cosine differences of 0.036 / 0.017 / 0.007 / 0.002 mean nothing to a reader without a scale; give the shuffled-control baseline value or a percentile. The closing line "Structure is partly present and not used" is an attractive slogan, but "not used" rests on an erasure test the appendix calls "inconclusive". Make the body sentence match the appendix: "...decodable, but we find no evidence that translation uses it."
- §5 is a run of 7 bold-lead paragraphs, each with 4–8 numbers in parentheses. In "The byte-fallback reference" I count 16 numbers in one paragraph. Cut the numbers already in Table 1 or Table 2 and cite the table instead; keep only the contrasts.

### W7. The story is coherent, but the title and framing put the weaker contribution first
The positive, practical finding is: add one embedding row per unknown character and train it frozen; pinyin works for names only. The negative finding is that structure does not help. The title, the idiom paragraph and the closing sentence all foreground the negative one.

That creates two problems:
- The positive remedy is standard vocabulary extension (Artetxe et al. 2020; Pfeiffer et al. 2021). Reviewers will discount it as "known".
- The negative result has a small positive exception at 1–2 pairs (W1).

The conclusion then ends by saying an LLM beats everything. A reader finishes unsure whether the take-home is "use new embeddings", "do not bother with radicals", or "switch to an LLM".

I recommend one sentence in the intro that states the audience and the decision rule, for example: "If you must keep a closed-vocabulary model (cost, latency, on-device), add one embedding per unknown character; do not add structure; if you can switch, a byte-level LLM is better." Then make sure the abstract's last two sentences mirror it.

Also, the benchmark contribution is under-described. The paper states its size and license only, and gives no per-model breakdown, no target counts per model in one place, and no format or splits.

### W8. Small precision problems in §3–§4
- "NLLB-200 has a token for 3,719 of the 27,584 CJK characters." Name the block (CJK Unified Ideographs + Extension A). More usefully, report coverage over a frequency-based list such as the 8,105-character *Table of General Standard Chinese Characters*. "3,719 of 27,584" sounds dramatic but is dominated by rare characters; coverage of the standard list is the number that motivates a practitioner.
- "after removing the 2 found in the WMT19 training data": 2 *sentences*. Say so.
- "None of the five LLM tokenizers we checked": name them, at least in a footnote.
- §4, Models: the paragraph is a sentence fragment, and "(NLLB-1.3B for characters without data)" is cryptic. Write: "For the zero-data experiments (§6) we add NLLB-1.3B."
- §4 should say plainly that the WMT24++ Chinese source is a human translation *from English*, i.e., translationese. That is relevant to its character distribution and to the contamination argument.
- "Self-preference does not explain this, since the Gemma judge rates Qwen even higher." Gemma rates *everything* about 2× higher, so the absolute rate is not the evidence. The relevant evidence is the *lead* (+34.6 under Gemma vs. +21.0 under Qwen on WMT24++). Phrase it that way.
- "Five uses" (§6 intro) vs. four in the Contributions bullet ("as a prior, as components, as predicted embeddings..., or as the whole input") vs. six subsections in §6 (prior, components, no-data predicted, no-data components, 1–5 pairs, whole input). Make the count match the subsection list.

## Concrete line-level edits

| Location | Current | Suggested |
|---|---|---|
| Abstract | "fine-tuning without new embeddings changes nothing" | "fine-tuning without new embeddings changes little" |
| Abstract | "structure-based initializations are equivalent to the mean within 3 points" | "structure-based initializations never differ significantly from the mean, and 17 of 19 comparisons are equivalent to it within ±3 judge points" |
| Abstract / Intro | "affects 32% of sentences in recent WMT and FLORES+ test sets" | "...in the WMT20–21 and FLORES+ Chinese test sets" |
| Intro, bullet 2 | "scored with targeted metrics, two LLM judges, and human labels" | drop "and human labels" unless §7 is done |
| Intro, bullet 2 | "a post-cutoff test set" | "a test set whose Chinese side postdates the byte-level baseline" |
| Intro, bullet 3 | "never beat a plain embedding ... bounded rather than merely non-significant" | "never beat a plain embedding by more than one or two points (only with one or two pairs), and for characters with no data the effect is bounded" |
| §3 | "(67 for MADLAD-400 \citealp{kudugunta...})" | "(67 for MADLAD-400; \citealp{kudugunta...})". As written it renders with no separator: "MADLAD-400 Kudugunta et al., 2023". |
| §3 | "after removing the 2 found" | "after removing the 2 sentences found" |
| §4 Models | "(NLLB-1.3B for characters without data)" | "NLLB-1.3B is added for the zero-data experiments (§6)." |
| §4 LLM judges | "and calibrate them against human labels (§7)" | delete, or keep only if §7 is completed |
| §5 Pinyin | "content words no better than LoRA alone (46%), +25.1 pt below the new embeddings" | "...25.1 points below the new embeddings". "+25.1 pt below" is a sign contradiction. |
| §5 Robust | "The new embeddings roughly double the judged rate" | "The new embeddings raise the judged rate by 10–14 points (1.5–2.3×)" |
| §5 Robust | "while LoRA alone and pinyin add at most +3.2 points" | "...at most 3.2 points" (drop the "+" before a magnitude) |
| §5 Cost | "It can therefore be added to a deployed model without regression testing on unaffected input." | Add "by construction:" before it. Byte-identity follows from identical input ids and masked output ids, and the 378-sentence check only confirms the implementation. |
| §5 Byte-fallback | "Self-preference does not explain this, since the Gemma judge rates Qwen even higher." | "Self-preference does not explain this: Qwen's lead over the best remedy is larger under the Gemma judge (+34.6 vs. +21.0 points on WMT24++)." |
| §6 intro | "in at least one of five uses" | match the actual subsection count (six) |
| §6 radical prior | "slightly worse on NLLB-600M (names −3.0 pt, p=0.004)" | also mention words (57% vs. 61%, starred in Table 3), or the text under-reports the table |
| §6 radical prior | "though pinyin initializations differ far more (-0.01)" | "(median cosine −0.01)". Use a math minus here, not a hyphen; this macro is the only value in the paper typeset with a hyphen. |
| §6 zero-data | "no upper confidence bound exceeds 4.9 points" | give the baseline: "...on a mean-initialized base of 11.9% (NLLB-3.3B)" |
| §6 encode | "Structure is partly present and not used." | "Radical identity is weakly decodable, but we find no evidence that translation uses it." |
| Conclusion | "The frozen fix is cheap and safe to deploy" | "The frozen fix is cheap and cannot regress unaffected input" |
| Conclusion | "the field's recurring answer" | "a recurring answer in prior work" |
| Conclusion | "its effect is bounded near zero" | "its effect is within ±3 judge points of the mean in 17 of 19 comparisons" |
| Table 1 caption | "on held-out sentences that contain one" | "on test sentences that contain one (1,914 for both NLLB sizes). Judge: Qwen2.5-32B-Instruct." |
| Table 3 | column "unseen" | "names w/o pairs" |
| Table 4 | — | add a "mean init (level)" row and a "trained embedding (oracle)" row; name the judge in the caption |
| Table 6 | `\midrule\bottomrule` | delete the `\midrule` |
| Appendix B | prompt under "Additional Tables" | own subsection "Judge prompt", referenced from §4 |
| App. A | Figure 1 never referenced | add "(Figure 1)" after "hurts about as much" |

## Questions

1. In Table 4, what is the judged rate when the held-out characters keep their *trained* embeddings (the oracle)? How large is ±3 points relative to the oracle-minus-mean gap?
2. What are the 19 comparisons and 6 Gemma comparisons behind "0 of 19 / 0 of 6"? Which 2 are not equivalent, and which splits are they in?
3. How is the MDE of 1.8 points computed, given CIs as wide as 7.9 points in Table 4?
4. In "With one to five pairs", the counts "0 of 8 comparisons significant" and "16 of 16 averages positive" have different denominators. What is being counted in each (two judges?), and why not report a sign test or a pooled estimate, given the uniform sign?
5. Was the ±3-point margin fixed before the zero-data runs were examined?
6. How much does the benchmark overlap between models? 1,989 sentences are affected for any model and 1,914 for NLLB. Will per-model target files be released?
7. What fraction of the 865 NLLB-unknown test characters are in the 8,105-character General Standard list, or among the 3,500 most common characters?
8. Name targets: does recovering "Xue" count when the output says "Xue Zhifeng" for 薛兆丰 (Table 10, example 2)? In other words, is the target the single syllable word or the full name? If it is the syllable, say so; it explains the high name rates.
9. Is the judge's accept decision correlated with exact-match name recovery on the same items? This would be a cheap convergent-validity check while the human study is pending.

## Missing references

Only references I am confident exist:
- Pfeiffer, Vulić, Gurevych, Ruder (2021). "UNKs Everywhere: Adapting Multilingual Language Models to New Scripts." EMNLP. This is the closest prior work on adding embeddings for tokens a pretrained model maps to UNK, including lexically informed initialization. It should be discussed in "Vocabulary extension".
- Wang, Karthikeyan, Mayhew, Roth (2020). "Extending Multilingual BERT to Low-Resource Languages." Findings of EMNLP. Vocabulary extension with new embedding rows.
- Rust, Pfeiffer, Vulić, Ruder, Gurevych (2021). "How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models." ACL. Tokenizer coverage as a cause of downstream gaps.
- Petrov, La Malfa, Torr, Bibi (2023). "Language Model Tokenizers Introduce Unfairness Between Languages." NeurIPS. Relevant to the byte-level vs. closed-vocabulary framing.
- Nikolov, Hu, Tan, Hahnloser (2018). "Character-level Chinese-English Translation through ASCII Encoding." WMT. Romanized/encoded Chinese input for MT, relevant to the pinyin and whole-input arms.
- Liu, Zhu, Neubig et al. (2017). "Learning Character-level Compositionality with Visual Features." ACL. Glyph features for rare characters, relevant to the glyph-predicted initialization.
- Hermjakob, May, Knight (2018). "Out-of-the-box Universal Romanization Tool uroman." ACL System Demonstrations. Romanization as a remedy for unknown scripts.
- Lakens (2017). "Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses." Social Psychological and Personality Science. For the TOST-style equivalence claims.

## Scores

- **Soundness: 3.5 / 5.** The experiments are careful and well-controlled: clustered bootstrap, shuffled controls, two judges, seeds, and a contamination check. Points off for the judge-only equivalence claims with an unjustified margin and no oracle, the abstract-level claims that the paper's own tables contradict (W1), and the missing human validation.
- **Excitement: 3 / 5.** The names/words dissociation and the bounded null result on structure are useful and will be cited. The positive remedy is standard vocabulary extension, and the conclusion concedes that a small byte-level LLM is better, which limits the practical upside.
- **Overall: 3 / 5 (Findings).** I would move to 3.5 with the fixes below.
- **Confidence: 4 / 5.**

## What would raise my Overall by one point

1. **Make every headline sentence true to the tables (W1).** Fix the abstract's "equivalent within 3 points", "changes nothing" and "never beat", plus "roughly double", "safe", "recent", "post-cutoff" and "human labels". This is pure editing and costs nothing.
2. **Make Table 4 self-contained and the margin defensible (W2).** Add the mean-init level, a trained-embedding oracle row, and the judge name. Show or drop the splits behind "17 of 19". Justify ±3 points relative to the oracle gain.
3. **Resolve §7.** Either complete the human evaluation and report judge-vs-human agreement, or remove the section and its two forward references and state the limitation. In either case, add a convergent-validity check between the judge and target matching.
4. **Unify terminology and table conventions (W4, W5).** "Test sentences" vs. "held-out characters"; one name per remedy across all tables; consistent precision; reference every float; delete the stray `\midrule`.
5. **Use the spare page (W6).** Two examples and the 279-vs-7 count go into the body; "As the whole input" goes to the appendix. Add one intro sentence that states the decision rule for practitioners (W7).
