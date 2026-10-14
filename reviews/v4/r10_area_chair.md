# R10: Area Chair pre-review assessment (paper_v4)

**Paper:** "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"
**Persona:** experienced ARR AC (MT / multilinguality), ~30-minute read, before seeing the reviews
**Status of human evaluation:** absent ([PENDING] in §8 and in Limitations). I assess the paper as it stands now.

---

## Summary

NLLB-200 has embeddings for only 3,719 CJK characters. The paper measures what this costs on WMT20/21 and FLORES+: 32% of sentences contain at least one character NLLB maps to `<unk>`, while M2M, opus-mt, MADLAD and mBART-50 have much smaller gaps. It then compares remedies on pretrained models, scoring each on two kinds of target: name targets (the unknown character is transliterated) and content-word targets (it must be translated). Remedies are LoRA alone, pinyin substitution, decomposition into components, component embeddings and new per-character embeddings. Both target types are checked automatically against pinyin and CC-CEDICT. A Qwen2.5-32B judge provides a dictionary-free check.

Findings:
1. New per-character embeddings help both names and content words, even with the model frozen. Pinyin helps names only, and LoRA with `<unk>` kept does nothing.
2. Character structure never beats a plain embedding. This was tested as an initialization prior, as component embeddings, as ridge-predicted embeddings and as whole-input replacement, and an embedding-delta analysis finds meaning > sound >> shape.
3. For characters with no training data, an initialization built from a CC-CEDICT gloss mapped into the embedding space plus the pinyin embedding (weighted 2:1) raises judged accuracy on NLLB, from roughly 12% to 18% on NLLB-3.3B. The advantage fades after about two training pairs.

The paper also releases a benchmark of 1,989 affected sentences. A byte-fallback LLM (Qwen2.5-7B, zero-shot) beats every remedy, including on post-cutoff WMT24++.

## Key strengths

1. **A careful negative result on character structure, tested several ways (the single strongest contribution).** The field keeps returning to radicals, components, strokes and Wubi/Cangjie. This paper tests structure in five distinct roles against matched plain-embedding controls. The controls are good: shuffled pinyin, shuffled mapped gloss, byte and random-index inputs, and shuffled-label erasure subspaces. Structure loses or ties everywhere. The embedding-delta analysis (what training wrote into each new row) gives a mechanistic reason. Negative results this well controlled are rare and useful, and the idiom framing makes the paper memorable.
2. **A useful diagnostic split.** Separating names (sound is enough) from content words (meaning is needed) explains the pattern: pinyin gets names but not words, and embeddings get both. The pinyin+LoRA control (same mined pairs, still fails on content words) rules out memorization neatly.
3. **Above-average evaluation hygiene.** The paper uses Holm-corrected paired bootstrap tests and three seeds, and it checks Traditional Mandarin, Cantonese and a post-cutoff test set (WMT24++) as a contamination control for the LLM comparison. It discloses that the 2:1 weight was chosen post hoc and confirms it on new splits. It also notices that the dictionary-based metric is circular for gloss initializations, and reports the judge for that reason.
4. **The gap measurement and benchmark.** A concrete, reusable artifact with per-model unknown-character annotations and name/word targets. This is the kind of thing that gets cited.

## Key weaknesses

1. **Practical relevance and novelty of the main remedy (most likely reason for low scores).** Adding embeddings for tokens a model cannot represent is standard vocabulary extension (Wang et al. 2019; Artetxe et al. 2020; Garcia et al. 2021). That it beats "LoRA with `<unk>` kept" is close to tautological: the paper itself says a model that sees `<unk>` cannot learn what it stands for. Calling "fine-tuning alone does nothing" a finding will read as a strawman. Meanwhile a zero-shot 7B byte-fallback LLM beats every remedy by a wide margin (47.3% vs. 26.9% judged; 42.6% vs. 21.6% on WMT24++). The gap is largely NLLB-specific (MADLAD 67 unknown characters, mBART-50 25). A reviewer will ask who needs this. The paper has an answer (cheap, deployed closed-vocabulary models such as NLLB-600M, plus the general lesson about structure), but it never argues it with cost, latency or deployment numbers.
2. **The evaluation's validity rests on an uncalibrated judge.** The automatic targets are heuristic (pinyin-segmentable capitalized words; CC-CEDICT glosses found in the reference). The paper itself shows the content-word metric is contaminated for gloss initializations: +18.5 points on the metric against +3.8 on the judge. So the whole zero-data section (§7) and the "every split" claim in the abstract rest on the LLM judge alone. That judge is described as "strict in absolute terms", gives very low absolute rates (6–27%), and has no reported agreement with humans. It is also a Qwen2.5-32B model judging a Qwen2.5-7B reference system, an obvious family-bias concern for the LLM comparison. The missing human evaluation therefore matters a lot. It is not an extra: it is what would validate the metric behind §7. Without it, expect at least one reviewer to give Soundness 2.5.
3. **The appendix does not match the paper. This is a correctness and reproducibility red flag.**
   - Appendix B gives as "the judge prompt" a *pairwise A/B adequacy/fluency* prompt. §4 describes a *pointwise* judge that sees marked unknown characters and is thresholded at P(yes) > 0.5. The prompt for the paper's main metric is not shown. A careful reviewer will spot this and question every judge number.
   - Several appendix tables come from an earlier scope and are not tied to the body's argument:
     - Table 13: pairwise Llama/Aya/Qwen judgments of SentencePiece vs. morphemes.
     - Table 14: Zh→Ja.
     - Table 15: mBERT/XLM-R radical probes with Japanese/Korean transfer.
     - Table 17: a 500/100/2,900 test/validation/pool split from the whole-input experiment, which the body never describes. Its "Max length" row is blank.
   - Table 9's caption mentions bold values that do not appear to be marked.

   Together these make the paper look assembled from several projects.
4. **"Never helps" is claimed from non-significance.** "Structure adds nothing" and "none of 45 comparisons differs" are absence-of-evidence claims, made on judged rates around 10% with roughly 800 sentences, so the minimum detectable effect is several points. The paper needs equivalence tests or CIs on the difference with a stated smallest effect of interest. The priors tested are also fairly weak: an IDF-weighted mean of characters sharing a component, and ridge regression from structure features. Reviewers from the sub-character camp will say the strongest form of structure (e.g., Saunders-style trained component models, or glyph encoders) was not given a fair chance in the pretrained setting. The Limitations section partly concedes this.
5. **Scope is narrower than the title and abstract suggest.**
   - Only source-side OOV is covered: new ids are masked from the output, so En→Zh generation of these characters is out of scope.
   - Only Zh→En is evaluated, apart from one whole-input Zh→Ja table.
   - The headline 32% gap and all of the zero-data evidence are NLLB-only.
   - Effect sizes on standard metrics are tiny (ΔCOMET +0.009 for the main fix; ≤ +0.006 and not significant for the zero-data initialization).
6. **Missing obvious baselines.**
   - Mapping an unknown character to its nearest known character by gloss (a discrete version of "mapped gloss") or to a known variant form. Many NLLB-unknown characters have known variants or near-synonyms, and this is trivial to deploy.
   - Full fine-tuning instead of LoRA on q/v only, at least for 600M.
   - A post-hoc pinyin-copy pipeline for names.
7. **Minor presentation issues.**
   - The benchmark is 1,989 sentences but the NLLB affected set is 1,914. Say explicitly that 1,989 is the union over models.
   - The NLLB-3.3B "keeps its advantage with one or two pairs" claim: +1.9 at two pairs is not significant.
   - Self-citation of Thompson (2026) for metric choice is fine under ARR rules if kept in the third person, but the single-author draft and the code path `src/llm_eval_v2.py` should be checked for anonymity.

## Likely reviewer disagreements

- **Value of the negative result.** A reviewer from a multilinguality or interpretability background will rate the structure result highly (thorough, well controlled, settles a recurring question). An MT-systems reviewer will say: "pretrained models never learned components, so of course structure does not help them; the result is expected and does not transfer to training from scratch, which is where prior work claimed gains." Expect Soundness 3.5 vs. Excitement 2.5 splits.
- **Is vocabulary extension a contribution?** Some will see the name/word decomposition and frozen-model result as a clean, actionable recipe. Others will call it a known technique applied to a known gap, with a tautological baseline.
- **The LLM comparison.** Some reviewers will read "Qwen-7B beats everything" as undermining the paper's motivation. Others will credit the candour and the WMT24++ contamination check. The same-family judge will come up.
- **Judge validity.** Reviewers will split on whether a dictionary-free LLM judge plus automatic targets is enough without human labels. This hinges on §8.
- **Coherence.** Some will like the breadth (gap, remedies, structure, zero-data). Others will see a five-paper sprawl compressed into eight pages, with dense tables and many claims each supported by a single comparison.

## Recommendation

**Findings** (in its current state, with the human evaluation absent).

**Predicted average Overall Assessment: 2.75** (likely spread 2.5–3.5).
- With the human evaluation done and the appendix fixed: about **3.0–3.25**. That is solidly Findings and could reach borderline Main if a reviewer champions the negative result.
- Main needs about 3.5+. That would require the practical case to be made explicitly and the structure null to be stated as an equivalence result.
- A reject (≤ 2.0) is possible if a reviewer catches the judge-prompt mismatch and decides the main metric is undocumented.

On coherence: the paper is coherent enough for one paper, but it should be **refocused, not split.** The backbone is the gap and benchmark, then remedies split by name vs. word, then the structure null, then zero-data initialization. The whole-input decomposition grid (Tables 10, 12, 13, 14) answers a different question: replacing *all* characters, on newstest, with 1,000 pairs, not OOV handling. It should shrink to one sentence and one table, or be removed. Table 15 (mBERT/XLM-R Japanese/Korean probes) is off-topic and should go. The probing/erasure appendix can stay as brief support for "trained embeddings carry little structure."

Title and abstract vs. delivery:
- The **title** promises "handling OOV characters in pretrained Chinese MT". What is delivered is source-side OOV in Zh→En, mostly on NLLB. That is acceptable but broad, and "Chinese MT" without "Zh→En/source-side" overstates it slightly.
- The **abstract's** first sentence generalizes from NLLB ("closed-vocabulary MT models cannot read many Chinese characters"), but other closed-vocabulary models have small gaps. The 32% figure is NLLB-only, and the abstract should say so.
- The abstract's zero-data claim ("improves judged accuracy on every held-out split... keeps its advantage with one or two pairs") is slightly stronger than Table 5 and Figure 1 support. NLLB-3.3B Traditional and NLLB-3.3B at two pairs are not significant.
- The abstract does not mention that a byte-fallback LLM beats every remedy. Reviewers will find this in §5 and may feel the framing withheld it. Put it in the abstract, framed as the honest upper bound.
- The structure claim ("adds nothing", "never beat") is delivered as non-significance, not equivalence.

## Prioritized changes (minimal set to move up one tier)

1. **Complete the human evaluation and use it to validate the judge.** Report human–judge agreement (accuracy/κ against the majority label) and the per-condition human rates for the key contrasts. These are: untouched vs. pinyin+LoRA vs. new embeddings on names and words, and mean vs. weighted vs. pinyin for zero-data. This is the single change that most improves Soundness, because §7 currently rests on the judge alone. Also re-score the Qwen-7B rows with a non-Qwen judge, or show the human labels agree, to remove the same-family objection.
2. **Make the appendix match the paper.**
   - Replace Appendix B with the actual pointwise marked-span judge prompt and decision rule.
   - Delete or relabel the stale tables: 13, 14 and 15, and the whole-input split in Table 17.
   - Fill the blank Table 17 cell, and fix the Table 9 "bold" caption.
   - Shrink the whole-input experiment to one table with a one-line motivation in §6.

   This is cheap and removes the most damaging "assembled from parts" impression.
3. **Reframe the contribution and the practical case honestly.**
   - Lead with the structure null and the name/word diagnosis, not with "fine-tuning alone does nothing." Present LoRA-with-`<unk>` as a sanity control rather than a finding.
   - Scope the abstract to NLLB ("NLLB-200 ... 32%") and to the source side, and mention the Qwen upper bound there.
   - Add one paragraph with numbers on why closed-vocabulary models still matter: parameters, latency or memory of NLLB-600M plus the frozen fix vs. a 7B LLM, and deployment examples.
4. **Turn "never helps" into a supported null.** Report CIs on the structure-minus-mean differences and an equivalence test (TOST) against a stated smallest effect of interest (e.g., ±3 judged points). Alternatively, rephrase as "no detectable benefit; we can exclude gains larger than X."
5. **Add one or two cheap baselines that reviewers will ask for.**
   - Nearest-known-character substitution: map each unknown character to the known character whose mapped gloss is closest, or to a known variant form. This is the discrete counterpart of the mapped-gloss initialization and very easy to deploy.
   - If compute allows, full fine-tuning on NLLB-600M.

   If substitution performs close to the new embeddings, the paper has to say so. If it does not, that strengthens the "needs its own embedding" claim.

Items 1–3 are what I would require to move from borderline Findings to solid Findings or borderline Main. Items 4–5 are what would let a championing reviewer push for Main.
