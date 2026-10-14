# Review R04: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"

Reviewer perspective: I work on LLM-based MT. I came in skeptical that closed-vocabulary encoder-decoder MT is still a research topic worth an ACL long paper, and I read the paper looking for whether it makes that case.

## Paper summary

NLLB-200 has embeddings for only 3,719 CJK characters and maps the rest to `<unk>`. The paper shows this affects 32% of Zh→En sentences in WMT20/21 and FLORES+ (§3), and it releases those sentences as a benchmark with name and content-word targets. The authors compare remedies on pretrained NLLB, opus-mt and M2M-100. Adding one trainable embedding per missing character, even with the rest of the model frozen, recovers both names and ordinary words. LoRA alone recovers neither, and pinyin substitution recovers only names (§5, Table 1). Sub-character structure (radical initialization, component embeddings, structure-predicted embeddings, whole-input decomposition) never beats a plain character embedding (§6). For characters with no training data, initializing from a ridge-mapped dictionary gloss plus the pinyin embedding raises LLM-judged accuracy over the mean initialization on the NLLB models (§7, Table 4). A zero-shot byte-fallback LLM, Qwen2.5-7B-Instruct, beats every remedy, including on WMT24++ (Tables 1–2).

## Strengths

- **The problem is real and clearly measured.** The finding that 32% of sentences contain a character NLLB cannot read, although such characters are only 3.2% of characters (§3), is a useful number for anyone who deploys NLLB for Chinese. The per-model coverage counts (NLLB 865, M2M 262, opus-mt 115, MADLAD 67, mBART 25) are informative.
- **The diagnostic design is clean.** Splitting targets into names (where sound is enough) and content words (where meaning is needed) separates the remedies in an interpretable way. "Pinyin gets names, not words" (Table 1, Table 3) is a crisp result. The LoRA-alone control on the same mined pairs is the right control, and it shows that the bottleneck is the representation, not the data.
- **The statistics are careful for this kind of paper.** The authors use paired bootstrap with Holm correction within declared families (Table 18), 3 seeds for the main remedies, 3 random held-out splits for the zero-data result (Table 5), and a shuffled-pinyin control and a shuffled-gloss control (Tables 3, 4). The erasure experiment uses a shuffled-label control subspace and honestly reports itself as inconclusive (Appendix A). The authors also disclose that the 2:1 weighting was chosen after seeing split 1 (Limitations), which I appreciate.
- **The negative result on structure is well supported** for the pretrained setting. There are five separate tests, and the analysis of what the embeddings learn (meaning 0.036 > sound 0.017 > shape 0.007, §6) supports a clear claim.
- **The paper reports the LLM comparison even though it is unflattering** (Table 1 last row, Table 2, Conclusion: "the remaining gap is not representation alone"). It also attempts a contamination control with WMT24++.

## Weaknesses (most serious first)

1. **The paper never argues why the closed-vocabulary setting matters, and its own results undercut it.** Qwen2.5-7B zero-shot gets 73% names / 83% content words / 47.3% judged / +0.041 COMET (Table 1). The best remedy gets 53% / 71% / 26.9% / +0.009. On WMT24++ the gap is 42.6% vs. 21.6% (Table 2). For characters with no training data, which is the setting §7 says is realistic, the best NLLB number is 17.9% judged (Table 4). The only motivation for studying NLLB is one clause in §1 ("closed-vocabulary models that are still widely deployed"). That clause has no citation, no usage evidence, and no latency, memory, cost or on-device analysis. The obvious defensible settings are never measured:
   - CPU or edge inference, where NLLB-600M is roughly 12x smaller than Qwen-7B;
   - throughput and cost per million characters;
   - NLLB's long tail of low-resource languages, which no 7B LLM covers well.

   The paper needs to make this case with numbers, or say plainly that it is a study of legacy systems. As written, the practical conclusion a reader takes away is "use an LLM."

2. **The LLM comparison is too thin to support any claim about LLMs vs. repaired NMT.** There is one LLM family, one size (7B), zero-shot only, and a single prompt (not shown). Missing comparisons:
   - **Size-matched byte-fallback models.** Qwen2.5-0.5B/1.5B/3B are the natural matches for NLLB-600M/1.3B/3.3B. Without them the reader cannot tell whether Qwen's lead comes from byte fallback (the paper's implied explanation) or from 2–10x more parameters and far more pretraining data. The Conclusion's "the remaining gap is not representation alone" is exactly the question a size-matched comparison would answer, and the paper leaves it as speculation.
   - **An MT-specialized LLM** (e.g., Tower) or a strong API model, to bound the gap from the other side.
   - **Qwen fine-tuned with LoRA on the same 163,651 mined pairs.** Every NLLB remedy gets this data and Qwen does not. If the claim is "remedies narrow the gap," the LLM should have the same budget.
   - **A hybrid or cascade baseline.** Route only the 32% of affected sentences (or only the `<unk>` spans) to an LLM, or have an LLM post-edit NLLB output. This is the deployment-realistic remedy for anyone who keeps NLLB for cost reasons. It is cheap to run and would directly test whether a new embedding is worth it.

3. **The headline metric is judged by a model from the same family as the reference LLM, and its prompt is not documented correctly.**
   - The judge is Qwen2.5-32B-Instruct (§4), and the strongest system is Qwen2.5-7B-Instruct. Self-preference and family bias in LLM judges is well documented. The 47.3% vs. 26.9% gap (Table 1) and the 42.6% vs. 21.6% gap on WMT24++ (Table 2) could be inflated. A judge from a different family (Llama, Gemma, or an API model) is needed, at least on a subset.
   - §4 describes a binary judge that sees the source with unknown characters marked and thresholds P(yes) > 0.5. But the "Judge prompt" in Appendix B is a different, pairwise A/B adequacy/fluency prompt, apparently the one for Table 13. The prompt behind every judged number in the body is therefore not in the paper.
   - The judge is "strict in absolute terms" (§4): Qwen gets 83% content words but only 47.3% judged. Its calibration is deferred to the pending human evaluation (§8). Without §8, the main dictionary-free evidence for §7 rests on an uncalibrated, same-family judge. The human evaluation as planned also covers only NLLB systems, not Qwen, so it would not validate the LLM comparison even once it is done.

4. **The WMT24++ contamination control is weaker than presented** (§5, Table 2). WMT24++ extends WMT24, whose English source documents were public in mid-2024, before or around Qwen2.5's release. Running Chinese as the source means the reference is the original English, which may have been seen. Chinese→English on a test set built English-first is also translationese input, which may favour fluent LLMs in particular. The claim "test-set contamination does not explain its lead" is probably still true given the size of the gap, but the paper should state the WMT24 timeline accurately. It should also report the string-level name/word metrics on WMT24++, not only the judge, and report Qwen on the Traditional/Cantonese sets broken down like Table 2's NLLB rows. Qwen's Cantonese and Traditional numbers are not reported at all.

5. **Generality: the paper is about one tokenizer quirk in one language family, and it does not test the generalization its framing implies.**
   - The coverage table in §3 shows the problem largely disappears in more recent closed-vocabulary models (MADLAD-400: 67 unknown characters; mBART-50: 25). The zero-data experiments could not be run on anything but NLLB (§7, Limitations). So the scope is effectively "NLLB's SentencePiece model on Han characters."
   - The natural generalization is to the other NLLB languages whose scripts are undercovered by a SentencePiece model without byte fallback, for example rare-script and low-resource languages, Japanese kanji, or Korean hanja. This is also the best argument for why the work matters, since those are the languages where LLMs are weak. It is not attempted. Even a coverage audit (which FLORES+ languages have nonzero `<unk>` rates under NLLB) would substantially broaden the contribution.
   - The method (new row + mapped-gloss init) applies to any `<unk>` tokenizer, but the gloss + pinyin prior depends on CC-CEDICT and a romanization. The paper should discuss what replaces these for languages without such resources.

6. **The gains rest heavily on in-domain memorization of mined pairs, and the deployment story for the main fix is unclear.** 84% of name targets and 94% of content-word targets occur in the mined WMT19 training pairs (§5, "What the gains rest on"). WMT19 is newswire, the same domain as WMT20/21. The pinyin-with-LoRA control shows that the representation is needed to use these pairs, but it does not show that the main fix generalizes outside the domain. The realistic no-data case (§7) yields much smaller absolute numbers (6.6% → 11.2% on NLLB-600M). The cost of the main fix is also unreported: compute, wall-clock time, and how a practitioner would mine up to 50 pairs per character for characters seen at test time. Both matter for the "cheaper than an LLM" argument the paper would need to make.

7. **Sentence-level quality barely moves.** ∆COMET for the main fix is +0.008 to +0.022 (Table 1, Table 9), and the zero-data initialization moves COMET by at most +0.006 (n.s., §7). The paper explains this as the repaired characters being a small share of each sentence, which is fair. But together with Weakness 1 it means the field-level impact is a small improvement in a model class that a zero-shot LLM already beats by about 4x on the same sentence metric.

8. **Some framing overclaims.**
   - The abstract says the frozen-model fix "handles both" names and words, but frozen names are 47% vs. 53% with LoRA and vs. 73% for Qwen.
   - "The field's recurring answer" (abstract, Conclusion) is a strong claim about structure. The cited sub-character work mostly trained from scratch, and the Limitations section concedes structure is not tested there. The snake metaphor applies to retrofitting structure into pretrained models, and the title and abstract should say so.
   - The benchmark size of 1,989 (abstract, §3) vs. 1,914 affected NLLB sentences (Table 1) is not reconciled in the body. I assume 1,989 is the union across models, but this should be stated.
   - Roughly a page of appendix (Tables 10, 12, 13, 14, 15, 16) covers whole-input decomposition, mBERT/XLM-R probes, and Zh→Ja experiments that are tangential to the stated contribution. This reads like content carried over from an earlier paper.

## Questions for the authors

1. What is the concrete deployment scenario in which a practitioner would apply your fix rather than use an LLM or route affected sentences to one? Can you give latency, memory, and cost numbers for NLLB-600M/3.3B (with fix) vs. Qwen2.5-7B on the same hardware?
2. How do Qwen2.5-0.5B, 1.5B and 3B perform on Table 1's metrics? If a 0.5B or 1.5B byte-fallback model matches the repaired NLLB-3.3B, what is left of the case for repairing NLLB?
3. Please provide the exact prompt for the binary "marked words" judge in §4. The Appendix B prompt is a pairwise A/B prompt. Which experiments used which prompt?
4. Have you rerun the judge with a non-Qwen model on Table 1 and Table 2, at least on a subset? How large is the Qwen-7B lead under a different judge family?
5. Did you try LoRA-fine-tuning Qwen2.5-7B on the same mined pairs, or a cascade that sends only `<unk>`-containing sentences to the LLM? How does that compare in quality and cost?
6. Which of NLLB's other 200 languages have nontrivial `<unk>` rates on FLORES+? Does the new-embedding fix (and a gloss-free variant of the prior) transfer to any of them?
7. What fraction of the 865 unknown characters are variant or Traditional forms that a simple normalization step (OpenCC, Unicode compatibility mapping, variant tables) would map to a known character? This zero-cost baseline is missing from Table 1.
8. For WMT24++, which parts of the data (English source, Chinese references) were public before Qwen2.5's release? Can you report the name and content-word metrics there too?
9. Will the human evaluation (§8) include Qwen2.5-7B outputs? Without them the judge calibration says nothing about the LLM comparison.

## Missing references

- Tower: Alves et al., 2024, "Tower: An Open Multilingual Large Language Model for Translation-Related Tasks." This is the obvious MT-specialized LLM baseline.
- Work on LLMs as MT systems and its comparison with NLLB-class models, e.g., Hendy et al., 2023, "How Good Are GPT Models at Machine Translation? A Comprehensive Evaluation," and Zhu et al., 2024 (Findings of NAACL), "Multilingual Machine Translation with Large Language Models: Empirical Results and Analysis." The latter compares LLMs with NLLB across many languages and gives the context the paper needs for its relevance argument.
- On self-preference bias in LLM judges: Panickssery et al., 2024, "LLM Evaluators Recognize and Favor Their Own Generations" (NeurIPS 2024).
- ByT5 and CANINE are cited. The paper could also note that newer NMT-style models such as MADLAD-400 largely close the gap, which already appears in §3's own numbers.

## Scores

- **Soundness: 3 / 5.** The closed-vocabulary experiments are careful and well controlled. But the dictionary-free judge behind §5–§7 is same-family with the reference LLM, its body prompt is not documented (Appendix B shows a different prompt), and it is uncalibrated until §8 exists. The LLM comparison is too narrow to support the Conclusion's interpretation.
- **Excitement: 2 / 5.** This is a clean answer to a question whose practical relevance the paper does not establish. A zero-shot 7B LLM beats every remedy by a wide margin, the problem is concentrated in one tokenizer, and generalization beyond Han characters is untested.
- **Overall Assessment: 2.5 / 5** (borderline Findings).
- **Reviewer Confidence: 4 / 5.**

## What would raise my Overall score by one point (to 3.5), in priority order

1. **Make the deployment case with numbers.** Add a small table of latency, memory and cost (CPU and single-GPU) for NLLB-600M/3.3B with the fix vs. Qwen2.5 at matched hardware. Add a quality-per-cost plot or Pareto frontier. If repaired NLLB-600M is on the frontier, say so prominently. If it is not, the paper should be reframed.
2. **Add size-matched byte-fallback LLMs** (Qwen2.5-0.5B/1.5B/3B zero-shot, ideally also one non-Qwen family such as Llama-3.2-1B/3B or Gemma) to Table 1 and to the WMT24++ row of Table 2. This directly tests the Conclusion's "not representation alone" claim.
3. **Fix the judge.** Document the actual binary judge prompt, rerun Tables 1, 2 and 4 with a non-Qwen judge (or at least report agreement on a large subset), and include Qwen outputs in the human evaluation so the calibration covers the LLM comparison. Complete §8.
4. **Add the deployment-realistic competitors.**
   - A cascade that routes only `<unk>`-affected sentences or spans to the LLM.
   - LoRA-tuned Qwen on the same mined pairs.
   - A zero-cost character-normalization baseline (variant or Traditional mapping) in Table 1.
5. **Show generality beyond Han.** At minimum, run a FLORES+ `<unk>` coverage audit across NLLB's languages. Ideally, rerun the new-embedding fix and a resource-light prior on one or two low-resource languages or rare scripts where LLMs are weak. This would turn the paper from an NLLB-Chinese patch into a finding about closed-vocabulary models in the setting where they remain competitive.
6. Tighten the framing: scope the "structure never helps" claim to pretrained models in the title and abstract, reconcile 1,989 vs. 1,914, and move the tangential probing and Zh→Ja material out, making room for items 1–5.
