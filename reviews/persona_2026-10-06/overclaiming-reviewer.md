# Review: subchar-mt — persona: overclaiming-reviewer

---

## Summary

The paper claims that, for pretrained closed-vocabulary MT models, the real Chinese-input problem is characters that map to `<unk>`. It says that giving those characters trained embeddings recovers names that fine-tuning alone does not, in four models. It also says that sub-character decomposition (radical initialization, decomposing only unknown characters, or replacing all characters with radicals/input codes) does not help, and that radical identity is already linearly decodable from MT encoders.

## Assessment From Your Perspective

The empirical core is careful in places: Holm-corrected bootstrap tests, a random-index control, a shuffled-label erasure control, and openly reported null and negative cells. But the framing (title, abstract, intro contributions, Section 6 heading, Conclusion) is consistently broader than the experiments. The Limitations section covers only some of the gap.

**1. The coverage fix: "closes" the gap is stronger than the numbers.** The abstract says new embeddings "close much of this gap," and the Conclusion says the gap "closes when those characters get embeddings of their own" (l. 291-294). The evidence:
- Name recovery tops out at 33-53% (Table 1). Most affected names in three of four models are still wrong, and half in the best case.
- No ceiling is reported, e.g. recovery for comparable names made only of known characters. So "much of this gap" has no denominator.
- COMET gains on affected sentences are +0.001 to +0.022. Several are not significant: opus-mt in both new-embedding rows, and M2M LoRA + new emb.
- MetricX for opus-mt LoRA + new emb is +0.05 and not significant vs. untouched.

The text claims "MetricX-24 agrees: LoRA with new embeddings beats LoRA alone in all four models" (l. 152-153). But Table 1 stars test against the untouched model, not against LoRA alone, and the opus-mt pairwise result is never given. "The gain holds for all four MT models" (abstract l. 013-014) is true only for name recovery.

The name-recovery metric also counts single reference words. Table 3's second example shows the risk: "Xue Zhifeng" for reference "Xue Zhaofeng" presumably counts as a recovery of 薛, but the full name is still wrong. In the first Table 3 example, the new-embedding system renders 天意 as "genius," which is arguably worse than the untouched output. These examples are presented as random draws, which is good practice, but they show that a "recovered" name and a better translation are different things. The Limitations section admits name recovery is an automatic proxy (l. 303-305). It does not acknowledge per-word partial credit, and it does not acknowledge that the Conclusion's "closes" wording rests on this proxy.

**2. Unacknowledged threats to the coverage result's generality.**
- The new rows are trained on WMT19 pairs mined per character (up to 50 each, 163,651 pairs). Evaluation is on WMT20/21 and FLORES+. Sentence overlap is removed, but entity overlap is not discussed. Names like 海淀 or 赣南 surely recur across WMT years. The gain may be substantially memorized character-to-romanization mappings for frequent news entities, not a general fix.
- The paper does not report how many test-time unknown characters had zero, or very few, mined pairs, or how recovery depends on that count. A character absent from WMT19 gets no benefit, yet the Conclusion implies a general closure.
- For the jointly trained LoRA + new emb system, quality on the roughly 68% of sentences without unknown characters is never reported. "Other tokens are untouched" holds only for the frozen variant.
- The intro motivates the paper with "the pretrained models used today" (l. 045). Yet Section 4 concedes that every LLM tokenizer checked has no `<unk>` gap. Qwen2.5-7B's name recovery on the same affected sentences is not reported. If Qwen already translates these names well, the "blind spot" mainly affects 2020-2022 encoder-decoder models. That matters for the paper's practical significance.

Limitations says the fix "applies only to models with closed vocabularies" (l. 301-302). It does not address the entity overlap, characters missing from training, or regression on unaffected sentences.

**3. The decomposition negative result is much narrower than "Not Character Decomposition."** The title, abstract ("Sub-character decomposition ... is no substitute"), and Conclusion ("For pretrained MT models, sub-character decomposition is drawing legs on a snake") state a general verdict. What was tested:

- **(a) Radical-based initialization:** one scheme, an IDF-weighted mean over component-sharing characters. It was compared only to the all-character mean, on two NLLB sizes. The results are non-significant with no equivalence bound. With 753 name targets, a −2.0 pt / +0.4 pt difference cannot rule out a modest effect either way. This is absence of evidence, reported as "does not help." Natural alternatives are untested, e.g. pinyin-based initialization, since the metric is romanization.
- **(b) Decomposing only unknown characters.** For NLLB, 1,792 of 3,453 components are themselves `<unk>`, and 63% of unknown-character occurrences contain an unknown component (l. 203-206). So this condition mostly tests replacing one `<unk>` with several, not whether sub-character structure helps. The paper reports this, but it supports "this implementation is crippled by the same coverage gap," not "decomposition is no substitute."
- **(c) Full replacement:**
  - **NLLB-3.3B and Qwen are zero-shot only (Table 2).** A model shown radical or Cangjie strings it has never been trained on will obviously collapse. The abstract nonetheless lists "hurts NLLB-3.3B and an LLM zero-shot" as a finding.
  - **The fine-tuned cells use LoRA rank 16 on q/v with at most 1,000 pairs.** The paper does not say whether embeddings for the new input symbols are trainable.
  - **Fine-tuning lowers the raw baseline itself.** NLLB-600M goes from 0.789/0.795 at 0/250 pairs to 0.775 at 1,000. opus-mt goes from 0.782 to 0.777 (Table 4). The adaptation regime is weak enough to degrade the unmodified system, so it is not a fair test of whether a new input encoding can be learned.
  - **The comparison sits at a floor.** All character-replacing encodings, including byte and random index, land at about 0.30-0.45 absolute COMET. Comparing radicals against random index at that floor is close to comparing degrees of broken output. "Not reliably better than random token indices" is then an expected consequence of the low adaptation budget, not evidence that structure carries no value.
  - **The paper's own wording concedes the point.** It acknowledges "some loss is expected whenever a pretrained model's input changes" (l. 237-238). The experiment cannot separate "structure is useless" from "1,000 pairs and q/v-LoRA cannot re-learn an input layer."
- **(d) Additive designs are never tested.** These are radical/component features added alongside the existing character embedding, the classic radical-enhanced embedding line the paper cites (Sun et al., 2014). They are the most plausible way to add structure to a pretrained model without destroying its representations. Pretraining-time sub-character tokenization (Si et al., 2023) is also outside scope. The Conclusion's "pretrained MT models" wording covers it without testing it.

Limitations mentions "at most 1,000 pairs" and "from scratch." It does not mention the zero-shot-only cells, the baseline degradation under LoRA, the floor effect, the untested additive designs, or the very different data budgets (163k mined pairs for the coverage fix vs. ≤1,000 for the full-replacement grid) behind the title's head-to-head contrast.

**4. "Structure Is Already There" / "An explanation" outrun Section 6.**
- Probe accuracy is 14.7-19.7% against a 5.6% majority baseline. The authors do hedge this ("decodable, not ... fully encoded").
- Kangxi radicals correlate strongly with semantic field (氵 with water words). A linear probe may be decoding semantic category rather than anything structural. No control separates the two.
- The MT-encoder probes in Table 8 report no shuffled-label baseline, though Table 7 does for mBERT/XLM-R.
- The erasure experiment is admitted to be inconclusive (l. 279-282). Table 8 shows that post-projection accuracy stays at 10.5-16.2%, still about 2-3x majority. So the radical information was not erased.

Yet the abstract says "erasing it hurts about as much as erasing a matched control." The intro calls Section 6 "An explanation," and the idiom section asserts the model "already has a working representation." The Limitations wording (l. 309-311, "show the limits of this method") is appropriately cautious. The abstract, contribution list, and section title are not.

Related Work also says "as we show, concept erasure ... needs control subspaces" (l. 090-092). That is a general methodological claim drawn from one probe type, one erasure method, and two encoders.

**5. Smaller scope slips.**
- "Recent WMT and FLORES+ test sets" (abstract) refers to WMT20/21.
- The 32% figure is NLLB-specific. For M2M it is about 8% (459/5,955), and for opus-mt about 4% (226/5,955). The opening sentence "Pretrained MT models have a blind spot" generalizes from the worst case.
- The abstract's "0.33-0.52 COMET" range is the fine-tuned range, but it sits in a sentence about NLLB-3.3B and the LLM zero-shot, where losses reach 0.535 and 0.565.

## Most Serious Issue

The headline negative claim (title "Not Character Decomposition"; abstract "Sub-character decomposition ... is no substitute"; Conclusion "for pretrained MT models, sub-character decomposition is drawing legs on a snake") rests on experimental conditions that could not have shown a benefit:
- zero-shot input substitution on NLLB-3.3B and Qwen;
- a ≤1,000-pair, q/v-only LoRA regime that lowers even the raw baseline;
- an unknown-only decomposition where most components are themselves `<unk>`;
- a single non-significant initialization comparison with no equivalence test.

The random-index result supports a narrower conclusion: under a small adaptation budget, any change to a pretrained model's input sequence is catastrophic, and linguistic structure does not offset that. It is not evidence that structure has no value for pretrained models. The most credible pro-decomposition design for pretrained models, additive radical features alongside the existing embeddings, is never tested.

None of this is acknowledged in Limitations. The title and Conclusion therefore state a field-level verdict ("the field's recurring answer ... is no substitute") that the evidence supports only for the specific replacement and initialization schemes tested.

## Questions for the Authors

- In the full-replacement and decomposition conditions, are the embeddings of the radical/code/byte input symbols trainable, or only the q/v LoRA adapters? Why does LoRA at 1,000 pairs lower raw-character COMET below the 0-pair and 250-pair values (Table 4)? Would any condition be informative with full fine-tuning or a training budget comparable to the 163k mined pairs used for the coverage fix?
- For the coverage fix, how many test-set unknown characters, and how many name targets, have zero or few mined training pairs? How does recovery vary with that count? How much entity overlap (same name strings) is there between the mined WMT19 pairs and the WMT20/21/FLORES+ evaluation sentences?
- Is the opus-mt "LoRA + new emb. vs. LoRA alone" MetricX difference significant, as the claim "beats LoRA alone in all four models" (l. 152-153) requires? What does the jointly trained LoRA + new emb system do to quality on sentences without unknown characters?
- What is Qwen2.5-7B's name recovery on the same 1,914 NLLB-affected sentences? If it is comparable to or higher than 53%, how do you justify framing the coverage gap as a property of "the pretrained models used today"?

## Recommendation Impact

Yes, this matters for the decision, though it calls for rescoping, not rejection. The coverage result, with a modest, mostly name-level effect, and the negative results for the specific decomposition schemes are publishable as a short paper, and the statistical reporting is better than usual. As written, though, the title, abstract, and Conclusion claim three things the experiments do not support:
- a general verdict against sub-character decomposition in pretrained models;
- that the coverage gap "closes";
- a structural "explanation" that the authors' own erasure analysis calls inconclusive.

I would lean reject for the current framing and accept for a version that:
- retitles or hedges the decomposition claim to the tested replacement and initialization schemes and adaptation budget;
- replaces "closes" with the actual recovery magnitudes and a ceiling;
- drops "An explanation" in favor of "radical identity is weakly decodable";
- adds to Limitations the zero-shot-only cells, the baseline degradation under LoRA and floor effects, the untested additive designs, the asymmetric data budgets, and the risk of entity overlap.
