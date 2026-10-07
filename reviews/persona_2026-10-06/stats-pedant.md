# Review: subchar-mt — persona: stats-pedant

---

## Summary

The paper argues that for pretrained Chinese MT models, the real problem is characters missing from the vocabulary (mapped to `<unk>`), not a lack of sub-character structure. Adding trained embeddings for the missing characters raises exact name recovery from 16% to 47-53% on NLLB-3.3B. Sub-character decomposition, in all three forms tested (initializing the new embeddings, decomposing only the missing characters, or replacing every character), either hurts or shows no detectable benefit. The paper explains this by showing that radical identity can already be decoded from the encoders.

## Assessment From Your Perspective

**What holds up.** I checked every number I could against the tables, and most of them match.
- The coverage contrasts in the text match the Table 1 differences: COMET +0.009/+0.016 and MetricX +0.38/+0.45 versus LoRA alone. The M2M COMET +0.004 is consistent with differencing before rounding.
- The "72 of 72, 69 significant" count matches Table 4. The three non-significant cells are opus-mt morphemes at 1,000 pairs and selective radicals at 250 and 1,000 pairs.
- The zero-shot counts (9/9 and 8/8), the probe ranges (14.7-18.5% and 16.8-19.7%, 2.6-3.5x majority), and the "4 of 6 cells worse than both controls, 1 better than both" count are all correct.
- The headline name-recovery effect is large and well supported. On the 753 NLLB targets, 279 versus 7 discordant pairs is overwhelming, and the 16% to 47-53% change is an effect size, not just a p-value.
- The full-replacement result is also not in doubt: losses of 0.33-0.52 COMET, Holm-significant almost everywhere. The authors also deserve credit for the shuffled-label erasure control and for openly retracting a causal reading that the naive analysis would have supported (L279-282).

**Where the prose outruns the statistics.** The paper's interpretive claims rest mostly on contrasts that are untested, underpowered, or null, and the prose turns these into claims that there is no effect.

1. **Initialization (L177-187).** The four estimates are −2.0 pt (p=0.194), +0.4 pt (p=0.773), −0.001 COMET (p=0.472) and +0.002 COMET (p=0.047, uncorrected, in favor of radical initialization).
   - The text concludes "What matters is that the character has a slot to learn into, not where the slot starts." The abstract says radical initialization "does not help."
   - No confidence intervals or equivalence bounds are given. Backing out from p=0.194 at −2.0 pt implies a standard error of about 1.5 pt. The 95% CI would then run from roughly −5 to +1 pt, which is not "no effect." The one estimate nearest significance points toward radicals helping.
2. **Decomposition versus the no-information controls (L237-243).** The paper itself states the right scientific question: "whether linguistic structure reduces that loss." But radicals are never tested against byte or random-index inputs. Only comparisons against raw characters are tested (Holm family 1).
   - Several of the "worse than both" or "better than both" orderings rest on gaps of 0.002-0.003 COMET between seed means. Examples are NLLB-600M at 1,000 pairs (radicals −0.360, byte −0.357) and opus-mt at 1,000 pairs (radicals −0.359, random −0.361).
   - Footnote 2 says truncation at 128 tokens "cuts many byte and radical inputs," and that moving to 512 tokens shifts ∆COMET by up to 0.030. That shift is as large as or larger than most radical-versus-control gaps. Random-index inputs are presumably one token per character and largely escape truncation, so truncation hits the arms being compared unequally.
   - The footnote's reassurance only covers zero-shot runs, and only the comparison with raw characters. The fine-tuned cells behind the "4 of 6" count were not re-run. "Not reliably better than random token indices" (abstract) is therefore closer to "untested, and confounded by input length."
3. **Selective decomposition after LoRA (L209-218).** "No better than LoRA alone" (abstract) again rests on non-significance. On opus-mt the point estimate actually favors decomposition (7% vs 2%, p=0.013 uncorrected), though the n is small.
   - The newstest-grid claim that it "lowers COMET in all 4 NLLB-600M settings" is significant but tiny (0.005-0.009). On opus-mt it is 0.001, and "2 of 4 significant" at a 0.001 COMET effect is statistical significance with no practical meaning.
   - The paper's own framing (L148-151) treats sub-0.01 COMET differences as metric dilution when they favor the proposed fix. The same sensitivity argument should apply when they count against decomposition.
4. **The "explanation" (contribution 3, L68-72; §6).** Table 8 shows the nullspace projection barely removes radical information:
   - opus-mt layer 3: 15.8% to 15.5%; layer 6: 16.3% to 16.2%; encoder output: 18.2% to 15.2%.
   - Every "after" value (10.5-16.2%) stays far above the 5.6% majority baseline.
   - The erasure comparison therefore pits two subspaces that both fail to remove the target property, and it can say nothing about whether translation relies on radicals. The Limitations section says "some radical information" remains, which understates this.
   - Separately, the decodability claim is tested only against the majority baseline. Table 8 has no shuffled-label baseline for the MT encoders, even though the paper cites Hewitt and Liang for exactly that purpose.
   - Above-chance decoding at 15-20% over 214 classes could also reflect semantic category, which is correlated with radical. It does not on its own show that the model "already has" the structure (L252), still less that this is "why supplying structure does not help" (L251).
   - "Fitted directions carry more variance than random ones, which explains the damage" (L277-279) is stated without any number.
5. **Unverifiable or inconsistent numbers.**
   - L262-263 reports transfer accuracy of 18.0-20.8% at "4.2-5.5 times majority." The 18.0-20.8% range matches the "-excl" rows of Table 7, but the majority baselines Table 7 gives for those known-character sets are 6.5-8.4%. That gives roughly 2.4-3.0x. I could not reproduce 4.2-5.5x from any column in the table.
   - The abstract says "Replacing all characters with radicals or input codes costs 0.33–0.52 COMET." The 0.33 lower end comes from the random-index control (NLLB-600M, 1,000 pairs, −0.335). For radicals and input codes only, Table 4 gives about 0.36-0.50.
6. **Pseudo-replication in the LLM-judge test (Table 5).** The caption admits that items pool the 5 seeds, so there are fewer distinct sentences than items. A sign test assumes independent items, and up to five near-duplicate judgments per sentence inflate the effective n by up to 5x. The marginal results do not survive that inflation (Aya/NLLB 68:39, p=0.007; all the morpheme p-values of 0.018-0.048, which are also uncorrected across 12 tests).
   - Llama-3.1-8B "often picks a winner between identical translations." That is direct evidence of a noisy judge, and those items should be excluded, not just noted.
7. **Metric switching and variance sources.**
   - COMET is declared the main metric. Where COMET is not significant (M2M LoRA + new embeddings; opus-mt new embeddings only), the text switches to "MetricX-24 agrees" (L152-157).
   - On opus-mt, LoRA + new embeddings is significant against the untouched model on neither COMET (+0.001) nor MetricX (+0.05). Its MetricX win "over LoRA alone" comes mostly from LoRA alone degrading (−0.34). "The gain holds for all four MT models" (abstract) holds for name recovery only, and the opus-mt name-recovery claim (L158) has no p-value and no target count.
   - The grid reports "mean of 5 seeds" with a paired bootstrap over sentences. If seed means are bootstrapped over sentences, training-seed variance is left out of every grid p-value. That matters most for the 0.001-0.009 effects being called significant.
   - Table 1 does not say whether the coverage systems are single runs or seed means.

## Most Serious Issue

The title, abstract and conclusion make a strong negative claim: decomposition "adds nothing the model lacks" (L55-56), radical initialization "does not help," and radicals are "not reliably better than random token indices." The large, clearly significant evidence covers only the claim that full replacement is worse than raw characters. That much is undisputed, but it does not separate "linguistic structure is useless" from "any input change hurts a pretrained model." The paper says so itself (L237-239).

The contrasts that would carry the stronger claim do not support it:
- Radicals versus the byte and random-index controls are never tested. The gaps are 0.002-0.06 COMET, from seed means, under a truncation confound that the authors' own footnote shows can move ∆COMET by up to 0.030 and that affects radicals and random-index inputs unequally.
- The initialization and selective-plus-LoRA comparisons are nulls reported without confidence intervals or equivalence margins. Their plausible ranges include effects of several points of name recovery in either direction.
- The mechanistic "explanation" rests on an erasure that, by Table 8, mostly did not erase.

Taken together, "not significant" is being presented as "no effect" in exactly the places the paper's interpretation depends on.

## Questions for the Authors

- Can you report paired tests with 95% CIs for radicals versus byte and versus random index in each fine-tuned cell, re-run at a truncation length that does not cut radical or byte inputs? Can you also report CIs, or an equivalence test against a stated smallest effect of interest, for the four initialization contrasts and for selective decomposition after LoRA versus LoRA alone?
- How is the 5-seed variation handled in the paired bootstrap? Are seeds averaged before resampling sentences, or resampled hierarchically? For name recovery, do you resample sentences or individual targets, given that targets cluster within sentences? Are the Table 1 coverage systems single runs or seed means, and what is the n and p-value behind the opus-mt 4% to 35% claim?
- How was "4.2–5.5 times majority" (L263) computed? Table 7's majority baselines for the known-character "-excl" sets give about 2.4-3.0x. Also, what are the shuffled-label probe accuracies for the MT encoders in Table 8?
- Since Table 8 shows post-erasure probe accuracy still at 10.5-16.2%, roughly 2-3x majority, why should the erasure comparison be read as evidence about reliance on radicals at all? Did you try iterative INLP until accuracy reached the shuffled baseline?

## Recommendation Impact

These issues do not threaten the paper's main positive finding. Coverage embeddings recover names that LoRA alone does not, with a large effect, a decisive discordant-pair split, and appropriate correction. The finding that wholesale replacement hurts pretrained models is also solid. On those two points alone I would support a short paper.

My concerns move the recommendation from accept toward borderline or major revision because of how the negative claim is framed. As written, the title, abstract, contribution (2)'s "not reliably better than random," and contribution (3)'s "explanation" assert more than the tests show.

Two things would resolve this:
- The authors either test the structure-versus-control contrasts properly, with the truncation confound removed, or soften those claims to "we find no evidence that X helps; 95% CI [a, b]."
- They demote §6 from "an explanation" to an exploratory observation, and fix the 4.2-5.5x figure and the 0.33 lower bound.

With those changes, the conclusions would match the evidence and I would lean accept.
