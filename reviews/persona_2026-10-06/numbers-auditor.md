# Review: subchar-mt — persona: numbers-auditor

---

## Summary

The paper claims that pretrained Zh→En MT models such as NLLB, opus-mt and M2M-100 are held back by characters they map to `<unk>`, not by a lack of sub-character structure. It reports three findings. First, adding trained embeddings for the missing characters raises name recovery from 16% to 47–53% on NLLB-3.3B. Second, radical- or input-code-based inputs (whole-input or selective) are never better and are "not reliably better than random token indices." Third, radical identity is linearly decodable from encoders, but erasing it is no more harmful than erasing a shuffled-label control subspace.

## Assessment From Your Perspective

Much of the arithmetic checks out, and I want to say so first.
- **Coverage figure.** 1,914 / 5,955 = 32.1%, which matches the 32% claim.
- **Table 1 differences match the prose.** The "+0.009 and +0.016 over LoRA alone" COMET gains are 0.009 − 0.000 and 0.022 − 0.006. The MetricX "+0.38 and +0.45" are 0.31 − (−0.07) and 0.57 − 0.12. The "+0.04 / −0.02 / −0.32" for LoRA-with-radicals vs. LoRA alone also match within rounding.
- **Table 2 matches Table 4.** The Table 2 LoRA columns agree cell for cell with the 1,000-pair columns of Table 4.
- **The "72 of 72, 69 significant" claim holds.** Every cell in Table 4 is negative, and exactly three are unstarred: opus morphemes at 1,000, and opus selective radicals at 250 and 1,000.
- **The radicals-vs-controls tally holds.** The "4 of 6 worse than both byte and random, 1 of 6 better than both" count is correct. NLLB-600M at 50/250/1,000 and opus at 250 are worse than both, opus at 1,000 is better than both, and opus at 50 falls between.
- **Probe numbers check out.** The probe ranges (14.7–18.5%, 16.8–19.7%) and multipliers (2.6–3.5×) follow from Table 8. All Table 8 accuracies are achievable as k/600. The 12.1% Wilson lower bound is correct for 88/600.
- **Table 5 p-values are right.** All twelve sign-test p-values are consistent with their win counts.

Several numbers do not survive scrutiny, however.

**Suspiciously uniform floor in the decomposition grid.** At 1,000 pairs, all six character-replacing representations (radicals, Cangjie, Wubi, pinyin, byte, random index) fall within 0.335–0.377 ΔCOMET in both fine-tuned models (Table 4). In absolute terms that is a COMET of roughly 0.40–0.44 across all 12 cells: NLLB-600M 0.407–0.440 and opus-mt 0.400–0.418. Pinyin on opus-mt (−0.368) is indistinguishable from random index (−0.361) and Cangjie (−0.369). Zh→Ja shows the same flatness: radicals cost −0.567, −0.556 and −0.587 at 50, 250 and 500 pairs, with no improvement from ten times more data (Table 6). When linguistically rich encodings and information-free controls collapse to one value in two architectures, it usually means the systems are not using their input at all. That could be a floor effect from generic output, truncation at 128 tokens, or a training/decoding failure. It is unlikely to reflect a fine-grained comparison of linguistic content. More on this below.

**The raw baseline gets worse with more fine-tuning data.** NLLB-600M raw COMET goes 0.789 → 0.790 → 0.795 → 0.775 at 0/50/250/1,000 pairs. opus-mt goes 0.782 → 0.782 → 0.778 → 0.777. Zh→Ja goes 0.832 → 0.846 → 0.833 at 50/250/500. The headline 1,000-pair column (Table 2) is therefore the condition in which the reference system is worst, 0.014–0.020 below zero-shot. In Table 1, "LoRA, `<unk>` kept" also lowers opus-mt (−0.006 COMET, −0.34 MetricX). Fixed hyperparameters across data sizes (Table 9: lr 5×10⁻⁵, 5 epochs) may be degrading every fine-tuned system. Either way, the grid's deltas are measured at an operating point the paper does not discuss.

**Prose ranges whose endpoints come from the control conditions.** The abstract says "Replacing all characters with radicals or input codes costs 0.33–0.52 COMET." Over the fine-tuned grid (Table 4, 50–1,000 pairs), radicals, Cangjie, Wubi and pinyin actually span 0.356–0.501. The 0.33 endpoint is random index on NLLB-600M at 1,000 (−0.335). The 0.52 endpoint is byte or random index at 50 pairs (−0.521). The other two ranges follow the same pattern. "0.46–0.54 on NLLB-3.3B" has its upper end from byte (−0.535); radicals and input codes alone give 0.462–0.515. "0.37–0.56 on Qwen" runs from byte (−0.366) to random index (−0.565); without them it is 0.398–0.529. The paper itself frames byte and random index as the no-information controls, so they should not set the reported cost of "radicals or input codes."

**Section 6 transfer numbers do not match Table 7.** The text says Chinese-trained probes transfer at "18.0%–20.8% accuracy, 4.2–5.5 times majority." The transfer column of Table 7 actually spans 17.2% (XLM-R Korean-all) to 22.0% (mBERT Japanese-all). 18.0–20.8% is the range of the four "-excl" rows only, and the text does not say so. I also cannot reproduce "4.2–5.5×" from any baseline in the table. Dividing by the "known characters" majority (6.5–8.4% for the -excl rows) gives 2.4–3.0×. Dividing by the "all characters" majority (5.4–6.6%) gives 2.7–3.9×. Table 7 also has a structural oddity. The "-excl" sets are larger than the "-all" sets: Japanese 1,410 vs. 1,407, Korean 1,425 vs. 1,395. A set that excludes something should not have more members than the full set. This is what a wrong filter or join would produce.

**Smaller arithmetic flags.**
- **The 279/7 split is only barely feasible.** The 279 / 7 discordant name targets imply a net gain of 272 of 753 targets, or 36.1 points. Table 1 shows 16% → 53%. Rounding allows 117–124 untouched and 396–402 recovered targets, so the net gain must lie between 272 and 285. 272 is reachable only at the single extreme (124 untouched, 396 recovered). That is possible, but I would like the raw counts.
- **The majority baseline cannot occur on the test split.** Table 8 reports a 5.6% majority baseline on a 600-character test split (Table 10). That is not achievable: 33/600 = 5.5% and 34/600 = 5.7%. So the baseline behind "2.6–3.5×" and the binomial tests seems to come from a different set than the one the probes are scored on.
- **Holm adjustment implies a very large family.** A name-recovery p of 0.013 becomes 0.630 after Holm (line 217). That requires at least about 48 hypotheses with p ≥ 0.013 in that family. The family size is never stated.
- **Zero-shot is counted as fine-tuning.** "Decomposing unknown characters during fine-tuning lowers COMET in all 4 NLLB-600M settings" (line 220) includes the zero-shot setting (0 pairs, −0.009), which involves no fine-tuning.

**Prose vs. numbers on erasure.** The introduction says erasure "gives no evidence that translation depends on" radical structure (line 70), and the abstract says erasure hurts "about as much" as the control. But Section 6 reports that in NLLB the radical subspace is significantly more harmful than the shuffled-label control at 4 of 13 positions, and less harmful at only 2. 4-vs-2 is mixed evidence, not "no evidence." The all-layer result ("less harmful in both models") is given with no number at all.

## Most Serious Issue

The central negative claim, decomposition "is not reliably better than random token indices" (abstract; Section 5, lines 239–242), rests on a regime where every character-replacing input gives nearly the same score. At 1,000 pairs, the six character-replacing representations land within a 0.042-wide ΔCOMET band (0.335–0.377) in both NLLB-600M and opus-mt. That is absolute COMET of 0.40–0.44 in all 12 cells. Pinyin, which keeps nearly all lexical information up to homophony, scores the same as random indices (opus-mt: −0.368 vs. −0.361). In Zh→Ja, radicals do not improve at all from 50 to 500 pairs (−0.567 → −0.587).

This clustering suggests every system is sitting at a shared floor, e.g. emitting source-independent English. That would be an artifact of the setup: 128-token truncation of long byte and radical inputs, too little data for re-learning an input vocabulary, and a raw baseline that itself degrades from 0.795 to 0.775 between 250 and 1,000 pairs. In that case, the "radicals vs. random" comparison has no power to detect a difference. "Not reliably better" would then mean "both broken," not "structure adds nothing."

Footnote 2 addresses truncation only for zero-shot. It does not address the fine-tuned cells on which the 4-of-6 tally is based. The coverage-fix result (Table 1) does not depend on this grid and is not affected.

## Questions for the Authors

- What are the absolute COMET scores of the fine-tuned radical, pinyin, byte and random-index systems, and how do they compare with a source-independent baseline (e.g. a fixed generic English sentence, or the reference of a random other sentence)? What fraction of their inputs are truncated at 128 tokens after fine-tuning? If all of them sit near that floor, how do you justify "not reliably better than random" as evidence about linguistic structure?
- Why does the raw-character baseline lose COMET as training data grows (NLLB-600M 0.795 → 0.775 from 250 to 1,000 pairs; Zh→Ja 0.846 → 0.833 from 250 to 500)? Was any early stopping or per-size tuning on the 100-sentence validation set applied?
- In Table 7, how can the "-excl" sets (n = 1,410 and 1,425) be larger than the "-all" sets (n = 1,407 and 1,395)? Which rows and which baseline produce the "18.0%–20.8%, 4.2–5.5× majority" claim in Section 6? Relatedly, how is the 5.6% majority baseline in Table 8 obtained, given it is not achievable as k/600 on the 600-character test split?
- Can you give the raw NLLB-3.3B name-recovery counts (out of 753) for the untouched model and LoRA + new embeddings, and the number of hypotheses in the name-recovery Holm family? The 279/7 split is feasible only at one extreme of rounding, and the 0.013 → 0.630 adjustment implies 48 or more contrasts.

## Recommendation Impact

The coverage-fix contribution is not hurt by these issues. Its numbers in Table 1 are internally consistent and agree across COMET, MetricX and name recovery.

If the floor effect is real, it would materially change contribution (2). "Decomposition costs 0.33–0.52 COMET" would still hold, but "and is no better than random indices" would become uninformative, and that comparison is the paper's main defense against the "any input change hurts" explanation. That alone moves me from accept toward borderline. Before acceptance I would want to see absolute scores against a source-independent floor, plus a truncation-free fine-tuned rerun or an explicit argument against the floor reading.

The other problems would not change the decision on their own, but each must be corrected:
- the abstract and Section 5 ranges whose endpoints come from the controls;
- the misreported transfer range and unreproducible 4.2–5.5× multiplier;
- the Table 7 set sizes;
- the impossible 5.6% majority baseline;
- the "no evidence" wording on erasure, given the 4-of-13 result.

Together they show a pattern of prose drifting from the tables, which lowers my confidence in the numbers I cannot check.
