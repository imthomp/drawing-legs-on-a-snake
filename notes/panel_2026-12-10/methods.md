# ARR Review: Reviewer 2 (experimental methods, statistics, reproducibility)

- **Paper:** Form, Meaning, or Use? What a Pretrained Translation Model Needs to Learn a Character It Cannot Read
- **Track:** Main track, long paper (Machine Translation / Multilinguality)
- **Build read:** latex/build/main.pdf, commit `f730cd4 Analysis-first framing: abstract and intro bullets lead with form, meaning, or use; the recipe and the rewrite comparison follow` (2026-12-10 19:49)
- **Line numbers** below are PDF margin numbers.

## Paper summary

NLLB-200 maps many common Chinese characters to `<unk>`. The paper adds one new embedding row for each such character and trains only those rows. The model stays frozen otherwise. With parallel data, this frozen fix works (§5). The main question is what should teach a row when the character has no parallel data. The candidates are its form (radicals, components, glyphs), its meaning (a CC-CEDICT entry, used either as an initialization mapped into embedding space or as training pairs), or its use (ten LLM-written example sentence pairs). The main metric is the "recovered share": a condition's gain in LLM-judged reading accuracy over the mean-initialized row, divided by the gain of a reference trained on every real pair. Shares are pooled over cells as summed gains over summed reference gains. The paper reports four findings. Form priors are equivalent to the mean row. The dictionary prior recovers about half. Ten examples recover about three quarters (76%/77% under two judges, averaged over three training seeds), and this survives removing the dictionary from the teacher prompt, a second teacher, and a sentence-format control. In English→Chinese writing, untrained form and definition rows flood the output, while trained rows are safe. A pre-registered LLM-rewrite baseline splits the two judges: rewriting wins on names, examples win on other words. The reading result transfers to new tokens in Qwen2.5 and Llama-3.1, but every trained row is over-produced in generation there. Most experiments were pre-registered with decision rules, and the paper reports the outcomes, including the failed ones.

## Strengths

1. **Pre-registration that is real and honestly reported.** I checked the git timestamps. The pilot pre-registration (d7ab33e, 12-05 10:08) predates the pilot judge items (12-05 19:54). The confirmation pre-registration (e2a8988, 12-05 22:15) predates the confirmation items (12-06 02:29). The seeds pre-registration (890c83e, 12-09) and the rewrite/recipe pre-registration (8a2b4e5, 12-09) predate their outputs. The paper reports that both primary bars were missed (l. 360–362, 645–648). It reports that the pre-registered writing prediction for trained definitions failed (l. 526–527) and that the LLM writing prediction failed (l. 572–576). The rewrite-prompt amendment after a smoke run is documented in the pre-registration and only helps the baseline. Few papers at this venue are this disciplined.
2. **Full traceability.** Every number in main.tex comes from a macro written by one script. `scripts/check_hardcoded.py` reports 0 unexplained literals (3 PENDING markers). The headline numbers I recomputed from raw judge items matched exactly (Reproduction log).
3. **The design isolates the variables properly.** The paper uses a single frozen training path and varies only the evidence. A matched-information experiment separates the information effect from the mechanism (init vs training). Follow-ups control for format (definitional sentences), pinyin leakage, teacher identity, and the dictionary in the prompt. The coverage-matched reanalysis is labelled as post hoc.
4. **Uncertainty is treated with care.** The bootstrap is clustered by character. Pooled CIs use one shared character draw across cells that share characters. A connected-component clustering check is included (App. B). A seed-aware bootstrap was added once training-seed noise became an issue. The seeds result removed one of the paper's own earlier claims (ten beats twenty), and the paper reports this plainly (l. 374–378).
5. **Writing is evaluated, not just reading.** Precision, recall, and emissions are reported together, with a pre-specified "breaks generation" criterion. This is a useful methodological point for the vocabulary-extension literature.

## Weaknesses (most important first)

**W1. The headline lead over the dictionary prior rests heavily on characters reused from the pilot. On fresh characters it is not distinguishable from zero.** The confirmation splits share 227 of 443 held-out characters with the pilot, with the same greedy teacher examples (l. 347–350; I verified 227/443). The pilot is where "ten examples" was chosen as the primary condition after the fact. The paper discloses the overlap but never analyses it. I restricted the confirmation cells to the 1,302 of 2,794 judged sentences whose held-out characters were never held out in the pilot. On those sentences, ten examples recover 69% (Qwen) and 74% (Gemma) averaged over seeds (per seed 71/71/65 and 76/71/73), against 57% and 63% for the prior. The lead is about 11–12 points of share, against 21–23 on the full set. A character-clustered bootstrap of seed-averaged rates gives a lead CI of −8 to +27 (Qwen) and −4 to +27 (Gemma). The share CIs are 46–84% and 57–87%. This is a descriptive analysis on half the data, so it has wide intervals and is not a refutation. Still, it is the cleanest out-of-sample test the data allow. It suggests the s4 reading ("usage beats the dictionary prior", lower CI bound +3 under Qwen, l. 368) partly reflects winner's-curse selection on the overlapping characters. Please report the fresh-character analysis. Ideally, run a confirmation on a disjoint character set.

**W2. All reading evidence comes from two LLM judges with moderate agreement, and the paper itself shows that judge policy can flip a conclusion.** The human evaluation is a placeholder (§9, l. 601–607; App. D l. 1049–1060). I computed per-item agreement on the four headline confirmation cells myself: 78–84%, κ = 0.47–0.54. About 90% of disagreements go one way (Gemma yes, Qwen no: 475–704 items per cell, against 64–87 the other way). The "agree on significance in 65 of 68 comparisons" claim (l. 226–228) is computed over the real-data remedy table and the older split-1 zero-data priors, using uncorrected p < .05. It does not cover the headline Table 1/6 contrasts. Of the 68, 33 are null under both judges, which inflates agreement. The rewrite baseline is direct evidence that the recovered share is not judge-invariant when conditions differ in error type: 39% under Qwen, 94% under Gemma (l. 390–395). The share is a ratio, so it cancels a uniform leniency difference, but not a leniency difference that varies by sentence type (names vs words). The dictionary prior includes a pinyin component, and pinyin is exactly what helps names (l. 270–274). So the prior-vs-examples comparison may also have a names component that the judges treat differently. Please report the headline contrasts split by names and other words, as you already do for the rewrite. Also note that Qwen2.5-32B is at once the teacher, the rewriter, and the primary judge. The Gemma-4-teacher result (l. 330–332) is good evidence against self-preference for examples. The rewrite has no equivalent check. Until the human evaluation is in, "about three quarters" should be stated as judge-relative in the abstract.

**W3. "Ten examples are worth roughly five to ten real pairs" (l. 98–100, 369–374) compares different starting points, splits and seeds.** The real-pair numbers (56–71% at five pairs, 63–76% at ten) come from `fewshot_judge.csv`. They are a single seed on split 1 (the prior-selection split), Qwen only, with rows trained from the *mean* start. The example share (76%) is for rows trained from the *dictionary prior*, on the confirmation splits. I recomputed the same curve from the prior start (the static-gloss+pinyin row, the only prior with a real-pair curve). One real pair from the prior already recovers 78% (NLLB-600M) and 77% (NLLB-3.3B) of the mean-start reference gain, and two pairs recover 90% and 83%. Like for like from the prior, ten examples are therefore worth about one real pair. Like for like from the mean (examples from the mean start: 79–82% seed-averaged on the pilot cells), they are worth ten or more. The curve is also non-monotone (NLLB-600M: ten pairs 76%, twenty pairs 62%; NLLB-3.3B: five 71%, ten 63%), so single-seed differences of ±10 points are noise. The exchange rate depends on the start and is poorly identified. It should be dropped from the contributions, or rerun with matched starts on the same splits with seeds.

**W4. The equivalence margin for form is larger relative to the effects than the paper states, so "bound near zero" is overstated.** The ±3-point margin was not pre-registered (this is disclosed, l. 257–259). The paper expresses it as "18% to 23% of the reference gain in the confirmation run" (l. 292–293). But the 37 equivalence tests (`structure_bounds.csv`) are all under the Qwen judge, on split 1 and the pilot splits. There the reference gain is 8.9 points (NLLB-600M, split 1), 11.1 (NLLB-3.3B, split 1), and about 8.7 on the pilot splits. The margin is therefore 27–35% of the reference gain in the cells actually tested. The Gemma figure (18%) is irrelevant because no test used Gemma. A margin of about 30% of the reference is more than half of what the dictionary prior recovers (about 50%), and larger than several differences the paper treats as meaningful (e.g., definitional sentences vs bare definitions, 18–19 points of share). In addition, 6 of 37 comparisons are not equivalent, and Table 9 has upper bounds up to +4.6 points. "Form adds nothing measurable" (l. 12–13, 611–612) is defensible. "Equivalence tests bound its effect near zero" (l. 75–76) is not. Please state the margin as a share in the tested cells, and rephrase to "no more than about a third of the reference gain".

**W5. The seed-aware CIs are not CIs for the reported estimator, and three seeds is thin.** The point estimate is the mean over three seeds of the per-seed pooled share. In each bootstrap resample, though, every (cell, run) draws *one* seed (`seeds_analyze.seed_aware`). That interval describes a single training run plus character noise, not the three-seed mean. I reimplemented it and reproduced the paper's intervals (scheme A below). A version that resamples three seeds and averages (scheme B) is narrower: ten minus twenty under Qwen goes from −6 to +22 to −2 to +18, and the ten-examples share from 59–93 to 60–90. The paper's interval is conservative, so no conclusion flips, but the caption "95% CIs over seeds and characters" (l. 366) misdescribes it. With three seeds, any seed bootstrap underestimates seed variance. The per-seed shares vary a lot: pilot examples-from-mean under Qwen are 85/76/85, and confirmation twenty examples are 62/71/72. Seed 0, which drove the original "ten beats twenty" claim, was the outlier. Report the per-seed values in a table, and say plainly that the interval is for a single run. Also, the research log records that bf16 greedy decoding differs between A100 and H100 (a reproduction check failed 42/64 and was rerun on an A100). Hardware nondeterminism is therefore part of the "seed" variance. The paper should report GPU types and this fact for reproducibility.

**W6. Presentation of pre-registered vs final numbers is inconsistent in places.**
(a) Table 1 shows single-seed values (all-8 Qwen 81%), while the text and abstract give seed-averaged values (76%). The table should carry the seed-averaged rows for the conditions that have seeds.
(b) "In the pilot, twenty examples recover 80%" (l. 340–341) sits next to "fell short of the pre-registered bar of 80%" (l. 360–361). The pilot value is 0.7999 (I reproduced it). Please print 79.99% or say "just under 80%".
(c) The abstract says "76% and 77% ... in a pre-registered run" (l. 19–20). That is true, but the seeds pre-registration was written after the confirmation missed its bar. Its "three quarters holds" band (65–85%) was set knowing the seed-0 value was 77%, and seed 0 is one third of the average. This is a pre-registered *estimate*, not a confirmation. The abstract should say the pre-registered 80% bar was missed, as Limitations does (l. 645–648).
(d) The names/other split for the rewrite (l. 396–407) is labelled descriptive in the body. The intro contribution "For names an LLM rewrite of the source does better" (l. 101–102) and the abstract (l. 27–29) state it without that label. For the record, the split is robust. My clustered CIs for recipe minus rewrite are −7.2 [−14.6, −0.5] (Qwen, names), −31.2 [−38.1, −24.4] (Gemma, names), +8.0 [5.3, 10.6] (Qwen, other) and +4.1 [0.9, 7.4] (Gemma, other). Please add CIs and the descriptive label.
(e) The split naming is off by one between the paper (s1 = selection, s2/s3 pilot, s4/s5 confirmation) and the pre-registrations, code and file names (`_s1/_s2` pilot, `_s3/_s4` confirmation; prereg_confirmation calls them "splits s3/s4"). An auditor matching pre-registrations to the paper will be confused. Add a mapping in the appendix.

**W7. Null and equivalence language without equivalence tests.** "The dictionary in the prompt adds nothing" (l. 433) comes from a single-seed, non-significant difference with no contrast CI (85–90% vs 78–85%; Table 6 CIs of about ±20 points). The direction even favours no dictionary. "Does not help detectably" is what the data support. The same applies to "brings no further gain" (l. 569) in the LLM section.

**W8. Multiplicity across a long adaptive sequence.** There are at least twelve pre-registered follow-ups (a, a2, b–g, g2, h, i, s), most triggered by earlier results or by panels. Each has its own rule, but no family-wise control spans the sequence, and Holm is applied only within some tables. The large effects (examples vs definitions, about 40 points, lower bounds of +19 and +26) are robust to any reasonable correction. The marginal ones are not: examples vs prior (lower bound +3 under Qwen) and the Cantonese p = 0.016/0.037 (l. 1073–1074, correctly called an illustration). A short statement on which claims survive a Bonferroni or Holm correction over the headline family would help.

**W9. What the recovered share means.** The share is a ratio of small absolute differences. In the confirmation run, the reference moves Qwen-judged accuracy from 9% to 22%, and ten examples reach 19%. The paper does report the absolute numbers (l. 353–357), which is good. But shares above 100% (Gemma-4 teacher 101%, CI to 122%) show that the reference is not a ceiling. Pooling by summed rate differences also weights cells by their reference gain. A sentence on both points would help readers.

## Reproduction log

All computed with my own scripts (scratch: `/nobackup/autodelete/usr/it238/drawing-legs/panel4_scratch/repro.py`, `seedboot.py`, `extra.py`, `fresh_ci.py`) from `results/llm_word_judge_items_*.jsonl`, with correct = `p_yes > 0.5` and pooled share = Σ(rate_v − rate_mean) / Σ(rate_full50 − rate_mean) over cells.

| Quantity | Mine | Paper | Match |
|---|---|---|---|
| Pilot, 20 examples (single seed), Q / G | 79.99% / 74.8% | 80% / 75% | yes |
| Pilot, 10 examples, Q / G | 86.4% / 81.9% | 86% / 82% | yes |
| Pilot, prior alone, Q / G | 54.4% / 48.8% | 54% / 49% | yes |
| Confirmation, 10 examples seed 0, Q / G | 77.3% / 76.6% | 77% / 77% | yes |
| Confirmation, prior, Q / G | 54.2% / 52.8% | 54% / 53% | yes |
| All 8 cells, 10 examples, Q / G | 80.9% / 79.1% | 81% / 79% | yes |
| Examples beat prior, cells | 4/4 pilot, 4/4 conf., both judges | same | yes |
| Absolute rates, conf. (mean, full, prior, 10 ex), Q | 8.6, 21.7, 15.7, 18.7% | 9, 22, 16, 19% | yes |
| Absolute, G | 20.4, 37.4, 29.4, 33.4% | 20, 37, 29, 33% | yes |
| **Seed-averaged share, 10 examples, conf., Q / G** | **75.7% / 77.2%** (per seed 77.3/77.9/71.8; 76.6/79.2/76.0) | 76% / 77% | yes |
| Seed-avg 20 examples, Q / G | 68.3% / 75.2% | 68% / 75% | yes |
| Seed-avg 10 − 20, Q / G | +7.3 / +2.1 | 7 / 2 | yes |
| Seed-avg 10 − prior, Q / G | +20.8 / +23.5 | 21 / 23 | yes |
| Seed-avg examples − definitions (pilot), Q / G | +39.5 / +42.0 | 40 / 42 | yes |
| Seed-aware CI (my reimplementation, one seed per run), 10-ex share Q / G | 59.1–92.6 / 62.1–93.6 | 58–93 / 62–94 | yes (MC noise) |
| ... 10 − prior Q / G | 4.3–38.5 / 7.5–43.1 | +3–39 / +7–43 | yes |
| ... 10 − 20 Q / G | −6.3–21.8 / −10.5–14.9 | −6–22 / −11–15 | yes |
| ... examples − definitions Q / G | 18.7–64.4 / 26.1–59.1 | +19–65 / +26–59 | yes |
| Rewrite share, Q / G | 39.1% / 94.2% | 39% / 94% | yes |
| Recipe − rewrite, judged-accuracy points, Q / G | +4.97 / −2.98 | +5.0 / −3.0 | yes |
| Names: rewrite vs 10 ex, Q / G | 19.5 vs 12.4 / 56.6 vs 25.5 (n = 558) | 20 vs 12 / 57 vs 25 | yes |
| Other: 10 ex vs rewrite, Q / G | 20.3 vs 12.3 / 35.4 vs 31.4 (n = 2,236) | 20 vs 12 / 35 vs 31 | yes |
| Conf. characters shared with pilot | 227 / 443 | 227 / 443 | yes |
| Real-pair exchange rate (mean start, 5 / 10 pairs) | 56–71% / 63–76% | same | yes, but see W3 |
| Equivalence margin as share of the reference gain in the tested cells | 27–35% | "18% to 23%" | **no**: different denominator (W4) |

Additional analyses (mine, not in the paper):
- Fresh-character confirmation subset (W1): 10 examples 69% (Q) / 74% (G) seed-averaged; lead over prior CI −8 to +27 / −4 to +27.
- Seed-aware CI that resamples three seeds and averages (W5): 10-ex share 60.3–89.5 (Q), 64.5–89.8 (G); 10 − 20: −2.0–17.8 (Q), −6.6–10.9 (G). A character-only CI of seed-averaged rates even excludes zero for 10 − 20 under Qwen (1.3–14.4), but it ignores seed variance and should not be used. The point is that the choice of interval matters for that one claim.
- Judge agreement on headline confirmation cells: agreement 78–84%, κ 0.47–0.54, Gemma accepts ~2× (W2).
- Prior-start real-pair curve (W3): 1 pair 78% / 77%, 2 pairs 90% / 83% of the mean-start reference gain (NLLB-600M / 3.3B, split 1).

I did not rerun any model training or judging, so the reproductions verify the analysis pipeline from stored judge verdicts, not the verdicts themselves.

## Questions for the authors

1. What is the confirmation result on characters disjoint from the pilot (W1)? Can a confirmation on a fully disjoint character set be run?
2. When the human evaluation is complete, will you report human-vs-judge agreement separately for names and for other words, and will the recovered share be recomputed under human labels for the headline contrasts? What is the pre-registered decision if human labels disagree with both judges?
3. Can the real-pair exchange rate be estimated with matched starts (prior and mean) on the confirmation splits with seeds?
4. Why is the seed-aware interval built from one seed per run rather than from the three-seed mean? Would you report both?
5. Were seeds 0–2 run on the same GPU types? If not, how much of the seed variance is hardware nondeterminism?
6. How are `name_only` labels assigned, and were they validated?
7. In the 68-comparison judge-agreement statistic, would you add the headline contrasts (Tables 1, 6) and report κ per condition?

## Typos and presentation

- l. 340–341 vs 360–361: "recover 80%" next to "fell short of 80%" (print 79.99%).
- Table 1: single-seed values next to seed-averaged text values. Add seed-averaged rows or move the table to the appendix.
- l. 292–293: margin share denominator (see W4). l. 302 "(2.1 under Gemma, over 2)": say "over two seeds".
- Table 4 caption defines "n/a = never emitted", but no cell shows n/a.
- l. 570–571 "Reading the character through its own tokens gains 1.7–2.0 times as much as the reference" is hard to parse. Say what is compared with what.
- Split numbering mismatch between paper and pre-registrations/code (W6e).
- Table 6 and Figure 1 shares above 100%: one sentence explaining that the reference is not a ceiling.
- §9 and App. D contain PENDING placeholders (human evaluation, annotators, repository link). These must be filled or removed before submission.

## Scores

- **Soundness: 3.5 / 5.** The design, pre-registration, and reporting are well above average, and every number I checked traces to data. Several claims are stated more strongly than the evidence supports: the exchange rate, the form equivalence bound, the lead over the prior given the pilot overlap, and "adds nothing". The whole reading evaluation also rests on two LLM judges with κ ≈ 0.5 and no human calibration yet.
- **Excitement: 3 / 5.** The question is clear and practically relevant. "Use beats meaning beats form" plus the reading/writing dissociation is a useful, well-controlled finding. The scope is one script family and NLLB, with an LLM extension.
- **Overall assessment: 3 / 5** (borderline main track; I would support Findings now, and main track if W1–W4 are addressed and the human evaluation supports the judges).
- **Reviewer confidence: 4 / 5.** I read the analysis code and pre-registrations, reproduced the headline numbers from raw judge items, and reimplemented the bootstrap. I did not rerun training or judging.

## Recommendations that would most raise the score

1. Complete the human evaluation, report per-category (names/other) agreement with each judge, and recompute the headline contrasts under human labels (W2).
2. Report the fresh-character confirmation analysis, and if possible run a disjoint-character confirmation (W1).
3. Drop or redo the "five to ten real pairs" exchange rate with matched starts, the same splits, and seeds (W3).
4. Restate the form equivalence margin as a share in the tested cells and soften "bound near zero" (W4). Replace "adds nothing" with "no detectable effect" unless an equivalence test is run (W7).
5. Fix the seed-aware interval description, add a per-seed table and the GPU-type note, and make Table 1 consistent with the seed-averaged headline (W5, W6a).
6. In the abstract, say the pre-registered 80% bar was missed and that the rewrite name/other split is descriptive (with the CIs given above) (W6c, W6d).
