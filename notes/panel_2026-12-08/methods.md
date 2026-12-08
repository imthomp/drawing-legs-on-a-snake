# Reviewer 2 (methods and statistics, reproducibility)

Paper: "Parts, Definitions, or Usage? What a Pretrained Translation Model Needs to Learn a Character It Cannot Read"
(latex/main.tex, built PDF latex/build/main.pdf of 2026-12-08 01:45). Reviewed against src/, results/, audit/ and
notes/prereg_*.md. I did not read notes/panel_2026-12/ or the human-eval key/sample. All recomputations were read-only,
on the login node. Scratch scripts are in /nobackup/autodelete/usr/it238/panel_methods_1208/ and will be deleted.

## Summary

For CJK characters that NLLB maps to `<unk>`, the paper adds one trainable embedding row per character with the model
frozen. For held-out characters with no parallel data, it compares what should teach that row: parts (radicals,
components, glyphs), definitions (a CC-CEDICT entry mapped into embedding space, or definition pairs), or usage (10 or 20
example pairs written by an LLM). The main measure is the "recovered share": the gain over a mean-initialized row divided
by the gain of a reference that trains on every real pair, judged by two LLM judges (Qwen2.5-32B, Gemma-2-27B) and pooled
over NLLB-600M/3.3B × splits. Headline results:
- Parts recover nothing measurable.
- The dictionary prior recovers about 50%.
- Ten Qwen-written usage pairs recover about 77–86% (two pre-registered runs, both missing the pre-registered 80% bar).
- Gemma-4-written pairs recover 95–101%.
- Definition pairs trained through the same path recover 39–46%, and definitional sentences 58–63%.
- In English→Chinese, untrained prior rows flood the output, while usage-trained rows write at 80–85% precision.
- A transfer experiment adds new tokens to frozen Qwen2.5-1.5B/7B.
- A Cantonese case study is included.
- The human evaluation is pending.

## Strengths

1. **Unusually disciplined pre-registration, honestly reported.**
   - The pilot verdict is PARTIAL by 0.0001 (results/pilot_decision.json, Qwen 0.7999). The paper does not round it up
     (main.tex:121; text lines 314–317).
   - The confirmation misses the 0.80 Qwen bar (results/confirmation_decision.json, 0.773). It is reported as not
     confirmed.
   - The LLM writing prediction failed, and the paper says so (main.tex:154).
   - Follow-up (c) is reported as split between the judges, which is correct: results/followup_abc.json `c_reading:
     "mixed"`.
   - Descriptive analyses are labelled as such (table_usage.tex:15; main.tex:130 "descriptive, added after the results").
2. **The information-vs-mechanism experiment (Table 3) is the right design.**
   - All three arms start from the mean, use 10 pairs each and the same recipe.
   - A no-dictionary teacher arm isolates the LLM's own knowledge.
   - The criterion was fixed in advance (prereg_review_experiments.md:20–23) and applied as written. I re-derived it from
     audit_v9_report.md §B/C and from results/followup_abc.json.
3. **The reference is matched**: same characters, same sentences, same recipe, every real pair. This makes the
   recovered share interpretable as a fraction of what data would give, rather than an absolute accuracy that depends
   on the judge's leniency.
4. **Auditing and determinism checks.**
   - Re-judging the stored arms reproduces all 56 arm–cell verdict sets exactly (followup_abc.json
     `audit.all_verdicts_equal: true`, 56 rows).
   - audit_v8/v9/v10 reproduce every pooled share to 1e-6 and check that the training data has no leaked base pairs.
   - Numbers flow through a single macro generator that records each source (scripts/generate_macros_v2.py:1619–1643).
5. **Writing is tested as well as reading.** This is a genuinely useful methodological point for the
   vocabulary-extension literature, and the flooding of untrained prior rows is a large, unambiguous effect: thousands
   of emissions at <1% precision (results/into_zh_summary.json).

## Weaknesses

**W1 [major] The NLLB writing result (§7, Table 4, abstract, contribution bullet 4) is confounded by training path,
which is exactly the confound §6.4 removes for reading.**
- Every parts, sound and definition row in Table 4 is an *untrained* initialization swapped into the model.
- The usage and real-data rows were *trained on en→zh targets* for the held-out characters (main.tex:141, "Every row
  except usage and real data is swapped into the same trained model").
- The writing experiment has no trained-definition arm. train_into_zh.py:46 offers only the modes
  `untouched/full/zs/synth/few50`, and results/into_zh_summary.json contains no def10, defsent10 or nodict arm.
- So "Of the zero-data evidence we tested, only usage can be written" (main.tex:63) and "Definitions help a model read
  the character but not write it" (main.tex:167) compare trained against untrained rows, not usage against definitions.
- The only trained-definition writing evidence is in the LLM (Table 5). There def10 also floods (0.1–1.9% precision),
  but so does every trained arm, including the reference (see W3).
- Needed: def10_mean and defsent10_mean (and ideally nodict10_mean) in the English→Chinese setup, as was done for
  reading.
- Also missing is a calibration baseline for the swapped priors, for example rescaling the row's output norm or adding a
  per-row logit bias. Without it, "flooding" may reflect where the untrained row sits relative to the decoder states (a
  norm/position problem) rather than the evidence type. The dictionary prior does reach 8–13% recall, so it is not
  uninformative.

**W2 [major] The pooled bootstrap treats dependent cells as independent, so the pooled CIs are too narrow.**
- recovered_ci.py:4–5,63, cluster_sensitivity.py:43–44 and coverage_matched.py:156–157 resample each model×split cell
  with an independent draw.
- The NLLB-600M and NLLB-3.3B cells of a split contain the identical held-out characters and sentences. I verified that
  all four splits have the same sentence sets and sources across models (768/746/713/684 sentences).
- The splits also share characters: 73–84 of 258 for each pair of splits. 51% of the confirmation characters (227/443)
  also appear in the pilot splits.
- I recomputed the pooled CIs with one character draw shared across both models and all splits (resampling from the
  union of characters):

  | Quantity (judge) | Paper CI | Joint-draw CI |
  |---|---|---|
  | All-8 synth10_prior (Qwen) | 72–90% | 69–93% |
  | All-8 synth10_prior (Gemma) | 72–86% | 69–89% |
  | All-8 prior (Qwen) | 47–61% | 44–64% |
  | All-8 prior (Gemma) | 44–57% | 40–61% |
  | Follow-up contrast synth10 − defsent10 (Qwen) | [5.3, 39.9] | [1.8, 45.2] |
  | gsynth10 − synth10 (Qwen) | [1.3, 29.9] | [−0.0, 30.3] |

- Conclusions survive. The all-8 synth10 and prior intervals still do not overlap, and the format contrast still
  excludes zero, but barely.
- Even so, the "CIs exclude zero" statements (main.tex:132; text line 375) and the interval endpoints should be
  recomputed with the correct dependence structure.
- The "clustering unit" appendix (main.tex:201) addresses within-cell clustering only, not this cross-cell dependence.

**W3 [major] The LLM new-token experiment (§8, Table 5) has a training-recipe defect that weakens the reference and
makes the writing test uninformative.**
- *Prompt truncation hits the reference much harder.* llm_newtok.py:85 keeps `p[-(MAX_LEN // 2):]`, the last 80 prompt
  tokens. The chat template plus instruction alone is 42 tokens (Qwen2.5-1.5B tokenizer). With the real tokenizer I
  counted:

  | Arm | Prompts left-truncated |
  |---|---|
  | real50 (reference) | 34.6% (s1) and 33.6% (s2), losing the system prompt and instruction and sometimes the start of the source |
  | synth10 | 0.2–0.4% |
  | def10 | 0% |

  The reference is the denominator of every recovered share in Table 5, so the reference arm alone is trained on
  out-of-template, partly unanswerable prompts.
- *The training logs show the recipe is not converging sensibly.*

  | Arm | Qwen2.5-1.5B final loss | Qwen2.5-7B final loss |
  |---|---|---|
  | real50 | 2.6 (2.71 → 2.64 over three epochs) | 4.0 |
  | synth10 | 0.71 | 1.25 |
  | def10 | 2.2 | 5.0–5.5 |

  Source: logs/DL_newtok_s{1,2}_qwen2.5-{1.5b,7b}_*.out and results/llm_newtok/*/meta.json. A 7B instruct model having
  roughly double the loss of the 1.5B model on every arm points to a problem with the untied output-row training (lr
  1e-3 Adam on fresh output rows) and not to task difficulty.
- *The reference itself "breaks generation" by the pre-registered criterion.* llm_newtok.json `breaks_in_cells.real50
  = 3` of 4 cells: precision 9.1% in one cell, and chrF down 1.4–3.0 in others. The paper says "even the real-data
  reference at 9%–37%" (main.tex:154) but not that it meets the breakage criterion. A writing test in which the matched
  reference fails is not informative, so "the NLLB lesson holds in weaker form: … usage writes far better than
  definitions" should be dropped or reframed.
- *Weak reference relative to native reading.* On Qwen2.5-7B split s1, synth10 (29.3%) exceeds real50 (24.3%)
  (llm_newtok.json `rates`), and native reading is 1.7–2.0× the reference. Both are consistent with the reference being
  undertrained.
- The validity gate (real50 > mean, CI excludes 0) passed and was applied as pre-registered (llm_newtok_analyze.py:61).
  But it is a very low bar and cannot detect a depressed reference.
- *What still stands.* The absolute synth10 − def10 reading contrast compares arms under the same, mostly untruncated,
  recipe: +67 and +66 share points, with CIs excluding zero. It is probably robust. The share values (81–86%) are not
  interpretable as written.
- *"Mirror the NLLB arms" (main.tex:150) is inaccurate.*
  - The LLM trains only the held-out rows on the arm's pairs, without the zero-data training set
    (llm_newtok.py:54–62,177).
  - The LLM "definition start" is the static mean of the gloss's subword rows (llm_newtok.py:123–127), not NLLB's
    encoder-read, ridge-mapped dictionary prior with pinyin.
  - real50 also gets about 5× the optimizer steps of the 10-pair arms (4,539 vs 927).
- *Single seed (seed 0), no tuning.*

**W4 [major] Training-seed variance is not in any interval.**
- Every zero-data NLLB arm (mean, prior, full50, synth*, def10, defsent10, gsynth10, nodict10) and every LLM arm is a
  single training run (train_unk_embeddings.py:190 default seed 0; llm_newtok.py:93).
- The character-clustered bootstrap captures sampling of characters and sentences, not optimization noise.
- The project's own seed runs show seed-to-seed swings of about 1–2.5 points in judged accuracy for a given arm
  (results/fewseed.csv, e.g. radical at 2 pairs: +2.5 / +1.5 / +0.4). With cell reference gains of only 6–12 points
  (contamination_check.json `rates_all`), a 1–2 point seed shift moves a cell's share by 10–30 points.
- Several claims rest on share differences of 4–7 points:
  - nodict vs dict, "the dictionary in the prompt adds nothing" (main.tex:132);
  - 10 vs 20 examples;
  - synthlate vs synth10;
  - the c-rule threshold (g/2 = 3.2–3.6 points).
- At least the Table 3 arms need 2–3 seeds, or the text needs to say that these comparisons ignore optimization
  variance.

**W5 [major] The confirmation is not independent of the selection, and the headline pools in the selection cells.**
- synth10_prior became the primary arm after it was seen to beat synth20 in the pilot (prereg_confirmation.md:3–4). The
  paper says the confirmation "drew fresh held-out characters" (text line 309).
- In fact 51% of the confirmation characters (227 of 443) were already pilot characters. With greedy decoding, they get
  the identical teacher examples. prereg_confirmation.md:6–8 discloses the partial overlap, but the paper text does not.
- The abstract's "about three quarters (79% and 81% over eight model–split cells)" (main.tex:49) is the all-8 pooling.
  That pooling includes the four pilot cells where ten examples were chosen post hoc. Table 2 labels it descriptive
  (table_usage.tex:15), but the abstract does not.
- The paper should:
  - headline the confirmation-only estimate (77%/77%, CIs 66–88/67–87; 63–91/65–89 with the joint draw);
  - drop "fresh" or state the overlap;
  - carry the "descriptive" label into the abstract.

**W6 [major] Judge validity: the main claims rest entirely on two LLM judges with moderate agreement; the human
evaluation is a placeholder.**
- I computed item-level Qwen–Gemma agreement on the follow-up arms (results/llm_word_judge_items_zsfollow*): 78–86%
  agreement, Cohen's κ 0.43–0.47.
- Gemma says yes 2–2.5× as often (e.g. full50: 16.6% vs 34.5%). Nearly all disagreements go one way (Qwen no / Gemma
  yes: 382–606 per arm; the reverse: 37–75).
- Absolute accuracy is low. Even the full-data reference is judged correct on only about 17% (Qwen) of held-out
  sentences. A "three quarters" share is therefore about 6–7 absolute points.
- Tables 2, 3 and 5 report only shares. Absolute judged-correct rates for mean and full50 should be in the main text so
  readers can see the scale.
- §10 is `[PENDING]` (main.tex:163), and the human study covers only the Table 3 arms (prereg_followup_experiments.md:59).
  For ARR, a paper whose central measurement instrument is unvalidated and whose validation section is a placeholder
  is incomplete.
- Teacher = judge (Qwen2.5-32B both writes the usage pairs and judges them) is a plausible self-preference channel. I
  checked it: the Qwen-minus-Gemma share gap is similar for Qwen-taught (85 vs 78), Gemma-4-taught (101 vs 95) and
  prior (54 vs 49) arms, so I see no differential self-preference. The paper should report this check.

**W7 [minor→major] Format control (defsent10) and definition control (def10) are each imperfect, more than the paper
quantifies.**
- *def10:* 10 "pairs" per character are mostly duplicates. Among the first ten definition pairs, the median number of
  unique English senses is 2, and 60% of characters have ≤2 (data/definition_pairs.jsonl). The source is a bare
  character. This is an information-poor, format-extreme control.
- *defsent10:* the 39% pinyin-naming figure (pinyin_naming.py:17–18) is an exact toneless-syllable match, so it is a
  lower bound.
  - It misses misromanizations and multi-syllable names in the data: 梢 → "Siao", 屯 → "Zun", 乍 → "Zayu", 蜕 →
    "Tui bian".
  - A looser heuristic (sentence-initial capitalized non-English token + "is/means/refers…") flags up to 57%, with some
    false positives.
- *The pinyin caveat does not explain the format gap.* On sentences whose characters' definitional pairs almost never
  use pinyin (≤20% of pairs), usage still leads definitional sentences by 25 points (Qwen: 0.82 vs 0.57) and 18 points
  (Gemma: 0.77 vs 0.59), n = 1,484 sentence-cells. This supports the authors and is worth adding.

**W8 [minor] "Every zero-data experiment was pre-registered" (main.tex:92) overclaims.**
- The structure-prior nulls (§6.1, 37 comparisons) were not pre-registered.
- The ±3-point equivalence margin was set after results (research_log.md:2225,2280,2376).
- The dictionary prior was selected among 13 variants on split s1 (main.tex:112; App. B).
- The few-shot curve and the forgetting simulation were not pre-registered either.
- Also, the ±3-point margin is 25–46% of the mean rate (research_log.md:2376). It is comparable to half of the
  dictionary prior's own effect (+3–6 points, Table 12). So "equivalent to the mean" would also classify a prior with
  half the definition effect as null. The text should state the margin in share terms.

**W9 [minor] Multiplicity.**
- Table 3 and Table 5 CIs are unadjusted across the 6 arms × 2 judges × 2 subsets. This is acceptable because the
  primary contrasts are pre-stated, but say so.
- The Cantonese case reports one significant cell, Gemma on 3.3B (p = 0.016, 0.037; main.tex:159). It omits that
  NLLB-600M under Gemma was n.s. (10% → 14%/16%; research_log.md:2522–2523), and gives no correction across 4 model ×
  judge cells × 2 conditions. It is labelled "an illustration", but the omitted cells should be stated.

**W10 [minor] Writing metrics.**
- Occurrence-level recall/precision counts a character as correct wherever it appears in the output, regardless of
  word or position (into_zh_analyze.py:20–26; llm_newtok_analyze.py:27–34).
- chrF moves by ≤0.8 points for real data.
- There is no semantic check of written characters (acknowledged at main.tex:171).
- Table 4 has no uncertainty. With 4,000+ emissions at <1% precision this hardly matters for the flooding claim, but it
  does matter for "usage close to real data" (80–85% vs 76–81% on about 200–400 emissions).

**W11 [minor] Smaller code/text mismatches.**
- `pilot_decision.py:118–123` applies the pilot's three-way GO/PARTIAL/NO rule to the confirmation, so
  confirmation_decision.json says `"verdict": "PARTIAL"`. prereg_confirmation.md:18–20 defines a binary
  CONFIRMED/NOT CONFIRMED rule. The outcome is the same, but the label is wrong.
- "24% of judged sentences contain more than one [held-out character]" (main.tex:88, \YMultiCharShare) counts repeated
  occurrences. Only 14.5% of sentences contain more than one *distinct* held-out character (my count over the 2,911
  zsteach sentences), and that is the relevant quantity for clustering.
- Table 5's caption says "n/a = never emitted", but the table prints 0.0% for the never-emitted definition start.
- Split naming: paper s2–s5 correspond to files `_s1`–`_s4`. This is documented only in prereg_followup_experiments.md:6
  and should be in the README.

**W12 [style]** The contamination check (contamination_check.py:44) covers only the Qwen teacher pairs. I ran the same
check on the Gemma-4, no-dictionary and definitional-sentence pairs:

| Pairs | Near-duplicates | Max LCS | Max chrF |
|---|---|---|---|
| Gemma-4 | 0 of 1,514 | 7 | 24.3 |
| No-dictionary | 2 of 1,514 | 10 | — |
| Definitional sentences | 0 of 1,514 | — | — |

The paper should report this, since Gemma-4 is the arm that reaches 101%.

## Checks I ran and their results

| # | Check | Result |
|---|---|---|
| 1 | Table 2 values vs results/recovered_ci.json, pilot_decision.json, confirmation_decision.json | All match. Pilot synth20 0.7999/0.748; confirmation synth10 0.773/0.766; all-8 CIs 72.3–90.3 / 71.8–86.5. |
| 2 | Table 3 follow-ups vs results/followup_abc.json | Match: defsent 63/58, gsynth 101/95, synthlate 82/78, c-rule mixed (Qwen 4.5 ≥ 3.2; Gemma 3.4 < 3.6), re-judge audit 56/56 equal. Coverage-matched defsent−def10 4.3/5.5 points, synth−defsent 25.6/19.8 points (text says 4–6 and is consistent). |
| 3 | Same sentences across NLLB sizes per split | True for all 4 splits. Character overlap between splits 73–84/258; confirmation∩pilot 227/443 = 51%; selection split ∩ s2–s5 = 69–81 each. |
| 4 | Joint-draw bootstrap (one character resample shared by models and splits) | See W2. Intervals widen by about 20–40%; no stated conclusion flips, but the Qwen gsynth−synth CI reaches 0 and synth−defsent nearly does. |
| 5 | LLM prompt truncation (Qwen2.5-1.5B tokenizer, llm_newtok.examples logic) | real50 34.6%/33.6% of prompts truncated vs synth 0.2–0.4%, def 0%; answers truncated 2.9% for real50. |
| 6 | LLM training logs / meta.json | real50 loss plateaus at 2.6 (1.5B) and 4.0 (7B); 7B loss about 2× the 1.5B loss on every arm; real50 has 4,539 steps vs 927. |
| 7 | LLM breakage counts (llm_newtok.json) | gloss 1/4, def10 4/4, synth10 4/4, gloss_synth10 4/4, real50 3/4. Gate passed (Qwen +13.1, Gemma +20.2 points). Reading-transfer rule (1) true; rule (2) false. Reported correctly except real50's breakage. |
| 8 | NLLB writing arms (into_zh_summary.json, train_into_zh.py modes) | No trained-definition arm. Table 4 ranges match (e.g. prior precision 0.25–0.54%, synth 80–85%, few50 76–81%). |
| 9 | Judge agreement on follow-up arms | κ 0.43–0.47; Gemma 2–2.5× more lenient; disagreements strongly one-directional. No differential self-preference for the Qwen teacher. |
| 10 | Near-duplicate check for Gemma-4 / no-dict / defsent pairs | Clean (W12). |
| 11 | def10 sense diversity | Median 2 unique senses among 10 pairs; 60% of characters have ≤2. |
| 12 | defsent pinyin naming | Exact-match 39% is a lower bound (looser heuristic up to 57%). Gap vs usage persists on low-pinyin characters (+25 Qwen / +18 Gemma). |
| 13 | Multi-character sentences | 23.4% have >1 marked occurrence; 14.5% have >1 distinct held-out character. |
| 14 | audit_v8/v9/v10 reports | 0 flagged items each. These audits check number reproduction and data leakage, not the design issues above. |

UNVERIFIED:
- Whether the "two splits fixed in advance" for the dictionary prior (s2, s3) were fixed before any s2/s3 result
  existed.
- Table 1 / §5 numbers (outside my focus).
- The Cantonese numbers beyond the research log.
- Whether the NLLB 128-token truncation affects the full50 reference disproportionately, as in the LLM. Real pairs are
  longer, so it may, but I did not tokenize them with NLLB.
- Reproducibility of the Gemma-4 teacher environment (src/llm_generate.py needs a separate vLLM environment).

## Questions for the authors

1. Can you add def10_mean / defsent10_mean / nodict10_mean to the English→Chinese writing experiment, and a calibrated
   (norm-rescaled or logit-biased) version of the swapped priors? Without these, how do you separate "definitions cannot
   be written" from "untrained rows cannot be written"?
2. Will you recompute the pooled CIs with one character draw shared across models and overlapping splits, and report
   training-seed variance (2–3 seeds) for the Table 3 arms?
3. For the LLM experiment, will you rerun real50 without left-truncating the chat template (truncate the source text, or
   raise MAX_LEN) and with a step-matched schedule? Why is Qwen2.5-7B's loss about twice the 1.5B loss on every arm?
4. Why does the abstract headline the all-8 pooling (which includes the post-hoc selection cells) rather than the
   confirmation run alone, and why does the text call the confirmation characters "fresh" when half of them were in the
   pilot?
5. What are the absolute judged-correct rates for mean and full50 per cell? Will they appear next to Tables 2, 3 and 5?
6. When will the human evaluation be complete, and what result would lead you to retract the usage-over-definitions
   claim?
7. Was the ±3-point equivalence margin fixed before the structure results? What share of the full-data gain does it
   correspond to?

## Overall assessment

This is a careful, self-critical empirical study with a clean core comparison. The NLLB reading result is pre-registered,
mechanism-matched, replicated over a second teacher, and survives every robustness check I ran, including a stricter
bootstrap: usage-trained rows recover substantially more of the real-data gain than definition-based rows, and parts
recover nothing. My concerns are about the claims built around that core:
- The writing claim compares trained with untrained rows (W1).
- The LLM section's shares rest on a reference trained with a truncation bug and a recipe that does not converge, and its
  writing test fails its own validity criterion (W3).
- The intervals ignore cross-cell dependence and seed variance (W2, W4).
- The abstract headline mixes selection and confirmation cells (W5).
- The only measurement instrument is two moderately agreeing LLM judges, with the human study pending (W6).

None of these is fatal, and most can be fixed with modest compute: one writing run with trained-definition arms, an LLM
rerun, two seeds of the Table 3 arms, and a re-bootstrap. As submitted, the reading result is sound enough for Findings;
the writing and LLM claims need the fixes above, and the human evaluation must be in the paper, before main-conference
acceptance.

## Scores

- **Overall: 3 / 5** (Findings; main conference if W1, W3 and W6 are resolved)
- **Soundness: 3 / 5** (core reading result well supported; writing and LLM claims have design gaps)
- **Confidence: 4 / 5** (I read the code and re-ran the key analyses; I did not rerun training or judging)
