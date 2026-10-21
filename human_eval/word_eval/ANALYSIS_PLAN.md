# Word-level check: analysis plan (fixed 2026-10-07, before any annotation)

Scoring, decided in advance:
- **Primary:** yes = 1, partly = 0.5, no = 0. Per system: mean score over items.
- **Strict (secondary, reported alongside):** partly = 0 (only "yes" counts).

Comparisons (NLLB-3.3B; systems unblinded via key.csv):
- Fix (lora_mean_cjk) vs pinyin + LoRA (lora_selpinyin), and fix vs untouched (unk), separately for name items and
  content items: paired sign test on per-item scores, Holm over these 4 tests. Seen items only (n ≈ 40 per type).
- Unseen rows (10 names + 10 content words): descriptive only, no tests.
- Metric validity: share of content rows with target_ok = yes; agreement between the automatic content-word metric
  and the judge's yes/no for the fix's output (raw agreement and Cohen's kappa, partly counted as no).

Inter-annotator agreement:
- A second annotator (native Chinese speaker if possible) labels rows 1–30 (row order is already random).
- Report Cohen's kappa (linear-weighted, ordinal no < partly < yes) on the A/B/C correctness labels for those rows,
  and raw agreement.

Interpretation rule (added 2026-10-07, still before any annotation):
- A non-significant comparison is reported with its counts and described as underpowered for equivalence
  (~40 items per category); it is never described as a tie. In particular, no claim that the fix and pinyin are
  equal on names can come from this test.
- Rows 1–30 (second-annotator overlap) were checked to mix categories: 14 name-seen, 12 content-seen, 3 name-unseen,
  1 content-unseen.

Amendment (2026-10-09, before any annotation): three annotators, all 100 rows each.
- Annotators: one Malaysian (L1 to be recorded in proficiency.md) and two American L2 speakers who learned Mandarin in
  Taiwan (traditional script). Dictionary use is allowed; a traditional-script column is provided. Proficiency is
  recorded before annotation and reported in the paper.
- Primary label per item and system: majority of the three (yes/partly/no); ties (all three differ) count as partly.
  Primary score: majority label with partly = 0.5. Strict score (partly = 0) reported alongside.
- Agreement: Fleiss' kappa (3 categories) and Krippendorff's alpha (ordinal, no < partly < yes) over all three;
  pairwise linear-weighted Cohen's kappa. Sensitivity: results with the native/heritage annotator alone, and with the
  two L2 annotators alone, reported in an appendix.
- The rows 1–30 overlap design above is superseded (everyone does all rows). Tests and the equivalence rule unchanged.

Amendment 2 (2026-10-12, before any annotation): zero-data extension, items 101–150 (items_zerodata.csv /
key_zerodata.csv). NLLB-3.3B, characters with no training data; systems: mean init, weighted mapped gloss:pinyin 2:1,
pinyin init. Same labels, majority vote and scoring as above. Tests: weighted prior vs mean and pinyin vs mean,
separately for the 25 name and 25 content items (paired sign test on per-item scores, Holm over these 4 tests).
With 25 items per type these are powered only for large effects; non-significant results are reported with counts
and never as ties. Also: agreement between the LLM judge (Qwen2.5-32B) and the human majority on these items.

Amendment 3 (2026-10-14, before any annotation; the packet had not been sent):
- **Systems:** Qwen2.5-7B-Instruct zero-shot is added as a fourth output (D). Output positions were re-randomized per row; the 100 items are unchanged (same selection, same order). Old files are kept in v3_backup/.
- **Zero-data items 101–150 are withdrawn** from this study, moved to ../word_eval_paperB/, and will be redesigned with adequate power for the separate dictionary-prior study. Amendment 2 no longer applies here.
- **Judge calibration (new, primary for the paper's use of LLM judges):**
  - Both LLM judges (Qwen2.5-32B-Instruct, Gemma-2-27B-it) are re-run on exactly the spans the annotators see (the 【】 marking of items.csv), on all 400 item x system cells. Script: src/judge_human_items.py; results/judge_human_items*.csv.
  - Human label for calibration: majority label with partly = no (strict) and, as a sensitivity check, partly = yes.
  - Reported per judge: agreement, Cohen's kappa, judge precision and recall against the human label. Calibration is shown separately for name and content items.
  - Per-system human vs judge rates. Self-preference check: for Qwen vs the NLLB fix, (judge rate - human rate) compared with a paired bootstrap over items.
- **Tests:** the four pre-registered tests (fix vs pinyin+LoRA, fix vs untouched; names and content separately; Holm over 4) are unchanged. Qwen vs fix is reported descriptively, without a test.

Amendment 4 (2026-10-18, before any annotation; the packet had not been sent):
- **Zero-data block (rows 101–160, items_zerodata.csv / key_zerodata.csv).** NLLB-3.3B, held-out characters with no training data (split seed 0).
  - 30 name items and 30 content-word items, on sentences not used in rows 1–100.
  - Four systems, shuffled A/B/C/D per row: mean, radical (structure), mapped gloss (meaning) and pinyin (sound) initializations.
  - Same labels, majority vote and scoring as rows 1–100. Annotators are asked to do both files.
- **Purpose, stated before annotation.** The block is too small to test the 3–6 point differences of the paper's zero-data section, so its primary use is judge calibration on zero-data outputs.
  - Calibration: the LLM judges are re-run on exactly these marked spans; per-system judge-vs-human agreement, precision and recall.
  - Secondary, a sign check with three paired sign tests on per-item majority scores, Holm over the three:
    - mapped gloss vs mean on content items;
    - pinyin vs mean on name items;
    - radical vs mean on all items.
  - A null here is reported with its counts and never as a tie.
- Script: src/analyze_human_eval.py (zero-data block added); judges on these spans: src/judge_human_items.py.

Amendment 5 (2026-10-19, before any annotation; the packet had not been sent):
- **Zero-data block systems changed** to match the paper's final method. Systems are now: mean, radical (structure), static mapped first gloss (the earlier meaning prior), and the encoder-read full entry + pinyin (the paper's recommended prior).
  - The pinyin-only arm is dropped; the sound effect is tested by the pinyin + LoRA arm in rows 1–100.
  - Same 60 items and sentences; output positions re-randomized.
- **Sign tests (secondary; replace amendment 4's three).** Paired sign tests on per-item majority scores, all 60 items, Holm over three:
  - encoder entry + pinyin vs mean;
  - encoder entry + pinyin vs static first gloss;
  - radical vs mean.
- Calibration (primary) unchanged: both judges re-run on these exact spans and outputs.

Amendment 6 (2026-10-20, before any annotation; the packet had not been sent):
- **The zero-data block (rows 101–160) is calibration only.** It shows two outputs per row: mean and the recommended prior (dictionary entry + pinyin). The radical and static-gloss arms are dropped. Same 60 items and sentences, and the same outputs for those two systems; positions re-randomized (A = mean in half the rows).
- **The amendment-5 sign tests are withdrawn.** Sixty items cannot detect differences of 4–6 points, so the block is not used to compare priors. We report per-system human scores descriptively.
- **Calibration (primary) for this block:** each judge's agreement, Cohen's κ, precision/recall and judge vs. human rate, per system, on the zero-data cells (`calib_<judge>_<mode>_zerodata`, `rate_<judge>_<system>`).
- Annotator load drops from 640 to 520 judgements (about 2.5–3 hours).
- **Amendment 6b (same day, before sending): differential judge error.** For each judge, per item, error = judge label − human strict label. We report the mean of err(x) − err(y) with a bootstrap 95% CI for: fix vs untouched and fix vs pinyin + LoRA (rows 1–100), and dictionary entry + pinyin vs mean (rows 101–160). A CI that includes zero means the judge's difference between those systems is not biased by system-dependent error, even if its absolute rates are. This is how the zero-data block supports the judged zero-data gains without a powered human comparison.
