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
