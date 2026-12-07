# Pre-registration: the two reviewer-suggested experiments + writing replication (2026-12-07, before any run)

Context: notes/framing_comparison.md (independent reviewer favoured the "parts, definitions or usage?" framing and asked for
these two experiments). Both models (NLLB-600M, NLLB-3.3B), pilot splits _s1 and _s2.

## A. Writing test for other initialization families (+ replication of the writing result on a second split)
English -> Chinese, src/train_into_zh.py zs mode: rows trained on the zero-data data; after training, the held-out rows are
swapped to each initialization in turn and the held-out sentences translated. Families (rows from zs_inits.pt /
zs_rich_inits.pt): structure (radical, pred_struct, pred_glyph), sound (pinyin), definition (gloss = mean of the gloss's
subword embeddings, gloss_mapped, gm_full_ctx_py = recommended prior), plus mean. Split _s1 is rerun (row files were not
saved) and _s2 added; on _s2 also synth (20 LLM pairs, prior start) and few50 (every real pair), replicating the writing
result. Not available on these splits and therefore not tested: the FOCUS-style gloss-neighbour prior.
Measures (src/into_zh_analyze.py): recall / precision of the held-out characters, number of emissions, chrF.
Pre-stated reading: an initialization "breaks generation" if its precision is below 10% (real data: ~80%) or chrF drops by
more than 1 point against mean; "judge on generation" generalizes if this holds for at least one non-definition family.

## B. Matching information and mechanism (reading, zh -> en)
All three arms start from the mean (no prior) and train on 10 pairs per held-out character, the same recipe as the pilot:
- synth10_mean: LLM-written examples WITH the dictionary entry in the prompt (the pilot's teacher pairs, first 10);
- nodict10_mean: LLM-written examples WITHOUT the dictionary entry (same prompt minus the entry, same model and filters);
- def10_mean: the dictionary entry through the same training path: pairs (the character alone -> one CC-CEDICT sense),
  cycling through the senses to 10 pairs; characters without an entry get no pairs (as for the dictionary prior).
Judged with both judges against mean, the prior (gm_full_ctx_py) and full50; pooled recovered shares as in the pilot.
Pre-stated comparisons: (1) synth10_mean vs nodict10_mean: does the dictionary in the prompt matter? (2) def10_mean vs
synth10_mean: same mechanism, definition-only vs usage sentences; (3) def10_mean vs gm_full_ctx_py: definition trained vs
initialized. Interpretation fixed now: if nodict10 >= def10 and synth10 > def10 (pooled, both judges), the gain comes from
usage, not from the dictionary's information; if def10 ~ synth10, the training path, not usage, is what matters.

## Addendum (2026-12-07, after the results; NOT pre-registered, descriptive only)
Audit v9 found the arms cover different numbers of held-out characters (def10 228-237 of 258; synth10 249-251; nodict10
243-249), because characters without a CC-CEDICT entry, or whose teacher answer was filtered out, get no pairs. To check
that the B ordering is not a coverage artifact, src/coverage_matched.py recomputes the pooled shares on the sentences
whose marked held-out characters all have at least one pair in all three arms, and gives character-clustered 95% CIs (as
in src/recovered_ci.py) for the pooled shares and the three pre-stated contrasts, on all sentences and on the matched
subset. Decided before looking at the matched numbers; reported as a robustness check, not as a test.
