# Paper B plan (drafted 2026-10-17, after the forgetting pilot: GO)

Working question: how do you initialize a token you have no training data for? Claim to test: a dictionary entry,
the gloss mapped into the model's embedding space by a linear map fit on known tokens, is a usable prior across
models and languages. Sound helps only for names, and only where the reading is unambiguous. Structure does not help.

## Evidence so far (results/forget_pilot.csv; real-OOV zero-data in main_v4_long.tex)
| setting | mean | mapped gloss | delta [clustered CI] | oracle-gap closed |
|---|---|---|---|---|
| zh, NLLB-600M, forgetting | 4.5% | 7.2% | +2.7 [1.7, 3.8] | 22% |
| zh, MADLAD-400 3B, forgetting | 4.1% | 7.6% | +3.4 [2.2, 4.7] | 24% |
| ja, NLLB-600M, forgetting (KANJIDIC2) | 4.1% | 8.6% | +4.5 [2.8, 6.2] | 37% |
| zh, NLLB 600M/1.3B/3.3B, real OOV | | weighted 2:1 | +3.5 to +6.0 on all 6 splits | n/a |

Radical and shuffled-gloss controls are null everywhere. Sound is null or harmful except for names on real OOV.

## Needed before submission (target: ARR cycle after Jan 4 unless ready by ~Nov 20)
1. **Breadth beyond CJK.** Forgetting on a non-logographic case where a lexicon exists: rare words or subword-merged
   tokens in a closed-vocabulary model, e.g. forget whole-word tokens in an alphabetic language and initialize from a
   bilingual dictionary gloss. This tests whether the result is about dictionaries, not Chinese.
2. **Stronger baselines.**
   - FOCUS-style overlap init from monolingual fastText neighbours ("zero data" = zero parallel data);
   - variant / traditional-simplified row copy (Unihan);
   - OMP-style transfer from an LLM's embeddings;
   - gloss-in-input, the dictionary analog of pinyin substitution;
   - a learned non-linear gloss->embedding predictor (MLP) vs ridge.
3. **Few-shot curves in the forgetting settings** (0/1/2/5/20 pairs): does the prior's advantage persist, as on real OOV?
   Several seeds this time (statistics reviewer).
4. **Oracle analyses.** Cosine to the true embedding vs. translation gain per character. Which characters benefit:
   gloss quality, polysemy, frequency.
5. **Human evaluation designed for this paper** (the withdrawn zero-data items are in human_eval/word_eval_paperB/).
   Power: ~240 items per comparison for ~7-pt differences (r06), or position it as judge calibration + effect sign.
6. **Second judge (Gemma) on all pilot settings;** character-disjoint splits.
7. **Model families:** add M2M-100 or mBART via forgetting (cheap now that the protocol exists).

## Risks
- Absolute judged rates are low (4–18%); the oracle is only 16–18%. Present gains relative to the oracle gap.
- The forgetting protocol under-samples names (4% name-only), so the names story must come from real OOV.
- Novelty: the vocabulary-extension reviewer called a ridge-mapped gloss "a straightforward application". The
  contribution must be the cross-setting evidence + oracle-gap analysis + baselines, not the map itself.
