# Pre-registration: Chuvash letters (2026-12-08, before any code or run; Isaac approved the direction)

## Question
The paper finds that a character's parts do not help a frozen NLLB read a Chinese character it cannot represent, and
usage does. Does this hold for an alphabetic script, where the "part" of an unreadable letter is a readable base
letter (ӑ = а + breve)? This scopes the parts claim: logographic only, or general.

## Setting (fixed now)
- Language: Chuvash (chv_Cyrl), not supported by NLLB. Test: FLORES+ chv_Cyrl devtest (1,012 sentences), into
  English (eng_Latn references). Source language tag: tat_Cyrl (closest supported Cyrillic-script Turkic language;
  fixed in advance, not tuned).
- Models: NLLB-200-distilled-600M and NLLB-200-3.3B, frozen except the new rows (input = output embeddings, tied).
- Unreadable letters: every letter form of the FLORES+ chv devtest that the NLLB tokenizer maps to <unk>:
  ӑ ӗ ӳ Ҫ Ӑ Ӗ Ӳ (7 forms; found 2026-12-08). Each form gets one new row. The tokenizer is given the forms as added
  tokens, so they segment as single tokens.
- Parallel data: alexantonov/chuvash_english_parallel (Hugging Face, CC0-1.0, 204,178 pairs). Pairs whose Chuvash
  side equals a FLORES+ chv dev or devtest sentence are removed (0 exact matches at the time of writing). 1,000 pairs
  are set aside at random (seed 0) as a development set that no arm trains on; nothing is tuned on the test.

## Arms
| name | rows | training data |
|---|---|---|
| unk | none (letters stay <unk>) | none |
| strip | none; input normalized: each form -> its base Cyrillic letter (ӑ->а, ӗ->е, ӳ->у, Ҫ->С, Ӑ->А, Ӗ->Е, Ӳ->У) | none |
| mean | mean of the pretrained rows of the 66 basic Cyrillic letters (А-я, Ёё) | none |
| parts | the pretrained row of the base letter | none |
| usage10_mean | mean start | 10 LLM-written pairs per form |
| usage10_parts | parts start | 10 LLM-written pairs per form |
| real10_mean | mean start | 10 real pairs per form (first 10 containing it, after shuffling with seed 0) |
| full | mean start | every training pair |
Usage pairs: Gemma-4-31B-it (the stronger teacher in the paper), greedy, asked for 20 natural Chuvash sentences that
contain the form, each with an English translation; kept if the Chuvash side contains the form and is not a FLORES+
sentence; first 10 kept. Training recipe as in the paper's zero-data runs (Adam on the new rows only, lr and epochs
of src/train_unk_embeddings.py; 3 epochs for usage10/real10, 1 epoch for full).

## Measures
chrF++ (sacrebleu) and COMET-22 (Unbabel/wmt22-comet-da) on the devtest into English. Recovered share
(arm - mean) / (full - mean) for chrF++. 95% CIs from a paired bootstrap over sentences (1,000 resamples; with 7
letters a character-clustered bootstrap is not possible). Writing (English->Chinese equivalent) is not tested here.

## Pre-stated readings (chrF++, both model sizes required)
1. "Parts help for alphabetic letters" if parts - mean > 0 with CI excluding 0 for both models. If so, the paper's
   parts claim is scoped to logographic characters; if not, it extends to this script.
2. "Usage helps without parallel data" if usage10_mean - mean > 0 with CI excluding 0 for both models.
3. "Parts and usage combine" if usage10_parts > max(parts, usage10_mean) for both models (points only).
Everything else (strip, real10 vs usage10, COMET, 600M vs 3.3B) is descriptive. If full - mean is not positive with
CI excluding 0 for a model, that model's recovered shares are not reported (the fix itself does not work there).

## Amendment before any run (2026-12-08, while writing src/chuvash_fix.py)
- Segmentation: instead of added tokens, the paper's own <unk>-span expansion (unk_embedding_init.encode) maps each
  form inside an <unk> span to its new row, exactly as for the Chinese characters. Same effect, same code path.
- FLORES+ chv dev is not available locally; only devtest matches are removed (0 found).
- prep result: 203,178 training pairs, 1,000 dev; every form has 10 real pairs (Ӳ occurs in only 195 training pairs).
