# Pitch: reframing "Drawing Legs on a Snake" around the dictionary prior (draft, 2026-12-05)

**Purpose.** Decide whether the paper has an angle worth a human evaluation and one more experiment. The current
version reviews at about Findings level (neutral reviews: Overall 3, Soundness 3.5, Excitement 3). A human evaluation
would mainly raise Soundness; Excitement is the binding constraint. This note proposes a framing that might raise it,
and the single demonstration it would need. No experiments have been run for it. Every number below is already in the
paper's SSOT (`results/ssot.json`).

## The problem with the current framing

The paper reads as "how to patch NLLB for Chinese characters it can't read". Reviewers then ask who needs this:
- A small byte-fallback LLM beats every remedy into English (Qwen2.5-1.5B judged correct on 31.1% vs 26.9% for the
  best fix on NLLB-3.3B).
- A model that already covers the characters (MADLAD-400) does about as well as the fix (27.7% judged correct).
- Into low-resource targets the fix helps, but only modestly at the sentence level (-0.4 to +1.6 chrF++).

So the remedy comparison is careful but bounded in interest, and structure being useless is a useful negative result.

## Proposed framing

**One sentence:** a deployed closed-vocabulary model can be taught a token it has never seen, with no parallel data,
from a dictionary entry alone.

**Draft title:** "Drawing Legs on a Snake: Teaching a Pretrained MT Model Characters It Cannot Read, from a Dictionary
Alone" (keep the idiom; the structure result is the "legs").

**Draft abstract (sketch):**
> Closed-vocabulary MT models cannot read many tokens they will meet: NLLB-200 lacks 1,048 of the 3,500 most common
> Chinese characters, affecting 32% of sentences in standard test sets. A new embedding per missing token fixes this
> when parallel data exists, but small corpora leave many tokens with none: with 100k parallel pairs, 15% of the
> missing characters have no training pair and 45% have fewer than five. We show that the model's own encoder can
> read the token's dictionary entry, and a linear map fit on known tokens places it in the embedding space. On
> held-out splits fixed in advance, this recovers about half (49-60%) of the gain that training data would give, with
> no data at all. Simulating missing tokens in models that know them, the same prior closes 14-56% of the gap to the
> original embedding in Chinese and Japanese across three model families, and 91% for German words. Character
> structure, the field's recurring answer, never approaches this ... [human-eval sentence] ... [demonstration sentence].

**Contributions, reordered:**
1. The dictionary prior: method, confirmation on splits fixed in advance, cross-family and cross-language simulation,
   and a pre-registered null (fitting the map to trained rows recovers only 23%).
2. When it matters: how often missing tokens have no data as corpora shrink (the pair-frequency analysis, moved up).
3. Remedies with data (compressed): one embedding per token; pinyin only for names.
4. Structure bounds (the negative result, kept).
5. Benchmark.

**What the current results already support:** points 1-5 above, except one thing: no experiment yet shows the prior
on a *real* setting where it is the only option. Everything zero-data so far is held-out characters from a large
corpus, or simulation. That is the gap a reviewer will name, and the demonstration below fills it.

## The one demonstration it needs (choose one)

**A. Small-corpus fix (recommended; cleanest).** Build the fix from a realistically small corpus: subsample WMT19 to
about 100k pairs, a typical size for a lower-resource pair. Characters left with no pair get either the mean
initialization or the dictionary prior. Evaluate on test sentences containing those characters, both judges, with the
full-corpus fix as the ceiling.
- Shows: in the setting where zero-data tokens are common, the prior recovers X% of the gap. That is a practitioner's
  number, not a held-out simulation.
- Cost: retrain the fix on the subsample (NLLB-600M and 3.3B, a few GPU hours each with the existing pipeline), then
  inference and judging. About 1-2 days of compute, mostly reusing code. Low risk: the method is unchanged.

**B. Cantonese's own characters.** Of the 368 unknown characters in the Cantonese FLORES sentences, 136 never occur in
the Mandarin sentences and 27 of those have no training pairs even after conversion. Use a Cantonese dictionary for
those.
- Shows: a real variety with its own characters and almost no parallel data. The most vivid story.
- Risks: only 27 characters, so very little statistical power; needs a Cantonese dictionary with English glosses
  (licence and offline availability unchecked); Cantonese evaluation is harder to judge.
- Cost: similar to A, plus dictionary work. Better as a short qualitative section than as the headline.

**C. (Not recommended now) Japanese or another script with a real gap.** NLLB covers almost all kanji (only 2% of
Japanese FLORES sentences are affected), so there is no real Japanese gap to fix.

## What reviewers will still push on

- **Novelty against prior work:** predicting embeddings from dictionary definitions (Hill et al. 2016; Bahdanau et al.
  2017), and vocabulary initialization (WECHSEL, FOCUS). The differences are within-model, a per-token encoder
  reading, and an MT evaluation with a matched full-data reference. **A literature check for 2024-2026 work on
  definition-based or dictionary-based token initialization is required before committing; it has not been done.**
- **"About half" is honest but not dazzling.** The framing must sell it as half of what data gives, for free, not as a
  replacement for data.
- **LLM judges:** the human evaluation answers this. Under this framing it should calibrate the judges on zero-data
  outputs, not only remedies, which argues for enlarging the zero-data block (the 60 items can only rule out gross
  judge bias; about 300 more one-annotator pairs, roughly 2.5 hours, would tighten it).

## Honest expectations

No change guarantees three reviewers at 3.5; reviewer noise alone spans about a point. With this framing, demonstration
A, and a human evaluation that backs the judges, I would expect a real chance at main and a near-certain Findings. Without
the demonstration, the reframing alone probably moves Excitement little, because the strongest new claim would rest on
simulation.

## Questions for Isaac and Eric

1. Is "a token from a dictionary alone, no parallel data" exciting enough to be the paper's main claim?
2. Is demonstration A worth 1-2 days of compute after the thesis pause, or should the paper go out as a Findings-level
   preprint now (after the lab workshop)?
3. If yes, should the human evaluation's zero-data block be enlarged to match the new emphasis?
4. Timing: Jan 4 is too soon for A plus a human eval while paused, so the realistic target is the following ARR cycle.
