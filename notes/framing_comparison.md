# Two candidate framings for the same experiments (2026-12-07)

Both abstracts describe the same results; only the framing differs. All numbers come from the project's results files
(research_log 2026-12-05..07). This file is the input to a blind comparison; the reviewer's verdict is appended below.

## Shared evidence (identical for both framings)

- NLLB-200 cannot read 1,048 of the 3,500 most common Chinese characters (32% of sentences in WMT20/21 + FLORES+ affected).
- One new embedding per unreadable character, model frozen, fixes reading for characters with parallel data (names and
  words); pinyin substitution fixes names only; LoRA without new rows does nothing. A byte-fallback LLM (Qwen2.5-1.5B+)
  beats every remedy into English but is far weaker than NLLB into low-resource targets.
- Character structure (radicals, components, glyphs, phonetic components) gives pretrained models no robust benefit as a
  prior, as components, or for characters without data (31 of 37 zero-data comparisons equivalent within +-3 points).
- Characters with no parallel data (held-out splits, two NLLB sizes, two LLM judges, matched reference = training on every
  real pair):
  - dictionary entry read by the model's own encoder and mapped into the embedding space: about half of the full-data
    gain (49-60% on fresh splits; 54% pooled);
  - a few LLM-written example sentences per character (Qwen2.5-32B, from the dictionary entry): about three quarters
    (pilot 79.99% / 74.8%; confirmation on fresh splits 77.3% / 76.6%, Qwen / Gemma judge), beating the dictionary in
    8/8 cells; two pre-registered >= 80% thresholds were narrowly missed.
- Writing (English -> Chinese): with real data the fix makes NLLB write 38-44% of characters it could not produce
  (from 0%). For characters with no data, LLM-written examples give 15-19% recall at ~80% precision (about half to 60% of
  real data's recall); the dictionary-derived rows alone flood the output (precision under 1%, chrF down by up to 5.3).
- Simulated missing tokens (hiding known tokens) in Chinese, Japanese and German across three model families: the
  dictionary prior closes 14-56% of the gap (91% for German words).
- Cantonese's own characters with no data (49 sentences): same direction, significant only for one model and one judge.
- Breadth: among NLLB-supported languages, letter-level gaps of 5% or more occur in 6 varieties, mostly Chinese-script.

## Framing X

**Teaching a Frozen MT Model Characters It Has Never Seen, With an LLM as Teacher**

Closed-vocabulary MT models that are still widely deployed cannot read many Chinese characters: NLLB-200 lacks 1,048 of
the 3,500 most common, silently dropping them in a third of test sentences, and small parallel corpora leave many of these
characters with no training data at all. We add one embedding per unreadable character to a frozen model and, for
characters without data, let a large language model write a few example sentence pairs from the character's dictionary
entry. On held-out characters across two model sizes, fresh splits and two LLM judges, these examples recover about three
quarters of the gain that real parallel data gives, against about half for a dictionary-based initialization and nothing
for character structure. The same examples teach the model to write the characters when translating into Chinese, at the
precision of real data. The approach combines an LLM's knowledge with a small model's speed and its strength into
low-resource languages, where the LLM itself is far weaker.

## Framing Y

**Parts, Definitions or Usage? What a Pretrained MT Model Needs to Learn a Character It Cannot Read**

When a pretrained translation model meets a token it cannot read, what information lets it learn that token? We study
this on the 1,048 common Chinese characters that NLLB-200 cannot read, comparing three sources for a character it has no
parallel data for: its parts (radicals, components, glyph), its definition (a dictionary entry read by the model's own
encoder), and its usage (a few example sentences written by a large language model). Parts give no robust benefit.
Definitions recover about half of what real data gives for reading, but the same vectors break generation: when
translating into Chinese they flood the output with the character. Usage recovers about three quarters for reading and
teaches the model to write the character at the precision of real data. Simulations that hide tokens a model knows show
that definitions help reading in Japanese and German and across model families too. The results suggest that methods which initialize new
tokens from definitions or subword structure should be judged on generation, not only on reading.

## Reviewer verdict (independent agent, read only this file; 2026-12-07)

- **X:** Soundness 3.5, Excitement 2.5-3, Overall 3 (Findings). Objection: "LLM data augmentation for OOV items applied to
  NLLB"; most exposed to "this is known" (synthetic data + fine-tuning; WECHSEL/FOCUS/OFA; distillation into small MT).
- **Y:** Soundness 3-3.5, Excitement 3.5, Overall 3.5 (borderline main). Objection: parts / definition / usage are not
  information- or mechanism-matched (the LLM writes the examples FROM the dictionary entry, and usage is trained while the
  definition only initializes), so the ranking may reflect LLM knowledge rather than the kind of information.
- **Overclaims flagged:** "at the precision of real data" (the file gave no real-data precision; NOTE: results do have it,
  few50 precision 79-80% vs LLM examples 80-81%, so the claim holds but the number must be shown, with recall); X's
  low-resource-target payoff (untested for zero-data characters); "silently dropping" (32% are affected, dropping not
  shown); Y's "or subword structure should be judged on generation" (only definition rows were tested on generation);
  "definitions help ... too" should say "partially" (14-56%).
- **Recommendation: Y with X's payoff:** keep Y's title and question; add the scale (32%) and the frozen, deployable fix;
  drop the low-resource payoff unless tested; report recall and precision; narrow to definition-based initialization (or
  test the others); state the missed pre-registered thresholds in the body.
- **Experiments it says would most strengthen Y:**
  1. Separate usage from LLM knowledge: examples from the same LLM WITHOUT the dictionary entry; and the dictionary entry
     through the SAME training path (templated or paraphrased definition sentences as training pairs).
  2. Generation test for other initialization families (structure, mean-of-subwords, FOCUS/WECHSEL-style), ideally also on
     one simulated-gap language.
