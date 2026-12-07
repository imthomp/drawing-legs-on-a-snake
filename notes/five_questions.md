# The five questions (as of 2026-12-05; updated 2026-12-07 with the confirmation and into-Chinese results)

Current framing asks what information helps a frozen translation model learn an unreadable character for reading and writing.
The pilot, confirmation and first writing test inform the draft in `latex/framing_y_draft.tex`. The preregistered
reviewer extensions test additional writing initializations and compare dictionary-guided usage, usage without dictionary
access, and definition-only training. Human evaluation is pending. The earlier pitch is preserved below for context.

## One sentence each

1. **Problem:** Deployed closed-vocabulary MT models like NLLB can't read many Chinese characters (1,048 of the 3,500 most
   common), silently dropping their meaning in about a third of sentences, and many of those characters have no parallel
   data to learn from.
2. **Who cares:** Anyone deploying these models for their speed, cost or language coverage, especially into low-resource
   languages where they beat LLMs, and for small corpora or varieties like Cantonese where the gap is worst.
3. **Prior work:** Sub-character decomposition doesn't help pretrained models, vocabulary-extension methods target
   language-model subwords rather than tokens an MT model can't read, and switching to an LLM is costlier and weaker into
   low-resource languages.
4. **Solution:** Add one trainable embedding per unreadable character, keeping the model frozen, and for characters with no
   data, train it on a few example sentences an LLM writes from the character's dictionary entry.
5. **Evidence:** Across 8 model/split cells and two judges, those LLM-written examples recover about three quarters of the
   gain from real training data (vs about half for the dictionary alone), and they also teach the model to write the
   characters into Chinese at real-data precision; a human evaluation is still pending.

## Longer version

**1. What is the problem?**
Deployed closed-vocabulary MT models (NLLB, M2M-100, mBART, OPUS-MT) can't read many Chinese characters: NLLB lacks 1,048
of the 3,500 most common ones, which touches 32% of sentences in standard Chinese test sets. Each becomes `<unk>`, so its
meaning is silently lost, and with little parallel data many of these characters have no training examples at all.

**2. Who cares, and why is it important?**
Anyone deploying these models because they're fast, cheap or cover many languages. Into low-resource languages NLLB beats
LLMs by a wide margin, so swapping in an LLM is no fix there. The gap is worst where data is scarce: with a 100k-pair corpus,
15% of the missing characters have no training pair and 45% have fewer than five. Real varieties such as Cantonese have
their own characters that Mandarin data never covers.

**3. What have others done, and why is it insufficient?**
- Sub-character input (radicals, components) was built for models trained from scratch; we show it gives pretrained models
  no robust benefit.
- Vocabulary extension (WECHSEL, FOCUS; definition-based embeddings such as DefinitionEMB and CoLLEGe) targets subwords in
  language models, not tokens an MT model literally can't read, and was never tested against a matched full-data reference.
- LLM-generated training data (MT-Patcher, SynOPUS) targets words or sentences for general quality, not teaching a deployed
  model new tokens.
- Switching to a byte-fallback LLM works into English but is costlier and weaker into low-resource languages.

**4. What is the proposed solution?**
One new embedding per unreadable character, training only those rows (the model stays frozen; every unaffected sentence is
unchanged). For characters with no parallel data, an LLM writes a handful of example sentence pairs from the character's
dictionary entry, and the rows are trained on those, starting from the dictionary prior (the entry read by the model's own
encoder and mapped into its embedding space).

**5. How do you know it's a good solution?**
- Pilot (pre-registered): LLM-written examples recover about 80% of what training on every real pair gives (79.99% Qwen
  judge, 74.8% Gemma), against about half for the dictionary alone (54.4% / 48.8%), and beat the dictionary in all 4
  model/split cells, against a matched full-data reference, under two judges from different model families.
- Structure (radicals, components) never comes close.
- Cantonese case study: same direction on a real variety's own characters, but too small (49 sentences) to prove anything.
- Caveats: the pilot missed its pre-registered bar by 0.0001 (formally PARTIAL); the confirmation run on fresh splits and
  the human evaluation must back it up; into-Chinese will show whether the fix also works for writing the characters.

## Update 2026-12-07
- Confirmation on fresh splits (pre-registered, primary 10 examples): 77.3% (Qwen) / 76.6% (Gemma) of the full-data gain,
  beating the prior in 4/4 cells; formally NOT CONFIRMED (bar 80%). Together with the pilot: about three quarters, robustly.
- Into-Chinese: the fix makes NLLB write 38-44% of the characters it could not produce (from 0%); for characters with no
  data, LLM-written examples reach 15-19% recall at ~80% precision (about half to 60% of real data), while the dictionary
  prior alone floods the output and lowers chrF.

## Update 2026-12-07 (evening): reviewer experiments
- Usage, not dictionary information, drives the gain: LLM examples written with no dictionary entry recover 90% / 85%
  of the full-data gain (with the entry: 85% / 78%), while training on the dictionary definitions alone recovers 46% /
  39%, below the encoder-read prior (54% / 49%).
- Only usage-trained rows can be written: every structure or definition initialization floods the output (precision
  < 1%) in all 4 cells, and the LLM-example writing result replicates on a second split.
- Revised one-sentence answer 4: add one trainable embedding per unreadable character, keeping the model frozen, and for
  characters with no data, train it on a few example sentences an LLM writes (a dictionary entry is not needed).
