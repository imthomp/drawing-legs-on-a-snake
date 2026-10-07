# Review: subchar-mt — persona: reproducibility-reviewer

---

## Summary

The paper argues that for pretrained Chinese MT models, the real problem is characters that map to `<unk>`, and that the fix is to add trained embeddings for them. With these embeddings, NLLB-3.3B correctly translates 47–53% of names containing such characters, against 16% without, and the gain holds across four models. It also argues that sub-character decomposition does not help, whether used to initialize the new embeddings, applied selectively to unknown characters, or used as the whole input representation. Probing and erasure experiments show that radical identity is already decodable from the encoders but give no evidence that translation depends on it.

## Assessment From Your Perspective

The decomposition grid (§5, Tables 2 and 4) is the best-specified part of the paper. Table 9 gives the LoRA rank, alpha, dropout, target modules, learning rate, batch size, epochs, maximum length and the exact seeds. Table 10 lists the bootstrap resamples, how p-values are computed, and four Holm families. The verbatim judge prompt in Appendix A is welcome. I checked several in-text claims against the tables and they agree: 72/72 and 69 significant, "4 of 6 cells worse than byte and random", the 0.33–0.52 range, and the LoRA+new-embedding minus LoRA-alone differences in COMET and MetricX. So the bookkeeping that is on the page looks careful. The trouble is that much of what drives the headline results is not on the page.

**The coverage fix (§4) is the paper's main contribution and is the least reproducible part.** Section 4 describes it in about six lines (130–139):

- **Training settings.** Nothing says how the new rows are trained. Table 9 reads as the decomposition-grid configuration: 5 epochs at batch size 4, which would be roughly 200k steps on 163,651 mined pairs. It is unclear whether the coverage fix uses those settings, a separate embedding learning rate, early stopping, or the "validation 100" split.
- **Seeds.** Table 1 does not say whether it reports one run or a mean of 5 seeds. Line 100 says fine-tuning uses 5 seeds but does not say this covers the "new embeddings only" condition.
- **Initialization.** The default initialization (mean of all characters) appears only in passing in §5 (line 180). It is not clear whether "all characters" means all CJK tokens, all vocabulary entries, or something else.
- **`<unk>` routing.** "Route each `<unk>` span to the new rows" (line 131) is ambiguous for SentencePiece. Consecutive unknown characters can collapse into one `<unk>` piece, and an unknown character can sit inside a piece with known characters. The alignment back to source characters, which is what makes routing possible, is not described.
- **What counts as a character.** "27,584 CJK characters" matches CJK Unified Ideographs plus Extension A, but the paper never says so. It also never defines what "has a token for" means: a standalone single-character piece, or occurrence in any piece. The 3,719 / 4,944 / 6,504 coverage counts depend on that definition.
- **Mining.** "At most 50 per character" (line 135) does not say how the 50 are chosen (random with a seed, first-found, or length-filtered). It does not say which WMT19 Zh–En corpora were mined (CWMT, UN, News Commentary, WikiTitles), or how "evaluation sentences excluded" was matched (exact or normalized). The mined-set size is given only for NLLB, not for opus-mt or M2M.
- **Characters with no training data.** It is not reported how many test-time unknown characters have no mined training pairs and so keep their initialization.

**Name recovery drives the abstract (16% → 47%), but its definition is one sentence long** (Table 1 caption, lines 478–479: "reference words that romanize the unknown character and are reproduced exactly"). To reimplement it one needs to know:

- which romanizer is used, and how heteronyms (multi-reading characters) and tones are handled;
- how a reference word is aligned to a character, given that reference translations are not character-aligned;
- whether matching is case-sensitive and how hyphenated or multi-syllable names ("Gannan", "Xue Zhaofeng") are tokenized;
- whether a translated rather than romanized rendering counts (the example "southern Jiangxi" on line 166 suggests the authors think it should, but the metric as described would not credit it);
- whether the 753 targets are occurrences or types.

The significance test for name recovery is also undefined. §3 says bootstrap "over sentences", but names cluster within sentences, and it is not stated whether resampling is by sentence or by target. As described, an independent group would get a different denominator and a different percentage.

**The decomposition representations are named but not defined.** These choices decide how large the 0.33–0.52 cost is:

- Radicals: which IDS/decomposition source, and decomposed one level or recursively?
- Cangjie and Wubi: which code tables and versions?
- Pinyin: with tones, and which romanizer?
- Byte: UTF-8 bytes rendered as what tokens?
- Random index: indices into which vocabulary, and is the mapping fixed per character or redrawn?
- Morphemes: which segmenter?
- SentencePiece: what vocabulary size, and trained on what data?

Above all, the paper never says whether these symbols go through the pretrained tokenizer unchanged or get new embedding rows, and if so how those are initialized. For Qwen zero-shot, the translation prompt and the way non-character inputs are presented to the model are not given (only the judge prompt is). No decoding settings (beam size, maximum output length, sampling) are reported for any MT system.

**Some results depend on choices whose effects are not shown.**

- Raw-character COMET for NLLB-600M falls from 0.795 at 250 pairs to 0.775 at 1,000 pairs, below the zero-shot 0.789 (Table 4). That points to over-training under the fixed 5-epoch, no-model-selection recipe. The representation comparison at 1,000 pairs (Table 2) is made in that regime, and representations the model has never seen may need a different budget than raw characters.
- The 128-token truncation is checked only for zero-shot (footnote 2). The fine-tuned cells, which are the basis for "0.33–0.52", are not checked.
- The newstest2018 test set of 500 sentences (line 108) and the 50/250/1,000 training subsets have no stated selection procedure. Nor is it stated whether the subsets vary by seed. The "pool 2,900" in Table 9 is never explained.
- For the Zh→Ja replication (Table 6), the source of the training pairs is not given.

**The probing and erasure section (§6) is also underspecified:**

- how an isolated character is encoded: language tags or special tokens, multi-piece characters, pooling;
- probe regularization;
- the radical label source (e.g., Unihan kRSUnicode) and whether rare radicals are filtered;
- the rank of the projected subspace;
- how many random subspaces and label shuffles were drawn;
- which sentences Figure 1 is scored on.

The text's transfer range "18.0%–20.8%, 4.2–5.5 times majority" (lines 262–263) matches only the "-excl" rows of Table 7 (the full transfer column spans 17.2%–22.0%). The majority baseline behind the ratios is not reported in Table 7, and "-all"/"-excl" are never defined. Finally, the "five" LLM tokenizers checked (line 128) and the Aya and Qwen judge checkpoints (Table 5) are not named.

## Most Serious Issue

From the paper as written, the headline result cannot be reproduced. That result is NLLB-3.3B name recovery rising from 16% to 47% (frozen) or 53% (LoRA), the number in the abstract and contribution (1). The intervention and the metric are both underspecified.

For the intervention, the paper gives no training configuration for the new embeddings (learning rate, steps or epochs, which parameters train, seeds, run-to-run variance). It also does not explain how `<unk>` spans are split and aligned to characters, how the at-most-50 mined pairs are selected and from which corpora, or what the default initialization is.

For the metric, the definition of name recovery is a single caption sentence. It leaves open the romanization scheme, how reference words are aligned to characters, the matching rules, and the unit of resampling for significance. Each of these choices could move the 16%/47% figures, and the denominator (753 targets) by several points. Because the sentence-level metrics show only small gains (+0.008/+0.009 COMET), almost all of the paper's evidence for "coverage is the bottleneck" rests on this one metric.

The promised code release would address much of this, but the paper itself should be enough to reimplement its central claim. A one-column appendix with the coverage-fix configuration and a precise definition of name recovery, ideally pseudocode, is needed.

## Questions for the Authors

- What are the exact training settings for the new embedding rows in the "new embeddings only" and "LoRA + new emb." conditions? Please give the learning rate (shared with LoRA or separate), number of steps or epochs on the 163,651 pairs, stopping criterion, and number of seeds. Are the Table 1 numbers single runs or means, and what is the seed-to-seed spread in name recovery?
- Please define name recovery precisely:
  - How is a reference word linked to an unknown character, and which romanizer is used? How are heteronyms and multi-syllable names handled?
  - Is matching exact and case-sensitive?
  - Are the 753 targets occurrences or types?
  - Is the bootstrap resampled by sentence or by target?
  - How many test-set name targets also appear verbatim in the mined WMT19 pairs (for example via WikiTitles)?
- For each decomposed representation (radicals, Cangjie, Wubi, pinyin, byte, random index, morphemes, SentencePiece):
  - Which resource or tool produced it?
  - Is decomposition one level or recursive?
  - Are the resulting symbols tokenized by the existing tokenizer or given new embedding rows, and if new rows, how are they initialized?
  - For Qwen zero-shot, what translation prompt was used?
- Why does raw-character NLLB-600M fall below zero-shot at 1,000 pairs (0.775 vs. 0.789)? Would the representation ranking survive a recipe with validation-based model selection, and a check of the 128-token truncation on the fine-tuned cells (not only zero-shot)?

## Recommendation Impact

This issue would not, by itself, flip the paper to reject. Nothing I found suggests the results are wrong. The in-text numbers I checked agree with the tables, and the controls (LoRA with `<unk>` kept, random-index and byte baselines, shuffled-label erasure) are well chosen. But as submitted, an independent group could rerun the decomposition grid only approximately, and the coverage fix and name-recovery metric not at all. Those carry the paper's main positive claim. From a reproducibility standpoint I would score the paper borderline until the authors commit to an appendix that fully specifies the coverage-fix training, the `<unk>` routing, the mining, the name-recovery metric and the decomposition encodings, and until the code URL is real. With those additions, which fit in an appendix, the issue goes away and I would support acceptance.
