# Out-of-vocabulary Chinese characters in pretrained MT: a Zh->En benchmark

1989 sentences from WMT20, WMT21 and FLORES+ dev/devtest (Zh->En) that contain at least one character mapped to
`<unk>` by NLLB-200, M2M-100 or opus-mt-zh-en (1914 affected for NLLB). Each line lists the out-of-vocabulary
characters per model, name targets (romanized reference words containing an unknown character's reading) and
content-word targets (CC-CEDICT glosses of the word containing an unknown character that occur in the reference),
and whether each target occurs in the mined WMT19 training pairs used in the paper.

License and terms of use (checked 2026-10-17):
- Our annotations (unknown-character lists, name targets, content-word targets, and the human labels once added) are
  released under CC BY-SA 4.0, matching the share-alike sources they are derived from.
- FLORES+ sentences (origin = flores_dev / flores_devtest): CC BY-SA 4.0 (FLORES+ license).
- WMT20/WMT21 news test sentences (origin = wmt20 / wmt21): per the WMT20/WMT21 translation-task pages, "the data
  released for the WMT news translation task can be freely used for research purposes"; please cite the WMT20/WMT21
  overview papers (Barrault et al. 2020; Akhbardeh et al. 2021). For other uses, consult the original data owners.
  These rows are therefore for research use only.
- Content-word targets use CC-CEDICT glosses (CC BY-SA 4.0).
Known issue: a hand check of name targets that are also English words found false positives for the words American, Basin, Buying, China, Chinese, Mozambique, One, Police, Shanghai; the paper reports that removing them changes no name rate by more than about one point.
[PENDING: human word-level labels]

## Scoring a system

    python score.py my_outputs.txt          # one English line per benchmark row, same order (1,989 lines)
    python score.py my_outputs.jsonl        # {"id": ..., "hyp": ...} per line, any subset of ids

This reports name recovery and content-word recovery, overall and split by whether the target occurs in the mined
WMT19 training pairs. The matching rules are exactly those of the paper; `score.py` reproduces its Table 1 numbers
(e.g. NLLB-3.3B with new embeddings + LoRA: names 52.6%, content words 71.5%). Targets are defined for the characters
NLLB-200 cannot read, so other systems are scored on the same targets.

## Fields

| field | meaning |
|---|---|
| `id`, `origin` | row id; source test set (`wmt20`, `wmt21`, `flores_dev`, `flores_devtest`) |
| `source`, `reference` | Chinese source sentence (Simplified) and English reference |
| `unknown_chars` | per model (NLLB-200 600M/3.3B, M2M-100 1.2B, opus-mt-zh-en): characters the tokenizer maps to `<unk>` |
| `name_targets` | capitalized reference words that segment fully into pinyin syllables, one of which is a reading of an unknown character; `in_training_pairs` |
| `content_targets` | per unknown character outside a name: the longest non-name CC-CEDICT word containing it (`word`), its glosses that occur in the reference (`glosses`), `in_training_pairs` |

## Datasheet

- **Motivation.** Measures what closed-vocabulary MT models lose on Chinese characters outside their vocabulary, on
  the words those characters belong to, rather than with sentence-level metrics that barely move.
- **Composition.** 1,989 Zh->En sentence pairs (1,914 affected for NLLB-200). Selection is by tokenizer coverage only:
  a row is included if any of the four models maps one of its characters to `<unk>`. Sentences found verbatim in WMT19
  training data were removed beforehand.
- **Collection and preprocessing.** Sentences come unchanged from the public test sets. Targets are computed
  automatically: pinyin segmentation for names, CC-CEDICT lookup for content words.
- **Known limitations.**
  - Name targets cover only Hanyu Pinyin romanizations. They miss Wade–Giles, Cantonese and conventional English
    forms, and transliterations of foreign names.
  - Toneless matching admits some false positives (see "Known issue" above).
  - Content-word targets require the gloss to appear in the reference, so they skip loose translations, and the known
    character of a two-character word can make a target easier to guess.
  - FLORES+ is translated from English.
- **Intended use.** Research on vocabulary coverage, out-of-vocabulary handling and initialization of new token
  embeddings. Not intended for ranking general translation quality.
- **Maintenance.** Versioned with the paper's code; corrections will be released as new versions with a changelog.

