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
