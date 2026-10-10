# Out-of-vocabulary Chinese characters in pretrained MT: a Zh->En benchmark

1989 sentences from WMT20, WMT21 and FLORES+ dev/devtest (Zh->En) that contain at least one character mapped to
`<unk>` by NLLB-200, M2M-100 or opus-mt-zh-en (1914 affected for NLLB). Each line lists the out-of-vocabulary
characters per model, name targets (romanized reference words containing an unknown character's reading) and
content-word targets (CC-CEDICT glosses of the word containing an unknown character that occur in the reference),
and whether each target occurs in the mined WMT19 training pairs used in the paper.

Licenses: sources/references come from WMT20/21 news test sets and FLORES+ (CC BY-SA 4.0); CC-CEDICT is CC BY-SA 4.0.
Check each upstream license before redistribution. [PENDING: human word-level labels; final license statement]
