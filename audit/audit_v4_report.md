# Independent audit v4

## A. Data integrity

test pool: 5955 sentences (raw 5957, in-WMT19 list 2)
  [OK] test pool size: recomputed 5955.0000 vs CovNllbBigHeldN=5955
NLLB-unknown chars in test pool: 865; affected sentences: 1914 (32.1%)
  [OK] affected sentences: recomputed 1914.0000 vs CovNllbBigHeldAffected=1914
  [OK] test-pool unknown chars: recomputed 865.0000 vs ZsTestUnkNllb=865
NLLB single-token CJK (U+4E00–9FFF): 3718  (paper CovNllbKnown=3719; may include Ext-A)
test sentences found verbatim in unk_train_pairs_k50 (163651 pairs): 0
affected test sentences (>=25 chars) contained in / containing a training zh with same 12-char prefix: 0
zero-data nllb-600M: 258 held-out chars, 133304 training pairs, pairs containing a held-out char: 0
zero-data nllb-3.3B: 258 held-out chars, 133304 training pairs, pairs containing a held-out char: 0
zero-data nllb-1.3B: 258 held-out chars, 133304 training pairs, pairs containing a held-out char: 0
zero-data nllb-600M_s1: 258 held-out chars, 134500 training pairs, pairs containing a held-out char: 0
zero-data nllb-600M_s2: 258 held-out chars, 135001 training pairs, pairs containing a held-out char: 0
zero-data nllb-3.3B_s1: 258 held-out chars, 134500 training pairs, pairs containing a held-out char: 0
zero-data nllb-3.3B_s2: 258 held-out chars, 135001 training pairs, pairs containing a held-out char: 0
zero-data nllb-600M_hant: 145 held-out chars, 132456 training pairs, pairs containing a held-out char: 0
zero-data nllb-3.3B_hant: 145 held-out chars, 132456 training pairs, pairs containing a held-out char: 0
600M and 3.3B use the same held-out set: True; held-out chars all NLLB-unknown in test: True
  [OK] held-out chars: recomputed 258.0000 vs ZsHeldNllb=258
few1: +258 pairs; pairs per held-out char min 1 median 1 max 3; chars below min(n, available): 0
few2: +516 pairs; pairs per held-out char min 2 median 2 max 6; chars below min(n, available): 0
few5: +1285 pairs; pairs per held-out char min 5 median 6 max 16; chars below min(n, available): 0
few10: +2559 pairs; pairs per held-out char min 8 median 11 max 27; chars below min(n, available): 0
few20: +5075 pairs; pairs per held-out char min 8 median 22 max 50; chars below min(n, available): 0
few50: +12281 pairs; pairs per held-out char min 8 median 53 max 133; chars below min(n, available): 0
  [OK] few50 added pairs: recomputed 12281.0000 vs FSFiftyAdded=12281
pairs in main k50 data containing a held-out char: 30347 (removed for zero-data: 30347)
alignment nllb-600M/unk: n=1914 overlap own 0.523 vs shifted-by-one 0.198
alignment nllb-600M/lora_mean_cjk: n=1914 overlap own 0.547 vs shifted-by-one 0.200
alignment nllb-600M/qwen: no prediction file
alignment nllb-3.3B/unk: n=1914 overlap own 0.562 vs shifted-by-one 0.205
alignment nllb-3.3B/lora_mean_cjk: n=1914 overlap own 0.575 vs shifted-by-one 0.202
alignment nllb-3.3B/qwen: n=1914 overlap own 0.639 vs shifted-by-one 0.227
seeds nllb-600M/lora_unk: identical outputs vs seed0: 0.190, 0.205
seeds nllb-600M/lora_selpinyin: identical outputs vs seed0: 0.184, 0.176
seeds nllb-600M/mean_cjk: identical outputs vs seed0: 0.276, 0.275
seeds nllb-600M/lora_mean_cjk: identical outputs vs seed0: 0.119, 0.118
seeds nllb-3.3B/lora_unk: identical outputs vs seed0: 0.132, 0.128
seeds nllb-3.3B/lora_selpinyin: identical outputs vs seed0: 0.137, 0.129
seeds nllb-3.3B/mean_cjk: identical outputs vs seed0: 0.215, 0.225
seeds nllb-3.3B/lora_mean_cjk: identical outputs vs seed0: 0.107, 0.100

## B. Metrics recomputed from raw outputs

reimplemented targets: names 931 (paper 753); content items 964 (paper 1080)
  [OK] dCOMET nllb-3.3B/lora_unk: recomputed 0.0003 vs VNllbBigHeldLoraUnk=0.0003
  [OK] dCOMET nllb-3.3B/selpinyin: recomputed -0.0165 vs VNllbBigHeldSelPinyin=-0.0165
  [OK] dCOMET nllb-3.3B/lora_selpinyin: recomputed 0.0044 vs VNllbBigHeldLoraSelPinyin=0.0044
  [OK] dCOMET nllb-3.3B/lora_selrad: recomputed 0.0029 vs VNllbBigHeldLoraSelRad=0.0029
  [OK] dCOMET nllb-3.3B/lora_compemb: recomputed 0.0091 vs VNllbBigHeldLoraCompEmb=0.0091
  [OK] dCOMET nllb-3.3B/mean_cjk: recomputed 0.0076 vs VNllbBigHeldEmb=0.0076
  [OK] dCOMET nllb-3.3B/lora_mean_cjk: recomputed 0.0088 vs VNllbBigHeldLoraEmb=0.0088
  [OK] dCOMET nllb-3.3B/qwen: recomputed 0.0414 vs VNllbBigHeldQwen=0.0414
  [OK] dCOMET nllb-600M/lora_unk: recomputed 0.0059 vs VNllbHeldLoraUnk=0.0059
  [OK] dCOMET nllb-600M/selpinyin: recomputed -0.0206 vs VNllbHeldSelPinyin=-0.0206
  [OK] dCOMET nllb-600M/lora_selpinyin: recomputed 0.0109 vs VNllbHeldLoraSelPinyin=0.0109
  [OK] dCOMET nllb-600M/lora_selrad: recomputed 0.0083 vs VNllbHeldLoraSelRad=0.0083
  [OK] dCOMET nllb-600M/lora_compemb: recomputed 0.0144 vs VNllbHeldLoraCompEmb=0.0144
  [OK] dCOMET nllb-600M/mean_cjk: recomputed 0.0163 vs VNllbHeldEmb=0.0163
  [OK] dCOMET nllb-600M/lora_mean_cjk: recomputed 0.0218 vs VNllbHeldLoraEmb=0.0218

Table 1 reimplementation (names / content: mine vs paper):
    model           cond  names  content  comet  names_paper  content_paper
nllb-3.3B            unk  0.218    0.493  0.775        0.165          0.494
nllb-3.3B       lora_unk  0.218    0.482  0.775        0.162          0.464
nllb-3.3B      selpinyin  0.461    0.244  0.758        0.454          0.252
nllb-3.3B lora_selpinyin  0.527    0.482  0.779        0.541          0.464
nllb-3.3B    lora_selrad  0.231    0.464  0.778        0.185          0.449
nllb-3.3B   lora_compemb  0.357    0.595  0.784        0.335          0.581
nllb-3.3B       mean_cjk  0.464    0.745  0.783        0.467          0.718
nllb-3.3B  lora_mean_cjk  0.516    0.729  0.784        0.526          0.715
nllb-3.3B           qwen  0.706    0.835  0.816        0.733          0.829
nllb-600M            unk  0.176    0.419  0.740        0.118          0.400
nllb-600M       lora_unk  0.176    0.399  0.746        0.110          0.381
nllb-600M      selpinyin  0.415    0.162  0.720        0.410          0.159
nllb-600M lora_selpinyin  0.422    0.356  0.751        0.422          0.342
nllb-600M    lora_selrad  0.157    0.350  0.749        0.096          0.336
nllb-600M   lora_compemb  0.279    0.461  0.755        0.252          0.448
nllb-600M       mean_cjk  0.448    0.672  0.757        0.452          0.654
nllb-600M  lora_mean_cjk  0.477    0.689  0.762        0.485          0.676
  [OK] nllb-3.3B: LoRA alone ~ untouched (names, |d|<.03)
  [OK] nllb-3.3B: LoRA alone ~ untouched (content, |d|<.03)
  [OK] nllb-3.3B: emb+LoRA >> LoRA alone (names, >+.2)
  [OK] nllb-3.3B: emb+LoRA >> LoRA alone (content, >+.15)
  [OK] nllb-3.3B: pinyin+LoRA ~ emb+LoRA on names (|d|<.06)
  [OK] nllb-3.3B: pinyin+LoRA << emb+LoRA on content (<-.15)
  [OK] nllb-3.3B: component emb < char emb on names
  [OK] nllb-3.3B: Qwen > every remedy (names and content)
  [OK] nllb-600M: LoRA alone ~ untouched (names, |d|<.03)
  [OK] nllb-600M: LoRA alone ~ untouched (content, |d|<.03)
  [OK] nllb-600M: emb+LoRA >> LoRA alone (names, >+.2)
  [OK] nllb-600M: emb+LoRA >> LoRA alone (content, >+.15)
  [OK] nllb-600M: pinyin+LoRA ~ emb+LoRA on names (|d|<.06)
  [OK] nllb-600M: pinyin+LoRA << emb+LoRA on content (<-.15)
  [OK] nllb-600M: component emb < char emb on names

Judge (Table 1) from item files, permutation re-test:
  [OK] judge nllb-3.3B/unk: recomputed 0.1635 vs JMNllbBigUnk=0.1635
  [OK] judge nllb-3.3B/lora_unk: recomputed 0.1609 vs JMNllbBigLoraUnk=0.1609
  [OK] judge nllb-3.3B/selpinyin: recomputed 0.1191 vs JMNllbBigSelPinyin=0.1191
  [OK] judge nllb-3.3B/lora_selpinyin: recomputed 0.2126 vs JMNllbBigLoraSelPinyin=0.2126
  [OK] judge nllb-3.3B/lora_selrad: recomputed 0.1578 vs JMNllbBigLoraSelRad=0.1578
  [OK] judge nllb-3.3B/lora_compemb: recomputed 0.2079 vs JMNllbBigLoraCompEmb=0.2079
  [OK] judge nllb-3.3B/mean_cjk: recomputed 0.2388 vs JMNllbBigEmb=0.2388
  [OK] judge nllb-3.3B/lora_mean_cjk: recomputed 0.2691 vs JMNllbBigLoraEmb=0.2691
  [OK] judge nllb-3.3B/qwen: recomputed 0.4734 vs JMNllbBigQwen=0.4734
  nllb-3.3B lora_unk vs unk [All]: d=-0.3 pts, permutation p=0.7396; paper star: none
  nllb-3.3B lora_mean_cjk vs unk [All]: d=+10.6 pts, permutation p=0.0000; paper star: *
  nllb-3.3B mean_cjk vs unk [All]: d=+7.5 pts, permutation p=0.0000; paper star: *
  nllb-3.3B lora_selpinyin vs unk [Name]: d=+21.4 pts, permutation p=0.0000; paper star: *
  nllb-3.3B lora_selpinyin vs unk [Other]: d=+1.4 pts, permutation p=0.1007; paper star: none
  nllb-3.3B lora_mean_cjk vs unk [Other]: d=+8.5 pts, permutation p=0.0000; paper star: *
  nllb-3.3B emb+LoRA vs pinyin+LoRA [other]: d=+7.1, permutation p=0.0000
  nllb-3.3B emb+LoRA vs pinyin+LoRA [name-only]: d=-1.2, permutation p=0.7151
  [OK] judge nllb-600M/unk: recomputed 0.0967 vs JMNllbUnk=0.0967
  [OK] judge nllb-600M/lora_unk: recomputed 0.0961 vs JMNllbLoraUnk=0.0961
  [OK] judge nllb-600M/selpinyin: recomputed 0.0622 vs JMNllbSelPinyin=0.0622
  [OK] judge nllb-600M/lora_selpinyin: recomputed 0.1217 vs JMNllbLoraSelPinyin=0.1217
  [OK] judge nllb-600M/lora_selrad: recomputed 0.0940 vs JMNllbLoraSelRad=0.094
  [OK] judge nllb-600M/lora_compemb: recomputed 0.1217 vs JMNllbLoraCompEmb=0.1217
  [OK] judge nllb-600M/mean_cjk: recomputed 0.1693 vs JMNllbEmb=0.1693
  [OK] judge nllb-600M/lora_mean_cjk: recomputed 0.1755 vs JMNllbLoraEmb=0.1755
  nllb-600M lora_unk vs unk [All]: d=-0.1 pts, permutation p=1.0000; paper star: none
  nllb-600M lora_mean_cjk vs unk [All]: d=+7.9 pts, permutation p=0.0000; paper star: *
  nllb-600M mean_cjk vs unk [All]: d=+7.3 pts, permutation p=0.0000; paper star: *
  nllb-600M lora_selpinyin vs unk [Name]: d=+12.2 pts, permutation p=0.0000; paper star: *
  nllb-600M lora_selpinyin vs unk [Other]: d=+0.4 pts, permutation p=0.5773; paper star: none
  nllb-600M lora_mean_cjk vs unk [Other]: d=+7.4 pts, permutation p=0.0000; paper star: *
  nllb-600M emb+LoRA vs pinyin+LoRA [other]: d=+6.9, permutation p=0.0000
  nllb-600M emb+LoRA vs pinyin+LoRA [name-only]: d=-1.8, permutation p=0.5112
name-only flag: mine 368 vs pipeline 336; per-sentence agreement 0.983

Zero-data judge (weighted 2:1 vs mean), permutation re-test:
  [OK] zs mean nllb-600M: recomputed 0.0658 vs ZsJNllbMeanAll=0.0658
  [OK] zs weighted nllb-600M: recomputed 0.1117 vs ZsJNllbWeightedAll=0.1117
  nllb-600M: weighted-mean +4.6 pts, permutation p=0.0000 (uncorrected); paper star True
    judge items == prediction file: True
  [OK] zs mean nllb-600M_s1: recomputed 0.0560 vs ZsJNllbSplitBMeanAll=0.056
  [OK] zs weighted nllb-600M_s1: recomputed 0.0951 vs ZsJNllbSplitBWeightedAll=0.0951
  nllb-600M_s1: weighted-mean +3.9 pts, permutation p=0.0000 (uncorrected); paper star True
    judge items == prediction file: True
  [OK] zs mean nllb-600M_s2: recomputed 0.0536 vs ZsJNllbSplitCMeanAll=0.0536
  [OK] zs weighted nllb-600M_s2: recomputed 0.0885 vs ZsJNllbSplitCWeightedAll=0.0885
  nllb-600M_s2: weighted-mean +3.5 pts, permutation p=0.0002 (uncorrected); paper star True
    judge items == prediction file: True
  [OK] zs mean nllb-600M_hant: recomputed 0.0684 vs ZsJNllbHantMeanAll=0.0684
  [OK] zs weighted nllb-600M_hant: recomputed 0.1114 vs ZsJNllbHantWeightedAll=0.1114
  nllb-600M_hant: weighted-mean +4.3 pts, permutation p=0.0004 (uncorrected); paper star True
    judge items == prediction file: True
  [OK] zs mean nllb-1.3B: recomputed 0.1030 vs ZsJNllbMidMeanAll=0.103
  [OK] zs weighted nllb-1.3B: recomputed 0.1563 vs ZsJNllbMidWeightedAll=0.1563
  nllb-1.3B: weighted-mean +5.3 pts, permutation p=0.0000 (uncorrected); paper star True
    judge items == prediction file: True
  [OK] zs mean nllb-3.3B: recomputed 0.1191 vs ZsJNllbBigMeanAll=0.1191
  [OK] zs weighted nllb-3.3B: recomputed 0.1787 vs ZsJNllbBigWeightedAll=0.1787
  nllb-3.3B: weighted-mean +6.0 pts, permutation p=0.0000 (uncorrected); paper star True
    judge items == prediction file: True
  [OK] zs mean nllb-3.3B_s1: recomputed 0.1081 vs ZsJNllbBigSplitBMeanAll=0.1081
  [OK] zs weighted nllb-3.3B_s1: recomputed 0.1367 vs ZsJNllbBigSplitBWeightedAll=0.1367
  nllb-3.3B_s1: weighted-mean +2.9 pts, permutation p=0.0024 (uncorrected); paper star True
    judge items == prediction file: True
  [OK] zs mean nllb-3.3B_s2: recomputed 0.0979 vs ZsJNllbBigSplitCMeanAll=0.0979
  [OK] zs weighted nllb-3.3B_s2: recomputed 0.1434 vs ZsJNllbBigSplitCWeightedAll=0.1434
  nllb-3.3B_s2: weighted-mean +4.6 pts, permutation p=0.0000 (uncorrected); paper star True
    judge items == prediction file: True
  [OK] zs mean nllb-3.3B_hant: recomputed 0.1519 vs ZsJNllbBigHantMeanAll=0.1519
  [OK] zs weighted nllb-3.3B_hant: recomputed 0.1873 vs ZsJNllbBigHantWeightedAll=0.1873
  nllb-3.3B_hant: weighted-mean +3.5 pts, permutation p=0.0065 (uncorrected); paper star False
    judge items == prediction file: True
weighted prior significant (uncorrected permutation) on 6 of 6 NLLB-600M/3.3B splits (paper ZsRobWeightedAll=6, Holm)
zs sentence set: judge 806 vs held-out-char sentences in pool 806; same order/content: True

Few-shot (judge) from item files:
  [OK] few nllb-600M few0_mean all: recomputed 0.0658 vs FSNllbMeanZeroAll=0.0658
  [OK] few nllb-600M few2_gloss_mapped2_pinyin1 all: recomputed 0.1464 vs FSNllbWeightedTwoAll=0.1464
  [OK] few nllb-600M few50_mean all: recomputed 0.1551 vs FSNllbMeanFiftyAll=0.1551
  [OK] few nllb-600M few50_gloss_mapped2_pinyin1 all: recomputed 0.1787 vs FSNllbWeightedFiftyAll=0.1787
  nllb-600M n=50 weighted vs mean [name-only]: +11.2 pts, permutation p=0.0007
  nllb-600M few20 final step: 25947
  nllb-600M few50 final step: 27298
  [OK] few nllb-3.3B few0_mean all: recomputed 0.1191 vs FSNllbBigMeanZeroAll=0.1191
  [OK] few nllb-3.3B few2_gloss_mapped2_pinyin1 all: recomputed 0.2109 vs FSNllbBigWeightedTwoAll=0.2109
  [OK] few nllb-3.3B few50_mean all: recomputed 0.2295 vs FSNllbBigMeanFiftyAll=0.2295
  [OK] few nllb-3.3B few50_gloss_mapped2_pinyin1 all: recomputed 0.2333 vs FSNllbBigWeightedFiftyAll=0.2333
  nllb-3.3B n=50 weighted vs mean [name-only]: +6.3 pts, permutation p=0.0625
  nllb-3.3B few20 final step: 25947
  nllb-3.3B few50 final step: 27298

Breadth (judge) from item files:
  [OK] hant_nllb-600M_cmn unk: recomputed 0.1059 vs JHNllbCmnUnk=0.1059
  [OK] hant_nllb-600M_cmn lora_mean_cjk: recomputed 0.2442 vs JHNllbCmnLoraEmb=0.2442
  [OK] hant_nllb-600M_yue unk: recomputed 0.0947 vs JHNllbYueUnk=0.0947
  [OK] hant_nllb-600M_yue lora_mean_cjk: recomputed 0.1825 vs JHNllbYueLoraEmb=0.1825
  [OK] hant_nllb-3.3B_cmn unk: recomputed 0.2029 vs JHNllbBigCmnUnk=0.2029
  [OK] hant_nllb-3.3B_cmn lora_mean_cjk: recomputed 0.3052 vs JHNllbBigCmnLoraEmb=0.3052
  [OK] hant_nllb-3.3B_yue unk: recomputed 0.1526 vs JHNllbBigYueUnk=0.1526
  [OK] hant_nllb-3.3B_yue lora_mean_cjk: recomputed 0.2509 vs JHNllbBigYueLoraEmb=0.2509
  [OK] wmt24pp nllb-600M|untouched: recomputed 0.0769 vs JWNllbUnk=0.0769
  [OK] wmt24pp nllb-3.3B|new_embeddings: recomputed 0.2160 vs JWNllbBigEmb=0.216
  [OK] wmt24pp qwen2.5-7b|zero-shot: recomputed 0.4260 vs JWQwen=0.426
  wmt24pp 600M fix vs untouched: +4.7, permutation p=0.0038
WMT24++ sources in unk_train_pairs_k50: 0
FLORES+ Hant sentences in Traditional training pairs: 0

## C. Traceability

macros used in main.tex + tables: 1322; all in ssot: True; with unresolvable source file: 7
  AlphaLevel: analyze_v8.py
  KLow: mine_unk_pairs.py
  MTMaxSizeWord: finetune_experiment_v8.py
  MaxLen: finetune_experiment_v8.py
  MineK: mine_unk_pairs.py
  NSeeds: finetune_experiment_v8.py
  TruncLongLen: finetune_experiment_v8.py
table files not \input by main.tex: []

## Summary

0 flagged item(s):

## Resolution notes (manual, 2026-10-13)
- **Known CJK characters 3,718 vs CovNllbKnown 3,719:** the audit counted only U+4E00–9FFF. Including Extension A (U+3400–4DBF), as CovCjkRange = 27,584 does, gives 3,719. The two agree.
- **7 "unresolvable" macro sources** (AlphaLevel, KLow, MineK, MaxLen, NSeeds, MTMaxSizeWord, TruncLongLen) are constants parsed from src/*.py, and those files exist. False positive: the checker looked only in results/ and the repo root.
- **Name targets:** the reimplementation from the paper's definition gives 931 targets vs 753 in the pipeline (looser heteronym/segmentation matching), so absolute name rates are higher by about 5 points. Every comparison claim in §5 holds under both definitions on both NLLB models. Content items: 964 vs 1,080, with rates within 0–3 points. The name-only flag agrees on 98.3% of sentences.
- **Significance re-tested with a paired sign-flip permutation test** (the pipeline uses bootstrap-SE + Holm). It agrees on every Table 1 judge star tested, on all 6 zero-data splits, and on WMT24++.
  - NLLB-3.3B Traditional weighted-vs-mean: permutation p=.0065 uncorrected, while the paper has no star (Holm). This is consistent with the correction; the paper does not claim significance.
  - Few-shot n=50, NLLB-3.3B name-only (+6.3, p=.06): the paper does not claim it.
- **Verdict:** no invalidating issue found.
  - No test/train leakage, including WMT24++ and FLORES+ Hant.
  - Zero-data training sets contain no held-out character in any of the 9 splits.
  - Few-shot sets are filled as described.
  - Predictions are aligned with their sentences.
  - Seed runs genuinely differ.
  - All judge/COMET macros reproduce exactly from raw item files.
