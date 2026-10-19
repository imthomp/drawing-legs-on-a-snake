# Audit v5

## A. Second judge (Gemma) on Table 1

  [OK] Gemma nllb-600M/lora_compemb: 0.2550 vs JGNllbLoraCompEmb=0.255
  [OK] Gemma nllb-600M/lora_mean_cjk: 0.3757 vs JGNllbLoraEmb=0.3757
  [OK] Gemma nllb-600M/lora_selgloss: 0.2607 vs JGNllbLoraSelGloss=0.2607
  [OK] Gemma nllb-600M/lora_selpinyin: 0.2618 vs JGNllbLoraSelPinyin=0.2618
  [OK] Gemma nllb-600M/lora_selrad: 0.2090 vs JGNllbLoraSelRad=0.209
  [OK] Gemma nllb-600M/lora_selvariant: 0.2346 vs JGNllbLoraSelVariant=0.2346
  [OK] Gemma nllb-600M/lora_unk: 0.2205 vs JGNllbLoraUnk=0.2205
  [OK] Gemma nllb-600M/mean_cjk: 0.3349 vs JGNllbEmb=0.3349
  [OK] Gemma nllb-600M/selgloss: 0.1588 vs JGNllbSelGloss=0.1588
  [OK] Gemma nllb-600M/selpinyin: 0.1458 vs JGNllbSelPinyin=0.1458
  [OK] Gemma nllb-600M/selvariant: 0.2320 vs JGNllbSelVariant=0.232
  [OK] Gemma nllb-600M/unk: 0.2200 vs JGNllbUnk=0.22
  per-item kappa Qwen vs Gemma, nllb-600M: 0.467
  nllb-600M lora_mean_cjk vs unk: Qwen d=+7.9 p=0.000 | Gemma d=+15.6 p=0.000
  nllb-600M lora_unk vs unk: Qwen d=-0.1 p=1.000 | Gemma d=+0.1 p=1.000
  nllb-600M lora_selgloss vs lora_mean_cjk: Qwen d=-5.9 p=0.000 | Gemma d=-11.5 p=0.000
  nllb-600M selvariant vs unk: Qwen d=+0.9 p=0.007 | Gemma d=+1.2 p=0.013
  [OK] Gemma nllb-3.3B/lora_compemb: 0.3939 vs JGNllbBigLoraCompEmb=0.3939
  [OK] Gemma nllb-3.3B/lora_mean_cjk: 0.4734 vs JGNllbBigLoraEmb=0.4734
  [OK] Gemma nllb-3.3B/lora_selgloss: 0.3777 vs JGNllbBigLoraSelGloss=0.3777
  [OK] Gemma nllb-3.3B/lora_selpinyin: 0.3934 vs JGNllbBigLoraSelPinyin=0.3934
  [OK] Gemma nllb-3.3B/lora_selrad: 0.3156 vs JGNllbBigLoraSelRad=0.3156
  [OK] Gemma nllb-3.3B/lora_selvariant: 0.3349 vs JGNllbBigLoraSelVariant=0.3349
  [OK] Gemma nllb-3.3B/lora_unk: 0.3255 vs JGNllbBigLoraUnk=0.3255
  [OK] Gemma nllb-3.3B/mean_cjk: 0.4566 vs JGNllbBigEmb=0.4566
  [OK] Gemma nllb-3.3B/qwen: 0.7816 vs JGNllbBigQwen=0.7816
  [OK] Gemma nllb-3.3B/qwen05: 0.2889 vs JGNllbBigQwenHalfB=0.2889
  [OK] Gemma nllb-3.3B/qwen15: 0.5852 vs JGNllbBigQwenOneHalfB=0.5852
  [OK] Gemma nllb-3.3B/qwen3: 0.6938 vs JGNllbBigQwenThreeB=0.6938
  [OK] Gemma nllb-3.3B/selgloss: 0.2304 vs JGNllbBigSelGloss=0.2304
  [OK] Gemma nllb-3.3B/selpinyin: 0.2607 vs JGNllbBigSelPinyin=0.2607
  [OK] Gemma nllb-3.3B/selvariant: 0.3281 vs JGNllbBigSelVariant=0.3281
  [OK] Gemma nllb-3.3B/unk: 0.3192 vs JGNllbBigUnk=0.3192
  per-item kappa Qwen vs Gemma, nllb-3.3B: 0.486
  nllb-3.3B lora_mean_cjk vs unk: Qwen d=+10.6 p=0.000 | Gemma d=+15.4 p=0.000
  nllb-3.3B lora_unk vs unk: Qwen d=-0.3 p=0.733 | Gemma d=+0.6 p=0.503
  nllb-3.3B lora_selgloss vs lora_mean_cjk: Qwen d=-6.8 p=0.000 | Gemma d=-9.6 p=0.000
  nllb-3.3B selvariant vs unk: Qwen d=+0.9 p=0.008 | Gemma d=+0.9 p=0.056

## B. Zero-data priors (all runs)

  nllb-600M zs: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.0658
  nllb-600M zsextra: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.0658
  [OK] nllb-600M zsextra phon_series: 0.0670 vs ZsJNllbPhonSeriesAll=0.067
  [OK] nllb-600M zsextra sem_radical: 0.0695 vs ZsJNllbSemRadAll=0.0695
  nllb-600M zsknown: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.0658
  [OK] nllb-600M zsknown struct_known: 0.0806 vs ZsJNllbStructKnownAll=0.0806
  [OK] nllb-600M zsknown variant_copy: 0.0943 vs ZsJNllbVariantCopyAll=0.0943
  nllb-600M zsfocus: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.0658
  [OK] nllb-600M zsfocus gloss_nbrs: 0.0782 vs ZsJNllbGlossNbrsAll=0.0782
  mean arm identical across 4 runs: OK
  nllb-1.3B zs: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.1030
  nllb-1.3B zsextra: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.1030
  [OK] nllb-1.3B zsextra phon_series: 0.1141 vs ZsJNllbMidPhonSeriesAll=0.1141
  [OK] nllb-1.3B zsextra sem_radical: 0.1092 vs ZsJNllbMidSemRadAll=0.1092
  nllb-1.3B zsknown: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.1030
  [OK] nllb-1.3B zsknown struct_known: 0.1104 vs ZsJNllbMidStructKnownAll=0.1104
  [OK] nllb-1.3B zsknown variant_copy: 0.1402 vs ZsJNllbMidVariantCopyAll=0.1402
  nllb-1.3B zsfocus: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.1030
  [OK] nllb-1.3B zsfocus gloss_nbrs: 0.1154 vs ZsJNllbMidGlossNbrsAll=0.1154
  mean arm identical across 4 runs: OK
  nllb-3.3B zs: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.1191
  nllb-3.3B zsextra: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.1191
  [OK] nllb-3.3B zsextra phon_series: 0.1253 vs ZsJNllbBigPhonSeriesAll=0.1253
  [OK] nllb-3.3B zsextra sem_radical: 0.1117 vs ZsJNllbBigSemRadAll=0.1117
  nllb-3.3B zsknown: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.1191
  [OK] nllb-3.3B zsknown struct_known: 0.1278 vs ZsJNllbBigStructKnownAll=0.1278
  [OK] nllb-3.3B zsknown variant_copy: 0.1489 vs ZsJNllbBigVariantCopyAll=0.1489
  nllb-3.3B zsfocus: 806 sentences, same set as pool True, judge items != prediction file for: none, mean-arm rate 0.1191
  [OK] nllb-3.3B zsfocus gloss_nbrs: 0.1439 vs ZsJNllbBigGlossNbrsAll=0.1439
  mean arm identical across 4 runs: OK

## C. Forgetting pilot integrity

  zh-nllb: |F|=600 |H|=180 train=12045 test=3186; train pairs with a held-out char: 0; placeholders in original text: 0; substitution exact: True; forgotten chars left in model input: 0
  [OK] zh-nllb mean: 0.0449 vs FPZhNllbMean=0.0449
  [OK] zh-nllb gloss_mapped: 0.0719 vs FPZhNllbGlossMap=0.0719
  [OK] zh-nllb oracle: 0.1673 vs FPZhNllbOracle=0.1673
    mapped gloss - mean: +2.7 pts, clustered 95% CI [+1.8, +3.8]
  zh-madlad: |F|=600 |H|=180 train=12045 test=3186; train pairs with a held-out char: 0; placeholders in original text: 0; substitution exact: True; forgotten chars left in model input: 0
  [OK] zh-madlad mean: 0.0414 vs FPZhMadladMean=0.0414
  [OK] zh-madlad gloss_mapped: 0.0756 vs FPZhMadladGlossMap=0.0756
  [OK] zh-madlad oracle: 0.1830 vs FPZhMadladOracle=0.183
    mapped gloss - mean: +3.4 pts, clustered 95% CI [+2.2, +4.7]
  ja-nllb: |F|=600 |H|=180 train=15827 test=920; train pairs with a held-out char: 0; placeholders in original text: 0; substitution exact: True; forgotten chars left in model input: 0
  [OK] ja-nllb mean: 0.0413 vs FPJaNllbMean=0.0413
  [OK] ja-nllb gloss_mapped: 0.0859 vs FPJaNllbGlossMap=0.0859
  [OK] ja-nllb oracle: 0.1609 vs FPJaNllbOracle=0.1609
    mapped gloss - mean: +4.5 pts, clustered 95% CI [+2.7, +6.2]

## D. Gloss / variant input baselines

  gloss substitution leaves an unknown char in 46/200 sample sentences (chars without a non-name gloss); variant substitution in 168/200
  [OK] variant coverage of test unknowns: 0.1341 vs VarTestCov=0.1341

## E. Few-shot structure across seeds

  nllb-600M n=1 radical: per-seed [0.7, 0.6, 0.4], mean +0.58
  nllb-600M n=1 pred_struct: per-seed [-1.0, 1.2, 0.1], mean +0.12
  nllb-600M n=2 radical: per-seed [2.5, 1.5, 0.4], mean +1.45
  nllb-600M n=2 pred_struct: per-seed [2.0, -0.2, 0.2], mean +0.66
  nllb-3.3B n=1 radical: per-seed [2.0, 2.9, -0.6], mean +1.41
  nllb-3.3B n=1 pred_struct: per-seed [2.4, 0.7, -1.2], mean +0.62
  nllb-3.3B n=2 radical: per-seed [0.1, 0.1, 0.7], mean +0.33
  nllb-3.3B n=2 pred_struct: per-seed [1.1, 1.2, 1.4], mean +1.24
  [OK] max seed-averaged structure advantage (Qwen): 0.0145 vs FSeedQwenMax=0.0145

## F. Compositional comparison

  [OK] nllb-600M frozen_mean: 0.0658 vs ZCNllbFrozenMean=0.0658
  [OK] nllb-600M compemb: 0.0447 vs ZCNllbFrozenComp=0.0447
  [OK] nllb-600M lora_mean_cjk: 0.0533 vs ZCNllbLoraMean=0.0533
  [OK] nllb-600M lora_compemb: 0.0720 vs ZCNllbLoraComp=0.072
  [OK] nllb-3.3B frozen_mean: 0.1191 vs ZCNllbBigFrozenMean=0.1191
  [OK] nllb-3.3B compemb: 0.1042 vs ZCNllbBigFrozenComp=0.1042
  [OK] nllb-3.3B lora_mean_cjk: 0.0943 vs ZCNllbBigLoraMean=0.0943
  [OK] nllb-3.3B lora_compemb: 0.1191 vs ZCNllbBigLoraComp=0.1191

## G. Coverage tiers and content-word floor

  [OK] NLLB unknown among tier-1: 1048.0000 vs TierOneUnkNllb=1048
  [OK] test unknowns in tier 1: 571.0000 vs TierOneTestUnk=571
  [OK] single-char content items: 127.0000 vs CWSingleN=127
  single-char content unk: 0.402 (macro CWSingleNllbBigUnk=0.394; independent matcher, tolerance 0.03)
  single-char content lora_mean_cjk: 0.772 (macro CWSingleNllbBigLoraEmb=0.717; independent matcher, tolerance 0.03)

## H. Cost benchmark sanity

  nllb-600M+fix: 0.64B params, 22.3 sent/s, 2.1 GiB [OK]
  nllb-3.3B+fix: 3.39B params, 12.1 sent/s, 9.2 GiB [OK]
  Qwen2.5-1.5B-Instruct: 1.54B params, 10.7 sent/s, 3.6 GiB [OK]
  Qwen2.5-7B-Instruct: 7.62B params, 9.1 sent/s, 15.6 GiB [OK]

## I. Traceability

  macros used: 1897; not in ssot: []; PENDING macros used: []; .tex files with tab characters: []
  literal scanner: 0 unexplained numeric literal(s); 1 \PENDING marker(s) at lines [160]
  LaTeX: undefined refs/citations: 0; overfull boxes > 10pt: 2

## Summary

1 flagged item(s):
- content floor lora_mean_cjk

## Resolution (manual)
- **content floor lora_mean_cjk:** the audit's quick matcher accepted any prefix (so "base" matched "baseball"). A whole-word matcher written from the paper's definition (gloss plus optional s/es/ed/d/ing, case-insensitive) reproduces the macros exactly: untouched 0.394, fix 0.717. This was an audit artifact, not a pipeline error.
- **Verdict:** every number added since audit_v4 reproduces from raw files.
  - All Gemma rates, zero-data priors (4 runs, identical shared mean arm, judge items identical to prediction files), forgetting results, compositional arms, few-shot seeds, tiers and content floor match.
  - Forgetting data integrity holds in all 3 settings: no held-out char in training text, placeholders absent from original text, substitution exact.
  - Traceability is clean: no PENDING macro used, no tab characters, scanner 0, no undefined references.
  - Two overfull boxes over 10pt remain in old appendix tables (cosmetic).
