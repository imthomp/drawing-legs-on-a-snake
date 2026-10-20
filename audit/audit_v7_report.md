# Audit v7

## A. References on splits 2-3

  nllb-600M_s1: held-out chars in zero-data training text: 0; share of held-out chars in 50-pair data: 1.000
  [OK] nllb-600M_s1 recovered: 0.6000 vs ZRRefNllbSplitBRecovered=0.5999999999999998
  [OK] nllb-600M_s1_gemma-2-27b-it recovered: 0.3900 vs ZRRefGNllbSplitBRecovered=0.3899999999999998
  nllb-600M_s2: held-out chars in zero-data training text: 0; share of held-out chars in 50-pair data: 1.000
  [OK] nllb-600M_s2 recovered: 0.5147 vs ZRRefNllbSplitCRecovered=0.5147058823529412
  [OK] nllb-600M_s2_gemma-2-27b-it recovered: 0.4352 vs ZRRefGNllbSplitCRecovered=0.43518518518518545
  nllb-3.3B_s1: held-out chars in zero-data training text: 0; share of held-out chars in 50-pair data: 1.000
  [OK] nllb-3.3B_s1 recovered: 0.4857 vs ZRRefNllbBigSplitBRecovered=0.4857142857142861
  [OK] nllb-3.3B_s1_gemma-2-27b-it recovered: 0.4831 vs ZRRefGNllbBigSplitBRecovered=0.48305084745762716
  nllb-3.3B_s2: held-out chars in zero-data training text: 0; share of held-out chars in 50-pair data: 1.000
  [OK] nllb-3.3B_s2 recovered: 0.5867 vs ZRRefNllbBigSplitCRecovered=0.5866666666666666
  [OK] nllb-3.3B_s2_gemma-2-27b-it recovered: 0.6045 vs ZRRefGNllbBigSplitCRecovered=0.6044776119402986

## B. Low-resource targets (chrF++)

  nllb-600M: 270 sentences, indices unique: True
  [OK] nllb-600M swh_Latn untouched: 40.0101 vs LRNllbSwhUntouched=40.01006533766515
  [OK] nllb-600M swh_Latn fix: 40.4497 vs LRNllbSwhFix=40.449716324044545
  [OK] nllb-600M swh_Latn qwen: 24.0735 vs LRNllbSwhQwen=24.073460465436582
  [OK] nllb-600M yor_Latn untouched: 17.3985 vs LRNllbYorUntouched=17.398532749665197
  [OK] nllb-600M yor_Latn fix: 17.9674 vs LRNllbYorFix=17.967396134414724
  [OK] nllb-600M yor_Latn qwen: 14.4927 vs LRNllbYorQwen=14.492744140839212
  [OK] nllb-600M amh_Ethi untouched: 22.3272 vs LRNllbAmhUntouched=22.32724189904091
  [OK] nllb-600M amh_Ethi fix: 22.5708 vs LRNllbAmhFix=22.570807556861666
  [OK] nllb-600M amh_Ethi qwen: 4.9039 vs LRNllbAmhQwen=4.903938348266707
  [OK] nllb-600M zul_Latn untouched: 35.8558 vs LRNllbZulUntouched=35.85581622081654
  [OK] nllb-600M zul_Latn fix: 36.1411 vs LRNllbZulFix=36.14108092343146
  [OK] nllb-600M zul_Latn qwen: 19.9993 vs LRNllbZulQwen=19.9993295362542
  [OK] nllb-600M lao_Laoo untouched: 29.8018 vs LRNllbLaoUntouched=29.801776600024464
  [OK] nllb-600M lao_Laoo fix: 29.4225 vs LRNllbLaoFix=29.42245413658909
  [OK] nllb-600M lao_Laoo qwen: 17.4600 vs LRNllbLaoQwen=17.4600010439507
  [OK] nllb-600M fra_Latn untouched: 44.4723 vs LRNllbFraUntouched=44.47234566286718
  [OK] nllb-600M fra_Latn fix: 45.2599 vs LRNllbFraFix=45.25991146993247
  [OK] nllb-600M fra_Latn qwen: 47.6459 vs LRNllbFraQwen=47.64589628313987
  nllb-3.3B: 270 sentences, indices unique: True
  [OK] nllb-3.3B swh_Latn untouched: 42.9067 vs LRNllbBigSwhUntouched=42.90670552928736
  [OK] nllb-3.3B swh_Latn fix: 43.3867 vs LRNllbBigSwhFix=43.386734156750634
  [OK] nllb-3.3B swh_Latn qwen: 24.0735 vs LRNllbBigSwhQwen=24.073460465436582
  [OK] nllb-3.3B yor_Latn untouched: 21.5692 vs LRNllbBigYorUntouched=21.569215384494694
  [OK] nllb-3.3B yor_Latn fix: 21.8045 vs LRNllbBigYorFix=21.80453925961599
  [OK] nllb-3.3B yor_Latn qwen: 14.4927 vs LRNllbBigYorQwen=14.492744140839212
  [OK] nllb-3.3B amh_Ethi untouched: 23.3331 vs LRNllbBigAmhUntouched=23.333148549358278
  [OK] nllb-3.3B amh_Ethi fix: 24.9231 vs LRNllbBigAmhFix=24.923050113381166
  [OK] nllb-3.3B amh_Ethi qwen: 4.9039 vs LRNllbBigAmhQwen=4.903938348266707
  [OK] nllb-3.3B zul_Latn untouched: 37.7009 vs LRNllbBigZulUntouched=37.70094240577398
  [OK] nllb-3.3B zul_Latn fix: 39.0719 vs LRNllbBigZulFix=39.07194403742631
  [OK] nllb-3.3B zul_Latn qwen: 19.9993 vs LRNllbBigZulQwen=19.9993295362542
  [OK] nllb-3.3B lao_Laoo untouched: 32.4008 vs LRNllbBigLaoUntouched=32.40078973976628
  [OK] nllb-3.3B lao_Laoo fix: 32.6337 vs LRNllbBigLaoFix=32.63369672392574
  [OK] nllb-3.3B lao_Laoo qwen: 17.4600 vs LRNllbBigLaoQwen=17.4600010439507
  [OK] nllb-3.3B fra_Latn untouched: 48.5165 vs LRNllbBigFraUntouched=48.51648643609579
  [OK] nllb-3.3B fra_Latn fix: 49.6885 vs LRNllbBigFraFix=49.68846241967503
  [OK] nllb-3.3B fra_Latn qwen: 47.6459 vs LRNllbBigFraQwen=47.64589628313987

## C. Pair frequency

  test-unknown chars: 865; full-corpus zero-pair share 0.0023; macro ZsCandNllb/ZsTestUnkNllb implies 0.0046 (mining keeps chars with >= MIN_FREQ pairs, so it may differ)

## D. Pre-registered trained-row map

  [OK] trained-map cells worse than the paper prior: 14.0000 vs TRWorse=14
  [OK] trained-map pooled recovered share (Qwen): 0.2348 vs TRPooledTr=0.23478007865799824

## E. MADLAD-400 reference

  [OK] MADLAD judged correct: 0.2769 vs MDJudge=0.2769070010449321
  [OK] MADLAD - fix: 0.0078 vs MDVsFix=0.0078369905956112
  [OK] MADLAD judged correct_gemma-2-27b-it: 0.5731 vs MDGJudge=0.5731452455590387
  [OK] MADLAD - fix_gemma-2-27b-it: 0.0998 vs MDGVsFix=0.099791013584117

## Summary

0 flagged item(s):
