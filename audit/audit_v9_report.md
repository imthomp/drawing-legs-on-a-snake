# Audit v9 (reviewer experiments)

## A. Training data of the information arms

  nllb-600M_s1 synth10: base leak 0; prefix identical True; extra 2468 (expected 2468); not from source 0; chars covered 249/258
  nllb-600M_s1 nodict10: base leak 0; prefix identical True; extra 2413 (expected 2413); not from source 0; chars covered 243/258
  nllb-600M_s1 def10: base leak 0; prefix identical True; extra 2280 (expected 2280); not from source 0; chars covered 228/258
  nllb-600M_s2 synth10: base leak 0; prefix identical True; extra 2472 (expected 2472); not from source 0; chars covered 251/258
  nllb-600M_s2 nodict10: base leak 0; prefix identical True; extra 2486 (expected 2486); not from source 0; chars covered 249/258
  nllb-600M_s2 def10: base leak 0; prefix identical True; extra 2370 (expected 2370); not from source 0; chars covered 237/258
  nllb-3.3B_s1 synth10: base leak 0; prefix identical True; extra 2468 (expected 2468); not from source 0; chars covered 249/258
  nllb-3.3B_s1 nodict10: base leak 0; prefix identical True; extra 2413 (expected 2413); not from source 0; chars covered 243/258
  nllb-3.3B_s1 def10: base leak 0; prefix identical True; extra 2280 (expected 2280); not from source 0; chars covered 228/258
  nllb-3.3B_s2 synth10: base leak 0; prefix identical True; extra 2472 (expected 2472); not from source 0; chars covered 251/258
  nllb-3.3B_s2 nodict10: base leak 0; prefix identical True; extra 2486 (expected 2486); not from source 0; chars covered 249/258
  nllb-3.3B_s2 def10: base leak 0; prefix identical True; extra 2370 (expected 2370); not from source 0; chars covered 237/258

## B/C. Judge items and pooled recovered shares

  [OK] qwen pooled mean: 0.000000 vs 0.0
  [OK] qwen pooled gm_full_ctx_py: 0.543864 vs 0.5438638735050967
  [OK] qwen pooled full50: 1.000000 vs 1.0
  [OK] qwen pooled synth10_mean: 0.853389 vs 0.8533891163014686
  [OK] qwen pooled nodict10_mean: 0.902370 vs 0.9023697728549642
  [OK] qwen pooled def10_mean: 0.456026 vs 0.45602576450758486
  qwen: usage criterion (nodict10 >= def10 and synth10 > def10) True
  [OK] gemma pooled mean: 0.000000 vs 0.0
  [OK] gemma pooled gm_full_ctx_py: 0.487598 vs 0.4875977089335522
  [OK] gemma pooled full50: 1.000000 vs 1.0
  [OK] gemma pooled synth10_mean: 0.783405 vs 0.7834046900288107
  [OK] gemma pooled nodict10_mean: 0.850777 vs 0.8507765062384501
  [OK] gemma pooled def10_mean: 0.394911 vs 0.39491052673867383
  gemma: usage criterion (nodict10 >= def10 and synth10 > def10) True

## D. Writing: every initialization family

  [OK] nllb-600M_s1 radical       recall 0.014 precision 0.0001 emissions 111799
  [OK] nllb-600M_s1 pred_struct   recall 0.005 precision 0.0001 emissions 45603
  [OK] nllb-600M_s1 pred_glyph    recall 0.010 precision 0.0002 emissions 46541
  [OK] nllb-600M_s1 pinyin        recall 0.000 precision n/a emissions 0
  [OK] nllb-600M_s1 gloss         recall 0.001 precision 0.0000 emissions 34265
  [OK] nllb-600M_s1 gloss_mapped  recall 0.070 precision 0.0006 emissions 119154
  [OK] nllb-600M_s1 prior         recall 0.127 precision 0.0029 emissions 44921
  [OK] nllb-600M_s1 mean          recall 0.000 precision n/a emissions 0
  [OK] nllb-600M_s1 synth         recall 0.188 precision 0.8058 emissions 242
  [OK] nllb-600M_s1 few50         recall 0.302 precision 0.7944 emissions 394
  [OK] nllb-600M_s2 radical       recall 0.017 precision 0.0002 emissions 105235
  [OK] nllb-600M_s2 pred_struct   recall 0.007 precision 0.0001 emissions 47792
  [OK] nllb-600M_s2 pred_glyph    recall 0.005 precision 0.0001 emissions 46310
  [OK] nllb-600M_s2 pinyin        recall 0.000 precision n/a emissions 0
  [OK] nllb-600M_s2 gloss         recall 0.001 precision 0.0000 emissions 35610
  [OK] nllb-600M_s2 gloss_mapped  recall 0.035 precision 0.0003 emissions 114008
  [OK] nllb-600M_s2 prior         recall 0.115 precision 0.0025 emissions 44163
  [OK] nllb-600M_s2 mean          recall 0.000 precision n/a emissions 0
  [OK] nllb-600M_s2 synth         recall 0.189 precision 0.8178 emissions 225
  [OK] nllb-600M_s2 few50         recall 0.278 precision 0.7570 emissions 358
  [OK] nllb-3.3B_s1 radical       recall 0.014 precision 0.0002 emissions 69384
  [OK] nllb-3.3B_s1 pred_struct   recall 0.001 precision 0.0002 emissions 5097
  [OK] nllb-3.3B_s1 pred_glyph    recall 0.002 precision 0.0004 emissions 4603
  [OK] nllb-3.3B_s1 pinyin        recall 0.000 precision n/a emissions 0
  [OK] nllb-3.3B_s1 gloss         recall 0.000 precision 0.0000 emissions 4332
  [OK] nllb-3.3B_s1 gloss_mapped  recall 0.064 precision 0.0010 emissions 63783
  [OK] nllb-3.3B_s1 prior         recall 0.075 precision 0.0052 emissions 15051
  [OK] nllb-3.3B_s1 mean          recall 0.000 precision n/a emissions 0
  [OK] nllb-3.3B_s1 synth         recall 0.153 precision 0.7980 emissions 198
  [OK] nllb-3.3B_s1 few50         recall 0.310 precision 0.7946 emissions 404
  [OK] nllb-3.3B_s2 radical       recall 0.015 precision 0.0003 emissions 56910
  [OK] nllb-3.3B_s2 pred_struct   recall 0.003 precision 0.0004 emissions 6864
  [OK] nllb-3.3B_s2 pred_glyph    recall 0.003 precision 0.0005 emissions 6357
  [OK] nllb-3.3B_s2 pinyin        recall 0.000 precision n/a emissions 0
  [OK] nllb-3.3B_s2 gloss         recall 0.000 precision 0.0000 emissions 5587
  [OK] nllb-3.3B_s2 gloss_mapped  recall 0.024 precision 0.0004 emissions 52530
  [OK] nllb-3.3B_s2 prior         recall 0.104 precision 0.0054 emissions 18627
  [OK] nllb-3.3B_s2 mean          recall 0.000 precision n/a emissions 0
  [OK] nllb-3.3B_s2 synth         recall 0.196 precision 0.8527 emissions 224
  [OK] nllb-3.3B_s2 few50         recall 0.338 precision 0.8123 emissions 405

  "breaks generation" (precision < 10% or chrF drop > 1) in how many of 4 cells:
    radical: 4/4
    pred_struct: 4/4
    pred_glyph: 4/4
    pinyin: 0/4
    gloss: 4/4
    gloss_mapped: 4/4
    prior: 4/4

## Summary

0 flagged item(s):
