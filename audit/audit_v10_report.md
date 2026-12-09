# Audit v10 (follow-up experiments a-d)

## A. Training data

  nllb-600M_s1 defsent10: base leak 0; prefix identical True; extra 2543 (expected 2543); not from source 0
  nllb-600M_s1 defsentnp10: base leak 0; prefix identical True; extra 1971 (expected 1971); not from source 0
  nllb-600M_s1 gsynth10: base leak 0; prefix identical True; extra 2580 (expected 2580); not from source 0
  nllb-600M_s1 synthlate10: base leak 0; prefix identical True; extra 2326 (expected 2326); not from source 0
  nllb-600M_s2 defsent10: base leak 0; prefix identical True; extra 2520 (expected 2520); not from source 0
  nllb-600M_s2 defsentnp10: base leak 0; prefix identical True; extra 1835 (expected 1835); not from source 0
  nllb-600M_s2 gsynth10: base leak 0; prefix identical True; extra 2580 (expected 2580); not from source 0
  nllb-600M_s2 synthlate10: base leak 0; prefix identical True; extra 2321 (expected 2321); not from source 0
  nllb-3.3B_s1 defsent10: base leak 0; prefix identical True; extra 2543 (expected 2543); not from source 0
  nllb-3.3B_s1 defsentnp10: base leak 0; prefix identical True; extra 1971 (expected 1971); not from source 0
  nllb-3.3B_s1 gsynth10: base leak 0; prefix identical True; extra 2580 (expected 2580); not from source 0
  nllb-3.3B_s1 synthlate10: base leak 0; prefix identical True; extra 2326 (expected 2326); not from source 0
  nllb-3.3B_s2 defsent10: base leak 0; prefix identical True; extra 2520 (expected 2520); not from source 0
  nllb-3.3B_s2 defsentnp10: base leak 0; prefix identical True; extra 1835 (expected 1835); not from source 0
  nllb-3.3B_s2 gsynth10: base leak 0; prefix identical True; extra 2580 (expected 2580); not from source 0
  nllb-3.3B_s2 synthlate10: base leak 0; prefix identical True; extra 2321 (expected 2321); not from source 0

## B. Judge items and pooled shares (NLLB)

  [OK] qwen pooled synth10_mean: 0.853389 vs 0.8533891163014689
  [OK] qwen pooled def10_mean: 0.456026 vs 0.45602576450758486
  [OK] qwen pooled synth10_prior: 0.864285 vs 0.8642848543221767
  [OK] qwen pooled synth20_prior: 0.799894 vs 0.7998936511758566
  [OK] qwen pooled defsent10_mean: 0.631923 vs 0.6319227064772452
  [OK] qwen pooled gsynth10_mean: 1.005067 vs 1.0050666185087085
  [OK] qwen pooled synthlate10_prior: 0.818936 vs 0.8189361104422505
  [OK] gemma pooled synth10_mean: 0.783405 vs 0.7834046900288105
  [OK] gemma pooled def10_mean: 0.394911 vs 0.3949105267386738
  [OK] gemma pooled synth10_prior: 0.819228 vs 0.8192284294257411
  [OK] gemma pooled synth20_prior: 0.747891 vs 0.7478908644299309
  [OK] gemma pooled defsent10_mean: 0.582988 vs 0.5829880281447641
  [OK] gemma pooled gsynth10_mean: 0.947802 vs 0.9478024816060422
  [OK] gemma pooled synthlate10_prior: 0.784788 vs 0.7847878238312231

## C. LLM new tokens

  [OK] qwen qwen LLM reading share native: 1.982682 vs 1.9826824355058803
  [OK] qwen qwen LLM reading share gloss: 0.410495 vs 0.4104945090649164
  [OK] qwen qwen LLM reading share def10: 0.171168 vs 0.17116771720059784
  [OK] qwen qwen LLM reading share synth10: 0.846507 vs 0.846507245435051
  [OK] qwen qwen LLM reading share gloss_synth10: 0.804165 vs 0.8041653128858276
  [OK] qwen qwen LLM gate (mean real50 - mean): 0.134301 vs 0.13430134327524576
  [OK] qwen gemma LLM reading share native: 1.709783 vs 1.7097827364498672
  [OK] qwen gemma LLM reading share gloss: 0.419313 vs 0.41931299271725264
  [OK] qwen gemma LLM reading share def10: 0.150435 vs 0.15043465769346287
  [OK] qwen gemma LLM reading share synth10: 0.847458 vs 0.8474584387147888
  [OK] qwen gemma LLM reading share gloss_synth10: 0.895839 vs 0.8958388654062973
  [OK] qwen gemma LLM gate (mean real50 - mean): 0.200480 vs 0.2004798159629133
  [OK] all6 qwen LLM reading share native: 1.890533 vs 1.8905334940966458
  [OK] all6 qwen LLM reading share gloss: 0.390827 vs 0.3908270959255895
  [OK] all6 qwen LLM reading share def10: 0.188582 vs 0.18858241207603896
  [OK] all6 qwen LLM reading share synth10: 0.940602 vs 0.9406023926591713
  [OK] all6 qwen LLM reading share gloss_synth10: 0.876570 vs 0.8765697911120856
  [OK] all6 qwen LLM gate (mean real50 - mean): 0.148621 vs 0.1486213509085493
  [OK] all6 gemma LLM reading share native: 1.721591 vs 1.7215914765156204
  [OK] all6 gemma LLM reading share gloss: 0.418062 vs 0.41806218559807345
  [OK] all6 gemma LLM reading share def10: 0.114225 vs 0.11422473442578043
  [OK] all6 gemma LLM reading share synth10: 0.923148 vs 0.9231482564692254
  [OK] all6 gemma LLM reading share gloss_synth10: 0.937706 vs 0.9377059751702729
  [OK] all6 gemma LLM gate (mean real50 - mean): 0.203904 vs 0.20390403913464403
  [OK] qwen2.5-1.5b_s1 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 gloss         recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 def10         recall 0.040 precision 0.0011 emissions 35986 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 synth10       recall 0.196 precision 0.0593 emissions 3422 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 gloss_synth10 recall 0.285 precision 0.0414 emissions 7125 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 real50        recall 0.351 precision 0.1285 emissions 2833 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 gloss         recall 0.000 precision 0.0000 emissions 1 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 def10         recall 0.025 precision 0.0008 emissions 30459 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 synth10       recall 0.219 precision 0.0335 emissions 6365 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 gloss_synth10 recall 0.202 precision 0.0297 emissions 6622 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 real50        recall 0.321 precision 0.0835 emissions 3750 foreign placeholders 0
  [OK] qwen2.5-7b_s1 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s1 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s1 gloss         recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s1 def10         recall 0.215 precision 0.0190 emissions 11712 foreign placeholders 0
  [OK] qwen2.5-7b_s1 synth10       recall 0.305 precision 0.0552 emissions 5721 foreign placeholders 0
  [OK] qwen2.5-7b_s1 gloss_synth10 recall 0.310 precision 0.0705 emissions 4552 foreign placeholders 0
  [OK] qwen2.5-7b_s1 real50        recall 0.406 precision 0.2963 emissions 1421 foreign placeholders 0
  [OK] qwen2.5-7b_s2 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s2 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s2 gloss         recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s2 def10         recall 0.187 precision 0.0183 emissions 9971 foreign placeholders 0
  [OK] qwen2.5-7b_s2 synth10       recall 0.317 precision 0.0958 emissions 3225 foreign placeholders 0
  [OK] qwen2.5-7b_s2 gloss_synth10 recall 0.303 precision 0.1053 emissions 2801 foreign placeholders 0
  [OK] qwen2.5-7b_s2 real50        recall 0.371 precision 0.2838 emissions 1272 foreign placeholders 0
  [OK] llama3.1-8b_s1 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] llama3.1-8b_s1 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] llama3.1-8b_s1 gloss         recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] llama3.1-8b_s1 def10         recall 0.108 precision 0.0461 emissions 2429 foreign placeholders 0
  [OK] llama3.1-8b_s1 synth10       recall 0.381 precision 0.2453 emissions 1610 foreign placeholders 0
  [OK] llama3.1-8b_s1 gloss_synth10 recall 0.376 precision 0.1799 emissions 2168 foreign placeholders 0
  [OK] llama3.1-8b_s1 real50        recall 0.489 precision 0.1951 emissions 2599 foreign placeholders 0
  [OK] llama3.1-8b_s2 native        recall 0.000 precision 0.0000 emissions 1 foreign placeholders 0
  [OK] llama3.1-8b_s2 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] llama3.1-8b_s2 gloss         recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] llama3.1-8b_s2 def10         recall 0.069 precision 0.0160 emissions 4188 foreign placeholders 0
  [OK] llama3.1-8b_s2 synth10       recall 0.385 precision 0.2474 emissions 1516 foreign placeholders 0
  [OK] llama3.1-8b_s2 gloss_synth10 recall 0.363 precision 0.2441 emissions 1450 foreign placeholders 0
  [OK] llama3.1-8b_s2 real50        recall 0.475 precision 0.2634 emissions 1758 foreign placeholders 0

## D. a2: pinyin-free definitional sentences

  [OK] qwen pooled defsentnp10_mean: 0.613101 vs 0.6131009711854883
  [OK] gemma pooled defsentnp10_mean: 0.580910 vs 0.5809104578689409

## E. e: writing with trained rows

  [OK] nllb-600M_s1 def10        trained on 136780 (file 136780) recall 0.009 precision 0.818 emissions 11 chrF drop 0.10 breaks False
  [OK] nllb-600M_s1 defsent10    trained on 137043 (file 137043) recall 0.068 precision 0.843 emissions 83 chrF drop 0.01 breaks False
  [OK] nllb-600M_s1 defsentnp10  trained on 136471 (file 136471) recall 0.042 precision 0.917 emissions 48 chrF drop 0.06 breaks False
  [OK] nllb-600M_s1 synth10      trained on 136968 (file 136968) recall 0.126 precision 0.862 emissions 152 chrF drop -0.20 breaks False
  [OK] nllb-600M_s1 nodict10     trained on 136913 (file 136913) recall 0.124 precision 0.842 emissions 152 chrF drop -0.17 breaks False
  [OK] nllb-600M_s1 gsynth10     trained on 137080 (file 137080) recall 0.164 precision 0.863 emissions 197 chrF drop -0.20 breaks False
  [OK] nllb-600M_s2 def10        trained on 137371 (file 137371) recall 0.022 precision 0.913 emissions 23 chrF drop -0.04 breaks False
  [OK] nllb-600M_s2 defsent10    trained on 137521 (file 137521) recall 0.076 precision 0.841 emissions 88 chrF drop -0.05 breaks False
  [OK] nllb-600M_s2 defsentnp10  trained on 136836 (file 136836) recall 0.070 precision 0.932 emissions 73 chrF drop -0.18 breaks False
  [OK] nllb-600M_s2 synth10      trained on 137473 (file 137473) recall 0.134 precision 0.851 emissions 154 chrF drop -0.18 breaks False
  [OK] nllb-600M_s2 nodict10     trained on 137487 (file 137487) recall 0.154 precision 0.857 emissions 175 chrF drop -0.12 breaks False
  [OK] nllb-600M_s2 gsynth10     trained on 137581 (file 137581) recall 0.159 precision 0.891 emissions 174 chrF drop -0.29 breaks False
  [OK] nllb-3.3B_s1 def10        trained on 136780 (file 136780) recall 0.009 precision 0.818 emissions 11 chrF drop 0.06 breaks False
  [OK] nllb-3.3B_s1 defsent10    trained on 137043 (file 137043) recall 0.065 precision 0.931 emissions 72 chrF drop -0.15 breaks False
  [OK] nllb-3.3B_s1 defsentnp10  trained on 136471 (file 136471) recall 0.043 precision 0.918 emissions 49 chrF drop -0.00 breaks False
  [OK] nllb-3.3B_s1 synth10      trained on 136968 (file 136968) recall 0.110 precision 0.870 emissions 131 chrF drop -0.14 breaks False
  [OK] nllb-3.3B_s1 nodict10     trained on 136913 (file 136913) recall 0.118 precision 0.859 emissions 142 chrF drop 0.02 breaks False
  [OK] nllb-3.3B_s1 gsynth10     trained on 137080 (file 137080) recall 0.154 precision 0.842 emissions 190 chrF drop -0.19 breaks False
  [OK] nllb-3.3B_s2 def10        trained on 137371 (file 137371) recall 0.012 precision 1.000 emissions 12 chrF drop -0.03 breaks False
  [OK] nllb-3.3B_s2 defsent10    trained on 137521 (file 137521) recall 0.060 precision 0.906 emissions 64 chrF drop -0.29 breaks False
  [OK] nllb-3.3B_s2 defsentnp10  trained on 136836 (file 136836) recall 0.072 precision 0.946 emissions 74 chrF drop -0.30 breaks False
  [OK] nllb-3.3B_s2 synth10      trained on 137473 (file 137473) recall 0.142 precision 0.857 emissions 161 chrF drop -0.34 breaks False
  [OK] nllb-3.3B_s2 nodict10     trained on 137487 (file 137487) recall 0.172 precision 0.898 emissions 187 chrF drop -0.39 breaks False
  [OK] nllb-3.3B_s2 gsynth10     trained on 137581 (file 137581) recall 0.179 precision 0.888 emissions 196 chrF drop -0.55 breaks False
  arm-cells breaking generation: 0

## F. f: FOCUS-style monolingual prior

  [OK] qwen pooled focus_bert: 0.468908 vs 0.4689080183000241
  [OK] qwen pooled synth10_mean - focus_bert: 0.384481 vs 0.38448109800144475
  [OK] gemma pooled focus_bert: 0.363747 vs 0.3637469726013246
  [OK] gemma pooled synth10_mean - focus_bert: 0.419658 vs 0.4196577174274859

## G. g: output calibration for new LLM rows

  [OK] qwen2.5-1.5b_s1 def10: b* 0.0 (calibration F1 0.142 -> 0.142)
  [OK] qwen2.5-1.5b_s1 synth10: b* -0.75 (calibration F1 0.762 -> 0.765)
  [OK] qwen2.5-1.5b_s1 real50: b* 0.0 (calibration F1 0.469 -> 0.469)
  [OK] qwen2.5-1.5b_s1 def10_raw    recall 0.040 precision 0.001 chrF 10.4 breaks True
  [OK] qwen2.5-1.5b_s1 def10_cal    recall 0.040 precision 0.001 chrF 10.4 breaks True
  [OK] qwen2.5-1.5b_s1 synth10_raw  recall 0.196 precision 0.059 chrF 25.8 breaks True
  [OK] qwen2.5-1.5b_s1 synth10_cal  recall 0.176 precision 0.115 chrF 27.3 breaks True
  [OK] qwen2.5-1.5b_s1 real50_raw   recall 0.343 precision 0.148 chrF 29.5 breaks False
  [OK] qwen2.5-1.5b_s1 real50_cal   recall 0.343 precision 0.148 chrF 29.5 breaks False
  [NOTE] qwen2.5-1.5b_s1 def10_raw reproduces 100% of the stored d reading outputs
  [NOTE] qwen2.5-1.5b_s1 synth10_raw reproduces 100% of the stored d reading outputs
  [NOTE] qwen2.5-1.5b_s1 real50_raw reproduces 14% of the stored d reading outputs
  [OK] qwen2.5-1.5b_s2 def10: b* 0.0 (calibration F1 0.178 -> 0.178)
  [OK] qwen2.5-1.5b_s2 synth10: b* 0.0 (calibration F1 0.777 -> 0.777)
  [OK] qwen2.5-1.5b_s2 real50: b* 0.0 (calibration F1 0.466 -> 0.466)
  [OK] qwen2.5-1.5b_s2 def10_raw    recall 0.025 precision 0.001 chrF 17.5 breaks True
  [OK] qwen2.5-1.5b_s2 def10_cal    recall 0.025 precision 0.001 chrF 17.5 breaks True
  [OK] qwen2.5-1.5b_s2 synth10_raw  recall 0.219 precision 0.033 chrF 26.0 breaks True
  [OK] qwen2.5-1.5b_s2 synth10_cal  recall 0.219 precision 0.033 chrF 26.0 breaks True
  [OK] qwen2.5-1.5b_s2 real50_raw   recall 0.340 precision 0.157 chrF 28.7 breaks True
  [OK] qwen2.5-1.5b_s2 real50_cal   recall 0.340 precision 0.157 chrF 28.7 breaks True
  [NOTE] qwen2.5-1.5b_s2 def10_raw reproduces 100% of the stored d reading outputs
  [NOTE] qwen2.5-1.5b_s2 synth10_raw reproduces 100% of the stored d reading outputs
  [NOTE] qwen2.5-1.5b_s2 real50_raw reproduces 17% of the stored d reading outputs
  [OK] qwen2.5-7b_s1 def10: b* -18.25 (calibration F1 0.152 -> 0.259)
  [OK] qwen2.5-7b_s1 synth10: b* -2.5 (calibration F1 0.739 -> 0.747)
  [OK] qwen2.5-7b_s1 real50: b* -0.5 (calibration F1 0.492 -> 0.493)
  [OK] qwen2.5-7b_s1 def10_raw    recall 0.215 precision 0.019 chrF 17.8 breaks True
  [OK] qwen2.5-7b_s1 def10_cal    recall 0.110 precision 0.134 chrF 32.0 breaks True
  [OK] qwen2.5-7b_s1 synth10_raw  recall 0.305 precision 0.055 chrF 30.0 breaks True
  [OK] qwen2.5-7b_s1 synth10_cal  recall 0.287 precision 0.119 chrF 31.8 breaks True
  [OK] qwen2.5-7b_s1 real50_raw   recall 0.403 precision 0.433 chrF 33.4 breaks True
  [OK] qwen2.5-7b_s1 real50_cal   recall 0.402 precision 0.463 chrF 33.6 breaks True
  [NOTE] qwen2.5-7b_s1 def10_raw reproduces 100% of the stored d reading outputs
  [NOTE] qwen2.5-7b_s1 synth10_raw reproduces 100% of the stored d reading outputs
  [NOTE] qwen2.5-7b_s1 real50_raw reproduces 12% of the stored d reading outputs
  [OK] qwen2.5-7b_s2 def10: b* -17.5 (calibration F1 0.164 -> 0.277)
  [OK] qwen2.5-7b_s2 synth10: b* -5.5 (calibration F1 0.747 -> 0.762)
  [OK] qwen2.5-7b_s2 real50: b* 0.0 (calibration F1 0.441 -> 0.441)
  [OK] qwen2.5-7b_s2 def10_raw    recall 0.187 precision 0.018 chrF 18.1 breaks True
  [OK] qwen2.5-7b_s2 def10_cal    recall 0.104 precision 0.117 chrF 31.9 breaks True
  [OK] qwen2.5-7b_s2 synth10_raw  recall 0.317 precision 0.096 chrF 28.3 breaks True
  [OK] qwen2.5-7b_s2 synth10_cal  recall 0.266 precision 0.266 chrF 31.4 breaks True
  [OK] qwen2.5-7b_s2 real50_raw   recall 0.371 precision 0.284 chrF 32.4 breaks True
  [OK] qwen2.5-7b_s2 real50_cal   recall 0.371 precision 0.284 chrF 32.4 breaks True
  [NOTE] qwen2.5-7b_s2 def10_raw reproduces 100% of the stored d reading outputs
  [NOTE] qwen2.5-7b_s2 synth10_raw reproduces 100% of the stored d reading outputs
  [NOTE] qwen2.5-7b_s2 real50_raw reproduces 100% of the stored d reading outputs
  [OK] llama3.1-8b_s1 def10: b* -13.75 (calibration F1 0.117 -> 0.237)
  [OK] llama3.1-8b_s1 synth10: b* -5.0 (calibration F1 0.714 -> 0.730)
  [OK] llama3.1-8b_s1 real50: b* 0.0 (calibration F1 0.474 -> 0.474)
  [OK] llama3.1-8b_s1 def10_raw    recall 0.108 precision 0.046 chrF 6.1 breaks True
  [OK] llama3.1-8b_s1 def10_cal    recall 0.111 precision 0.111 chrF 25.4 breaks True
  [OK] llama3.1-8b_s1 synth10_raw  recall 0.381 precision 0.245 chrF 28.9 breaks True
  [OK] llama3.1-8b_s1 synth10_cal  recall 0.325 precision 0.462 chrF 30.0 breaks False
  [OK] llama3.1-8b_s1 real50_raw   recall 0.455 precision 0.232 chrF 28.1 breaks True
  [OK] llama3.1-8b_s1 real50_cal   recall 0.455 precision 0.232 chrF 28.1 breaks True
  [NOTE] llama3.1-8b_s1 def10_raw reproduces 100% of the stored d reading outputs
  [NOTE] llama3.1-8b_s1 synth10_raw reproduces 100% of the stored d reading outputs
  [NOTE] llama3.1-8b_s1 real50_raw reproduces 7% of the stored d reading outputs
  [OK] llama3.1-8b_s2 def10: b* -13.25 (calibration F1 0.133 -> 0.268)
  [OK] llama3.1-8b_s2 synth10: b* -2.5 (calibration F1 0.726 -> 0.735)
  [OK] llama3.1-8b_s2 real50: b* 0.0 (calibration F1 0.445 -> 0.445)
  [OK] llama3.1-8b_s2 def10_raw    recall 0.069 precision 0.016 chrF 5.2 breaks True
  [OK] llama3.1-8b_s2 def10_cal    recall 0.095 precision 0.063 chrF 24.7 breaks True
  [OK] llama3.1-8b_s2 synth10_raw  recall 0.385 precision 0.247 chrF 27.7 breaks True
  [OK] llama3.1-8b_s2 synth10_cal  recall 0.364 precision 0.327 chrF 28.7 breaks True
  [OK] llama3.1-8b_s2 real50_raw   recall 0.410 precision 0.315 chrF 29.2 breaks True
  [OK] llama3.1-8b_s2 real50_cal   recall 0.410 precision 0.315 chrF 29.2 breaks True
  [NOTE] llama3.1-8b_s2 def10_raw reproduces 100% of the stored d reading outputs
  [NOTE] llama3.1-8b_s2 synth10_raw reproduces 100% of the stored d reading outputs
  [NOTE] llama3.1-8b_s2 real50_raw reproduces 8% of the stored d reading outputs
  break counts {'def10_raw': 6, 'def10_cal': 6, 'synth10_raw': 6, 'synth10_cal': 5, 'real50_raw': 5, 'real50_cal': 5} vs stored {'def10_raw': 6, 'def10_cal': 6, 'synth10_raw': 6, 'synth10_cal': 5, 'real50_raw': 5, 'real50_cal': 5}
  [OK] qwen pooled synth10_cal - synth10_raw: 0.000677 vs 0.0006766411602621425
  [OK] gemma pooled synth10_cal - synth10_raw: 0.001998 vs 0.001997924113792062
  [OK] readings {'fixes_writing': False, 'usage_written_best': True, 'keeps_reading': True}

## H. g2: output calibration fit on monolingual Wikipedia text

  [OK] qwen2.5-1.5b_s1 calibration: 765 sentences, 0 bad, 765 distinct, 1097 held-out occurrences
  [OK] qwen2.5-1.5b_s1 def10: b* -1.0 (calibration F1 0.003 -> 0.003; fp 18934 -> 13200)
  [OK] qwen2.5-1.5b_s1 synth10: b* -4.0 (calibration F1 0.071 -> 0.161; fp 4789 -> 264)
  [OK] qwen2.5-1.5b_s1 def10_raw    recall 0.040 precision 0.001 F1 0.002 chrF 10.4 (mean 30.4) breaks True
  [OK] qwen2.5-1.5b_s1 synth10_raw  recall 0.196 precision 0.059 F1 0.091 chrF 25.8 (mean 30.4) breaks True
  [OK] qwen2.5-1.5b_s1 def10_mono   recall 0.030 precision 0.002 F1 0.003 chrF 14.3 (mean 30.4) breaks True
  [OK] qwen2.5-1.5b_s1 synth10_mono recall 0.106 precision 0.442 F1 0.171 chrF 29.8 (mean 30.4) breaks False
  [OK] qwen2.5-1.5b_s2 calibration: 774 sentences, 0 bad, 774 distinct, 1085 held-out occurrences
  [OK] qwen2.5-1.5b_s2 def10: b* -4.0 (calibration F1 0.002 -> 0.008; fp 19952 -> 2384)
  [OK] qwen2.5-1.5b_s2 synth10: b* -4.0 (calibration F1 0.041 -> 0.119; fp 8231 -> 498)
  [OK] qwen2.5-1.5b_s2 def10_raw    recall 0.025 precision 0.001 F1 0.002 chrF 17.5 (mean 30.1) breaks True
  [OK] qwen2.5-1.5b_s2 synth10_raw  recall 0.219 precision 0.033 F1 0.058 chrF 26.0 (mean 30.1) breaks True
  [OK] qwen2.5-1.5b_s2 def10_mono   recall 0.007 precision 0.006 F1 0.007 chrF 27.7 (mean 30.1) breaks True
  [OK] qwen2.5-1.5b_s2 synth10_mono recall 0.105 precision 0.360 F1 0.162 chrF 29.7 (mean 30.1) breaks False
  [OK] qwen2.5-7b_s1 calibration: 765 sentences, 0 bad, 765 distinct, 1097 held-out occurrences
  [OK] qwen2.5-7b_s1 def10: b* -12.0 (calibration F1 0.033 -> 0.080; fp 8218 -> 1332)
  [OK] qwen2.5-7b_s1 synth10: b* -4.0 (calibration F1 0.121 -> 0.159; fp 2773 -> 1217)
  [OK] qwen2.5-7b_s1 def10_raw    recall 0.215 precision 0.019 F1 0.035 chrF 17.8 (mean 34.9) breaks True
  [OK] qwen2.5-7b_s1 synth10_raw  recall 0.305 precision 0.055 F1 0.094 chrF 30.0 (mean 34.9) breaks True
  [OK] qwen2.5-7b_s1 def10_mono   recall 0.157 precision 0.095 F1 0.119 chrF 29.4 (mean 34.9) breaks True
  [OK] qwen2.5-7b_s1 synth10_mono recall 0.276 precision 0.160 F1 0.202 chrF 32.3 (mean 34.9) breaks True
  [OK] qwen2.5-7b_s2 calibration: 774 sentences, 0 bad, 774 distinct, 1085 held-out occurrences
  [OK] qwen2.5-7b_s2 def10: b* -16.0 (calibration F1 0.028 -> 0.077; fp 8463 -> 743)
  [OK] qwen2.5-7b_s2 synth10: b* -6.0 (calibration F1 0.114 -> 0.166; fp 2714 -> 766)
  [OK] qwen2.5-7b_s2 def10_raw    recall 0.187 precision 0.018 F1 0.033 chrF 18.1 (mean 34.5) breaks True
  [OK] qwen2.5-7b_s2 synth10_raw  recall 0.317 precision 0.096 F1 0.147 chrF 28.3 (mean 34.5) breaks True
  [OK] qwen2.5-7b_s2 def10_mono   recall 0.108 precision 0.099 F1 0.103 chrF 31.5 (mean 34.5) breaks True
  [OK] qwen2.5-7b_s2 synth10_mono recall 0.258 precision 0.274 F1 0.265 chrF 31.5 (mean 34.5) breaks True
  [OK] llama3.1-8b_s1 calibration: 765 sentences, 0 bad, 765 distinct, 1097 held-out occurrences
  [OK] llama3.1-8b_s1 def10: b* -16.0 (calibration F1 0.044 -> 0.094; fp 2181 -> 610)
  [OK] llama3.1-8b_s1 synth10: b* -6.0 (calibration F1 0.307 -> 0.348; fp 965 -> 308)
  [OK] llama3.1-8b_s1 def10_raw    recall 0.108 precision 0.046 F1 0.065 chrF 6.1 (mean 30.6) breaks True
  [OK] llama3.1-8b_s1 synth10_raw  recall 0.381 precision 0.245 F1 0.299 chrF 28.9 (mean 30.6) breaks True
  [OK] llama3.1-8b_s1 def10_mono   recall 0.094 precision 0.130 F1 0.109 chrF 27.1 (mean 30.6) breaks True
  [OK] llama3.1-8b_s1 synth10_mono recall 0.305 precision 0.484 F1 0.374 chrF 30.1 (mean 30.6) breaks False
  [OK] llama3.1-8b_s2 calibration: 774 sentences, 0 bad, 774 distinct, 1085 held-out occurrences
  [OK] llama3.1-8b_s2 def10: b* -16.0 (calibration F1 0.026 -> 0.101; fp 2612 -> 450)
  [OK] llama3.1-8b_s2 synth10: b* -6.0 (calibration F1 0.226 -> 0.292; fp 1545 -> 506)
  [OK] llama3.1-8b_s2 def10_raw    recall 0.069 precision 0.016 F1 0.026 chrF 5.2 (mean 30.3) breaks True
  [OK] llama3.1-8b_s2 synth10_raw  recall 0.385 precision 0.247 F1 0.301 chrF 27.7 (mean 30.3) breaks True
  [OK] llama3.1-8b_s2 def10_mono   recall 0.088 precision 0.094 F1 0.091 chrF 26.8 (mean 30.3) breaks True
  [OK] llama3.1-8b_s2 synth10_mono recall 0.316 precision 0.428 F1 0.364 chrF 29.3 (mean 30.3) breaks True
  break counts {'def10_raw': 6, 'synth10_raw': 6, 'def10_mono': 6, 'synth10_mono': 3} vs stored {'def10_raw': 6, 'synth10_raw': 6, 'def10_mono': 6, 'synth10_mono': 3}
  [OK] qwen pooled synth10_mono - synth10_raw: 0.001998 vs 0.001997924113792076
  [OK] gemma pooled synth10_mono - synth10_raw: 0.002879 vs 0.002878779416145357
  [OK] readings {'fixes_writing': False, 'usage_written_best': True, 'keeps_reading': True}

## Summary

0 flagged item(s):
