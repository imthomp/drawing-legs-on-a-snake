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

  [DIFF] qwen LLM reading share native: 2.034602 vs 2.0272832416315127
  [DIFF] qwen LLM reading share gloss: 0.421244 vs 0.4450624753474753
  [DIFF] qwen LLM reading share def10: 0.175650 vs 0.1838025391264817
  [DIFF] qwen LLM reading share synth10: 0.868674 vs 0.8562365037872964
  [DIFF] qwen LLM reading share gloss_synth10: 0.825224 vs 0.8101070337413676
  [DIFF] qwen LLM gate (mean real50 - mean): 0.130874 vs 0.13053909042672027
  [DIFF] gemma LLM reading share native: 1.727933 vs 1.7060472549781867
  [DIFF] gemma LLM reading share gloss: 0.423764 vs 0.43853397261457394
  [DIFF] gemma LLM reading share def10: 0.152032 vs 0.15235195023973047
  [DIFF] gemma LLM reading share synth10: 0.856455 vs 0.8088289922681525
  [DIFF] gemma LLM reading share gloss_synth10: 0.905349 vs 0.8643211956286986
  [DIFF] gemma LLM gate (mean real50 - mean): 0.198374 vs 0.20204109416890081
  [OK] qwen2.5-1.5b_s1 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 gloss         recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [DIFF] qwen2.5-1.5b_s1 def10         recall 0.040 precision 0.0011 emissions 35986 foreign placeholders 0
  [DIFF] qwen2.5-1.5b_s1 synth10       recall 0.196 precision 0.0593 emissions 3422 foreign placeholders 0
  [DIFF] qwen2.5-1.5b_s1 gloss_synth10 recall 0.285 precision 0.0414 emissions 7125 foreign placeholders 0
  [DIFF] qwen2.5-1.5b_s1 real50        recall 0.351 precision 0.1285 emissions 2833 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 gloss         recall 0.000 precision 0.0000 emissions 1 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 def10         recall 0.025 precision 0.0008 emissions 30459 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 synth10       recall 0.219 precision 0.0335 emissions 6365 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 gloss_synth10 recall 0.202 precision 0.0297 emissions 6622 foreign placeholders 0
  [DIFF] qwen2.5-1.5b_s2 real50        recall 0.321 precision 0.0835 emissions 3750 foreign placeholders 0
  [OK] qwen2.5-7b_s1 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s1 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s1 gloss         recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s1 def10         recall 0.215 precision 0.0190 emissions 11712 foreign placeholders 0
  [OK] qwen2.5-7b_s1 synth10       recall 0.305 precision 0.0552 emissions 5721 foreign placeholders 0
  [OK] qwen2.5-7b_s1 gloss_synth10 recall 0.310 precision 0.0705 emissions 4552 foreign placeholders 0
  [OK] qwen2.5-7b_s1 real50        recall 0.363 precision 0.0914 emissions 4114 foreign placeholders 0
  [OK] qwen2.5-7b_s2 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s2 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s2 gloss         recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-7b_s2 def10         recall 0.187 precision 0.0183 emissions 9971 foreign placeholders 0
  [OK] qwen2.5-7b_s2 synth10       recall 0.317 precision 0.0958 emissions 3225 foreign placeholders 0
  [OK] qwen2.5-7b_s2 gloss_synth10 recall 0.303 precision 0.1053 emissions 2801 foreign placeholders 0
  [OK] qwen2.5-7b_s2 real50        recall 0.314 precision 0.1940 emissions 1577 foreign placeholders 0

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

## Summary

17 flagged item(s):
- qwen LLM reading share native
- qwen LLM reading share gloss
- qwen LLM reading share def10
- qwen LLM reading share synth10
- qwen LLM reading share gloss_synth10
- qwen LLM gate (mean real50 - mean)
- gemma LLM reading share native
- gemma LLM reading share gloss
- gemma LLM reading share def10
- gemma LLM reading share synth10
- gemma LLM reading share gloss_synth10
- gemma LLM gate (mean real50 - mean)
- llm writing qwen2.5-1.5b_s1 def10
- llm writing qwen2.5-1.5b_s1 synth10
- llm writing qwen2.5-1.5b_s1 gloss_synth10
- llm writing qwen2.5-1.5b_s1 real50
- llm writing qwen2.5-1.5b_s2 real50
