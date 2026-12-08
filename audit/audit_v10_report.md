# Audit v10 (follow-up experiments a-d)

## A. Training data

  nllb-600M_s1 defsent10: base leak 0; prefix identical True; extra 2543 (expected 2543); not from source 0
  nllb-600M_s1 gsynth10: base leak 0; prefix identical True; extra 2580 (expected 2580); not from source 0
  nllb-600M_s1 synthlate10: base leak 0; prefix identical True; extra 2326 (expected 2326); not from source 0
  nllb-600M_s2 defsent10: base leak 0; prefix identical True; extra 2520 (expected 2520); not from source 0
  nllb-600M_s2 gsynth10: base leak 0; prefix identical True; extra 2580 (expected 2580); not from source 0
  nllb-600M_s2 synthlate10: base leak 0; prefix identical True; extra 2321 (expected 2321); not from source 0
  nllb-3.3B_s1 defsent10: base leak 0; prefix identical True; extra 2543 (expected 2543); not from source 0
  nllb-3.3B_s1 gsynth10: base leak 0; prefix identical True; extra 2580 (expected 2580); not from source 0
  nllb-3.3B_s1 synthlate10: base leak 0; prefix identical True; extra 2326 (expected 2326); not from source 0
  nllb-3.3B_s2 defsent10: base leak 0; prefix identical True; extra 2520 (expected 2520); not from source 0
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

  [OK] qwen LLM reading share native: 2.027283 vs 2.0272832416315127
  [OK] qwen LLM reading share gloss: 0.445062 vs 0.4450624753474753
  [OK] qwen LLM reading share def10: 0.183803 vs 0.1838025391264817
  [OK] qwen LLM reading share synth10: 0.856237 vs 0.8562365037872964
  [OK] qwen LLM reading share gloss_synth10: 0.810107 vs 0.8101070337413676
  [OK] qwen LLM gate (mean real50 - mean): 0.130539 vs 0.13053909042672027
  [OK] gemma LLM reading share native: 1.706047 vs 1.7060472549781867
  [OK] gemma LLM reading share gloss: 0.438534 vs 0.43853397261457394
  [OK] gemma LLM reading share def10: 0.152352 vs 0.15235195023973047
  [OK] gemma LLM reading share synth10: 0.808829 vs 0.8088289922681525
  [OK] gemma LLM reading share gloss_synth10: 0.864321 vs 0.8643211956286986
  [OK] gemma LLM gate (mean real50 - mean): 0.202041 vs 0.20204109416890081
  [OK] qwen2.5-1.5b_s1 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 gloss         recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 def10         recall 0.029 precision 0.0005 emissions 58241 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 synth10       recall 0.182 precision 0.0368 emissions 5136 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 gloss_synth10 recall 0.261 precision 0.0184 emissions 14649 foreign placeholders 0
  [OK] qwen2.5-1.5b_s1 real50        recall 0.391 precision 0.1446 emissions 2801 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 native        recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 mean          recall 0.000 precision n/a emissions 0 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 gloss         recall 0.000 precision 0.0000 emissions 1 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 def10         recall 0.025 precision 0.0008 emissions 30459 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 synth10       recall 0.219 precision 0.0335 emissions 6365 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 gloss_synth10 recall 0.202 precision 0.0297 emissions 6622 foreign placeholders 0
  [OK] qwen2.5-1.5b_s2 real50        recall 0.290 precision 0.3667 emissions 769 foreign placeholders 0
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

## Summary

0 flagged item(s):
