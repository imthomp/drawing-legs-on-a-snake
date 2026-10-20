# Audit v6

## A. Contextual dictionary priors (real gaps)

  nllb-600M: 806 sentences, pool match True, items != preds for none
  [OK] nllb-600M gm_first_static delta: 0.0248 vs ZRNllbFirstStaticDelta=0.0248
  [OK] nllb-600M gm_full_ctx delta: 0.0521 vs ZRNllbFullCtxDelta=0.0521
  [OK] nllb-600M gm_full_ctx_py delta: 0.0670 vs ZRNllbFullCtxPyDelta=0.067
  [OK] nllb-600M gm_joint_py_var delta: 0.0707 vs ZRNllbJointPyVarDelta=0.0707
    mean arm identical to the original zero-data run: True
  nllb-600M gemma: 806 sentences, pool match True, items != preds for none
  [OK] nllb-600M_gemma-2-27b-it gm_first_static delta: 0.0310 vs ZRGNllbFirstStaticDelta=0.031
  [OK] nllb-600M_gemma-2-27b-it gm_full_ctx delta: 0.0906 vs ZRGNllbFullCtxDelta=0.0906
  [OK] nllb-600M_gemma-2-27b-it gm_full_ctx_py delta: 0.0868 vs ZRGNllbFullCtxPyDelta=0.0868
  [OK] nllb-600M_gemma-2-27b-it gm_joint_py_var delta: 0.1092 vs ZRGNllbJointPyVarDelta=0.1092
  nllb-600M_s1: 768 sentences, pool match True, items != preds for none
  [OK] nllb-600M_s1 gm_full_ctx delta: 0.0417 vs ZRNllbSplitBFullCtxDelta=0.0417
  [OK] nllb-600M_s1 gm_full_ctx_py delta: 0.0391 vs ZRNllbSplitBFullCtxPyDelta=0.0391
  [OK] nllb-600M_s1 gm_joint_py_var delta: 0.0573 vs ZRNllbSplitBJointPyVarDelta=0.0573
  nllb-600M_s1 gemma: 768 sentences, pool match True, items != preds for none
  [OK] nllb-600M_s1_gemma-2-27b-it gm_full_ctx delta: 0.0547 vs ZRGNllbSplitBFullCtxDelta=0.0547
  [OK] nllb-600M_s1_gemma-2-27b-it gm_full_ctx_py delta: 0.0508 vs ZRGNllbSplitBFullCtxPyDelta=0.0508
  [OK] nllb-600M_s1_gemma-2-27b-it gm_joint_py_var delta: 0.0755 vs ZRGNllbSplitBJointPyVarDelta=0.0755
  nllb-600M_s2: 746 sentences, pool match True, items != preds for none
  [OK] nllb-600M_s2 gm_full_ctx delta: 0.0416 vs ZRNllbSplitCFullCtxDelta=0.0416
  [OK] nllb-600M_s2 gm_full_ctx_py delta: 0.0469 vs ZRNllbSplitCFullCtxPyDelta=0.0469
  [OK] nllb-600M_s2 gm_joint_py_var delta: 0.0617 vs ZRNllbSplitCJointPyVarDelta=0.0617
  nllb-600M_s2 gemma: 746 sentences, pool match True, items != preds for none
  [OK] nllb-600M_s2_gemma-2-27b-it gm_full_ctx delta: 0.0576 vs ZRGNllbSplitCFullCtxDelta=0.0576
  [OK] nllb-600M_s2_gemma-2-27b-it gm_full_ctx_py delta: 0.0630 vs ZRGNllbSplitCFullCtxPyDelta=0.063
  [OK] nllb-600M_s2_gemma-2-27b-it gm_joint_py_var delta: 0.0831 vs ZRGNllbSplitCJointPyVarDelta=0.0831
  nllb-1.3B: 806 sentences, pool match True, items != preds for none
  [OK] nllb-1.3B gm_first_static delta: 0.0409 vs ZRNllbMidFirstStaticDelta=0.0409
  [OK] nllb-1.3B gm_full_ctx delta: 0.0633 vs ZRNllbMidFullCtxDelta=0.0633
  [OK] nllb-1.3B gm_full_ctx_py delta: 0.0931 vs ZRNllbMidFullCtxPyDelta=0.0931
  [OK] nllb-1.3B gm_joint_py_var delta: 0.1030 vs ZRNllbMidJointPyVarDelta=0.103
    mean arm identical to the original zero-data run: True
  nllb-1.3B gemma: 806 sentences, pool match True, items != preds for none
  [OK] nllb-1.3B_gemma-2-27b-it gm_first_static delta: 0.0521 vs ZRGNllbMidFirstStaticDelta=0.0521
  [OK] nllb-1.3B_gemma-2-27b-it gm_full_ctx delta: 0.0955 vs ZRGNllbMidFullCtxDelta=0.0955
  [OK] nllb-1.3B_gemma-2-27b-it gm_full_ctx_py delta: 0.1104 vs ZRGNllbMidFullCtxPyDelta=0.1104
  [OK] nllb-1.3B_gemma-2-27b-it gm_joint_py_var delta: 0.1328 vs ZRGNllbMidJointPyVarDelta=0.1328
  nllb-3.3B: 806 sentences, pool match True, items != preds for none
  [OK] nllb-3.3B gm_first_static delta: 0.0298 vs ZRNllbBigFirstStaticDelta=0.0298
  [OK] nllb-3.3B gm_full_ctx delta: 0.0732 vs ZRNllbBigFullCtxDelta=0.0732
  [OK] nllb-3.3B gm_full_ctx_py delta: 0.1017 vs ZRNllbBigFullCtxPyDelta=0.1017
  [OK] nllb-3.3B gm_joint_py_var delta: 0.1005 vs ZRNllbBigJointPyVarDelta=0.1005
    mean arm identical to the original zero-data run: True
  nllb-3.3B gemma: 806 sentences, pool match True, items != preds for none
  [OK] nllb-3.3B_gemma-2-27b-it gm_first_static delta: 0.0509 vs ZRGNllbBigFirstStaticDelta=0.0509
  [OK] nllb-3.3B_gemma-2-27b-it gm_full_ctx delta: 0.0844 vs ZRGNllbBigFullCtxDelta=0.0844
  [OK] nllb-3.3B_gemma-2-27b-it gm_full_ctx_py delta: 0.1179 vs ZRGNllbBigFullCtxPyDelta=0.1179
  [OK] nllb-3.3B_gemma-2-27b-it gm_joint_py_var delta: 0.1303 vs ZRGNllbBigJointPyVarDelta=0.1303
  nllb-3.3B_s1: 768 sentences, pool match True, items != preds for none
  [OK] nllb-3.3B_s1 gm_full_ctx delta: 0.0299 vs ZRNllbBigSplitBFullCtxDelta=0.0299
  [OK] nllb-3.3B_s1 gm_full_ctx_py delta: 0.0443 vs ZRNllbBigSplitBFullCtxPyDelta=0.0443
  [OK] nllb-3.3B_s1 gm_joint_py_var delta: 0.0651 vs ZRNllbBigSplitBJointPyVarDelta=0.0651
  nllb-3.3B_s1 gemma: 768 sentences, pool match True, items != preds for none
  [OK] nllb-3.3B_s1_gemma-2-27b-it gm_full_ctx delta: 0.0495 vs ZRGNllbBigSplitBFullCtxDelta=0.0495
  [OK] nllb-3.3B_s1_gemma-2-27b-it gm_full_ctx_py delta: 0.0742 vs ZRGNllbBigSplitBFullCtxPyDelta=0.0742
  [OK] nllb-3.3B_s1_gemma-2-27b-it gm_joint_py_var delta: 0.1276 vs ZRGNllbBigSplitBJointPyVarDelta=0.1276
  nllb-3.3B_s2: 746 sentences, pool match True, items != preds for none
  [OK] nllb-3.3B_s2 gm_full_ctx delta: 0.0469 vs ZRNllbBigSplitCFullCtxDelta=0.0469
  [OK] nllb-3.3B_s2 gm_full_ctx_py delta: 0.0590 vs ZRNllbBigSplitCFullCtxPyDelta=0.059
  [OK] nllb-3.3B_s2 gm_joint_py_var delta: 0.0858 vs ZRNllbBigSplitCJointPyVarDelta=0.0858
  nllb-3.3B_s2 gemma: 746 sentences, pool match True, items != preds for none
  [OK] nllb-3.3B_s2_gemma-2-27b-it gm_full_ctx delta: 0.0845 vs ZRGNllbBigSplitCFullCtxDelta=0.0845
  [OK] nllb-3.3B_s2_gemma-2-27b-it gm_full_ctx_py delta: 0.1086 vs ZRGNllbBigSplitCFullCtxPyDelta=0.1086
  [OK] nllb-3.3B_s2_gemma-2-27b-it gm_joint_py_var delta: 0.1193 vs ZRGNllbBigSplitCJointPyVarDelta=0.1193

## B. Recovered share and confirmation range

  [OK] nllb-600M recovered share gm_full_ctx_py: 0.7500 vs ZRRecoveredPyNllb=0.75
  [OK] nllb-600M recovered share gm_joint_py_var: 0.7917 vs ZRRecoveredNllb=0.7917
  nllb-600M: 50-pair reference and zero-data run judged on identical marked sources: True
  [OK] nllb-3.3B recovered share gm_full_ctx_py: 0.9213 vs ZRRecoveredPyNllbBig=0.9213
  [OK] nllb-3.3B recovered share gm_joint_py_var: 0.9101 vs ZRRecoveredNllbBig=0.9101
  nllb-3.3B: 50-pair reference and zero-data run judged on identical marked sources: True
  [OK] confirmation min: 0.0391 vs ZRConfMin=0.0391
  [OK] confirmation max: 0.0590 vs ZRConfMax=0.059

## C. Forgetting, all settings

  zh-nllb: |F|=600 |H|=180 train=12045 test=3186; held-out token in training text: 0; placeholders in original text: 0; substitution exact: True
  [OK] zh-nllb gap closed (encoder gloss): 0.3615 vs FPZhNllbGlossCtxGap=0.3615
    encoder gloss - mean: +4.4 pts, clustered 95% CI [+3.2, +5.7]
  zh-madlad: |F|=600 |H|=180 train=12045 test=3186; held-out token in training text: 0; placeholders in original text: 0; substitution exact: True
  [OK] zh-madlad gap closed (encoder gloss): 0.1375 vs FPZhMadladGlossCtxGap=0.1375
    encoder gloss - mean: +1.9 pts, clustered 95% CI [+1.0, +3.0]
  zh-m2m: |F|=600 |H|=180 train=12045 test=3186; held-out token in training text: 0; placeholders in original text: 0; substitution exact: True
  [OK] zh-m2m gap closed (encoder gloss): 0.2687 vs FPZhMtmGlossCtxGap=0.2687
    encoder gloss - mean: +3.6 pts, clustered 95% CI [+2.2, +5.2]
  ja-nllb: |F|=600 |H|=180 train=15827 test=920; held-out token in training text: 0; placeholders in original text: 0; substitution exact: True
  [OK] ja-nllb gap closed (encoder gloss): 0.5636 vs FPJaNllbGlossCtxGap=0.5636
    encoder gloss - mean: +6.7 pts, clustered 95% CI [+4.2, +9.3]
  de-nllb: |F|=600 |H|=180 train=16391 test=447; held-out token in training text: 0; placeholders in original text: 0; substitution exact: True
  [OK] de-nllb gap closed (encoder gloss): 0.9085 vs FPDeNllbGlossCtxGap=0.9085
    encoder gloss - mean: +57.7 pts, clustered 95% CI [+51.5, +63.9]

## D. Component-meaning control

  [OK] nllb-600M component meanings delta: 0.0000 vs ZRNllbCompMeaningDelta=0.0
  [OK] nllb-1.3B component meanings delta: 0.0087 vs ZRNllbMidCompMeaningDelta=0.0087
  [OK] nllb-3.3B component meanings delta: -0.0012 vs ZRNllbBigCompMeaningDelta=-0.0012

## E. Rebuilt tables

  table_zs.tex: 172 data macros, undefined or unsourced: []
  table_forget.tex: 70 data macros, undefined or unsourced: []

## Summary

0 flagged item(s):
