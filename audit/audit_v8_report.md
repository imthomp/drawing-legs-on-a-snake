# Audit v8

## A. Training data

  nllb-600M_s1: held-out characters in zero-data text: 0
    synth10: base prefix identical True; extra pairs 2468, not from the teacher 0; max pairs containing one held-out char 22
    synth20: base prefix identical True; extra pairs 4794, not from the teacher 0; max pairs containing one held-out char 40
  nllb-600M_s2: held-out characters in zero-data text: 0
    synth10: base prefix identical True; extra pairs 2472, not from the teacher 0; max pairs containing one held-out char 20
    synth20: base prefix identical True; extra pairs 4793, not from the teacher 0; max pairs containing one held-out char 40
  nllb-600M_s3: held-out characters in zero-data text: 0
    synth10: base prefix identical True; extra pairs 2450, not from the teacher 0; max pairs containing one held-out char 20
    synth20: base prefix identical True; extra pairs 4736, not from the teacher 0; max pairs containing one held-out char 43
  nllb-600M_s4: held-out characters in zero-data text: 0
    synth10: base prefix identical True; extra pairs 2404, not from the teacher 0; max pairs containing one held-out char 20
    synth20: base prefix identical True; extra pairs 4677, not from the teacher 0; max pairs containing one held-out char 40
  nllb-3.3B_s1: held-out characters in zero-data text: 0
    synth10: base prefix identical True; extra pairs 2468, not from the teacher 0; max pairs containing one held-out char 22
    synth20: base prefix identical True; extra pairs 4794, not from the teacher 0; max pairs containing one held-out char 40
  nllb-3.3B_s2: held-out characters in zero-data text: 0
    synth10: base prefix identical True; extra pairs 2472, not from the teacher 0; max pairs containing one held-out char 20
    synth20: base prefix identical True; extra pairs 4793, not from the teacher 0; max pairs containing one held-out char 40
  nllb-3.3B_s3: held-out characters in zero-data text: 0
    synth10: base prefix identical True; extra pairs 2450, not from the teacher 0; max pairs containing one held-out char 20
    synth20: base prefix identical True; extra pairs 4736, not from the teacher 0; max pairs containing one held-out char 43
  nllb-3.3B_s4: held-out characters in zero-data text: 0
    synth10: base prefix identical True; extra pairs 2404, not from the teacher 0; max pairs containing one held-out char 20
    synth20: base prefix identical True; extra pairs 4677, not from the teacher 0; max pairs containing one held-out char 40

## B/C. Judge items and recovered shares

  [OK] pilot qwen pooled synth20_prior: 0.799894 vs 0.7998936511758569
  [OK] pilot gemma pooled synth20_prior: 0.747891 vs 0.7478908644299309
  [OK] confirmation qwen pooled synth10_prior: 0.772735 vs 0.7727347792579543
  [OK] confirmation gemma pooled synth10_prior: 0.766334 vs 0.7663335362656042

## D. Contamination (dynamic-programming LCS and sentence chrF, the full near-duplicate rule)

  sentences 1583 (pipeline 1583); LCS >= 8: 1; chrF >= 50: 0; near-duplicates (either) 1 (pipeline 1)

## E. Into-Chinese

  [OK] nllb-600M full recall: 0.382760 vs 0.38275963518681966
  [OK] nllb-600M full precision: 0.462989 vs 0.46298932384341634
  [OK] nllb-600M synth held-out recall: 0.188224 vs 0.18822393822393824
  [OK] nllb-600M synth held-out precision: 0.805785 vs 0.8057851239669421
  [OK] nllb-600M few50 held-out recall: 0.302124 vs 0.30212355212355213
  [OK] nllb-600M few50 held-out precision: 0.794416 vs 0.7944162436548223
  [OK] nllb-3.3B full recall: 0.437776 vs 0.43777581641659313
  [OK] nllb-3.3B full precision: 0.528597 vs 0.5285968028419183
  [OK] nllb-3.3B synth held-out recall: 0.152510 vs 0.1525096525096525
  [OK] nllb-3.3B synth held-out precision: 0.797980 vs 0.797979797979798
  [OK] nllb-3.3B few50 held-out recall: 0.309846 vs 0.30984555984555984
  [OK] nllb-3.3B few50 held-out precision: 0.794554 vs 0.7945544554455446

## Summary

0 flagged item(s):
