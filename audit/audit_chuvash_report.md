# Audit: Chuvash letters

## A. Data

  [DIFF] dev pairs not in train
  [OK] no FLORES+ devtest sentence in any training file
  [OK] real10: 10 pairs per form, each containing it
  [OK] usage10: every pair contains its form (40 pairs, forms ['Ӑ', 'ӑ', 'Ӗ', 'ӗ'])

## B. Arms

  [OK] nllb-600M unk: chrF++ 16.47
  [OK] nllb-600M strip: chrF++ 17.16
  [OK] nllb-600M mean: chrF++ 14.64
  [OK] nllb-600M parts: chrF++ 14.53
  [OK] nllb-600M usage10_mean: chrF++ 15.65, trained on 40
  [OK] nllb-600M usage10_parts: chrF++ 14.57, trained on 40
  [OK] nllb-600M real10_mean: chrF++ 16.50, trained on 70
  [OK] nllb-600M full: chrF++ 20.07, trained on 203178
  [OK] nllb-3.3B unk: chrF++ 20.54
  [OK] nllb-3.3B strip: chrF++ 19.14
  [OK] nllb-3.3B mean: chrF++ 16.43
  [OK] nllb-3.3B parts: chrF++ 19.69
  [OK] nllb-3.3B usage10_mean: chrF++ 16.78, trained on 40
  [OK] nllb-3.3B usage10_parts: chrF++ 19.57, trained on 40
  [OK] nllb-3.3B real10_mean: chrF++ 17.90, trained on 70
  [OK] nllb-3.3B full: chrF++ 22.91, trained on 203178

## C. Readings

  [OK] readings {'parts_help': False, 'usage_helps': False, 'combine': False}

## Summary

1 flagged item(s)
- dev pairs not in train
