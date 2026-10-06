# Translation ranking — instructions

Each row has a Chinese **source** sentence, an English **reference** translation, and two machine translations
(**translation_1**, **translation_2**). The two come from different systems, in random order.

Compare each machine translation to the reference (use the Chinese source to check meaning when helpful) and
fill in two columns:

- `score_1` and `score_2`: give the **better** translation a **1** and the other a **2**.
- If they are equally good (or equally bad), give them the **same** score (both 1 or both 2).

Judge mainly how well each translation conveys the meaning of the reference/source — names, numbers, places,
and rare characters matter. Use fluency only to break near-ties. If the two translations are identical, give
both a 1.

The optional `comment` column is for anything notable. Please work independently and do not discuss items
with other evaluators until everyone is finished. Save your file as `annotator_<yourname>.csv`.
