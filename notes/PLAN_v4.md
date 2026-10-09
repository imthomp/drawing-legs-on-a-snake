# v4 plan (2026-10-09): push toward ARR 4 for Jan 4

A. Zero-data generalization (core). Hold out a random 30% of the test-set unknown chars that have mined data (seed 0);
   drop every mined pair containing one; train the fix (frozen, mean init; NLLB-600M first, then 3.3B) on the rest.
   Held-out rows get no gradient -> swap their init at eval time: mean | shuffled | pinyin_str | comp_nbrs (structure) |
   glyph/component predictor (ridge from features -> embedding, fit on known + trained rows) | gloss (CC-CEDICT English
   gloss tokens, model's own embeddings) | gloss+pinyin | shuffled gloss. Metrics on targets involving held-out chars:
   names, content words, COMET. Tests "structure adds nothing" with zero data, and a possible method (dictionary+sound).
B. Breadth: traditional Chinese (FLORES+ zho_Hant), then Japanese kanji. Check data availability first.
C. Contamination-controlled LLM comparison: a Zh->En test set released after Qwen2.5's cutoff, if available.
D. Human eval: 3 annotators (Malaysian + two RM Taiwan); traditional-char column, dictionary allowed, proficiency form,
   all 100 items each, Fleiss kappa + majority vote; update ANALYSIS_PLAN before annotation.
E. Release: OOV-character benchmark (names + content words + human labels).
