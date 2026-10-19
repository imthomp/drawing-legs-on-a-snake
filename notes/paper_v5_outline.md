# v5 outline (draft, 2026-10-19). Apply only if the confirmation runs hold.

## Thesis
A pretrained model that cannot read a token needs meaning, not structure, to start it. For Chinese, a missing character
needs its own embedding: names can be handled by sound, but words need meaning. With no training data, a dictionary
entry read by the model's own encoder and mapped into its embedding space recovers most of what training data would
give. Structure helps only when its parts are themselves meaningful units the model knows (German compound parts, yes;
Chinese radicals, no).

## Title options (user decides)
1. Keep: "Drawing Legs on a Snake: Handling Out-of-Vocabulary Characters in Pretrained Chinese MT"
2. "Drawing Legs on a Snake: Meaning, Not Structure, for Characters a Pretrained MT Model Cannot Read"
3. "Read the Dictionary, Not the Radicals: Initializing Tokens a Pretrained MT Model Cannot Read"

## Structure (8 pages)
1. **Intro.**
   - The gap: NLLB lacks 1,048 of the 3,500 common characters.
   - Names vs words.
   - Contributions:
     - (i) diagnosis + benchmark;
     - (ii) remedies: one embedding per character; pinyin names-only; LoRA nothing;
     - (iii) the dictionary prior for tokens with no data: recovers ~80–90% of trained performance on real gaps, closes ~X% of the gap to the original embedding across 3 model families + Japanese + German;
     - (iv) structure: no benefit for Chinese; helps only where parts carry known meaning.
2. **Related work.** Sub-character; unknown words; vocabulary extension and initialization (WECHSEL/FOCUS/Pfeiffer); dictionary-based embedding prediction.
3. **Gap + benchmark.**
4. **Setup.** Models, remedies, targets, two judges, statistics.
5. **Remedies (Table 1).** Kept compact: remedies, seeds, breadth (Table 2), cost, LLM reference.
6. **Characters with no data: the dictionary prior (core, 2 pages).**
   - Protocol (held-out characters).
   - Priors: mean; structure (all variants, one row group); sound; meaning (first gloss static -> full entry contextual -> + pinyin -> + variant).
   - Table: real gaps, 3 NLLB models, both judges; reference row "with all training pairs".
   - Confirmation on 2 new splits (pre-specified method).
   - Few pairs (figure).
7. **Generalization by forgetting (1 page).**
   - Table: zh-NLLB, zh-MADLAD, zh-M2M, ja-NLLB, de-NLLB × {mean, structure, sound/form, mapped gloss, contextual gloss, shuffled, oracle}, gap closed.
   - German: pieces help (compound parts are meaningful) but less than meaning.
8. **Why structure fails for Chinese.** Bounds; known-fit predictors with CV R²≈0; phonetic priors; drift analysis (appendix); probing (appendix).
9. **Human evaluation.**
10. **Conclusion; Limitations.**
    - Limitations must cover: method chosen from 13 variants, then confirmed on new splits and forgetting settings; the 2:1 weighting; forgetting uses common tokens; LLM judges.

## Numbers needed (macros)
rich priors (3 models × 2 judges), splits s1/s2 confirmation, forget gloss_ctx (5 settings × 2 judges), German table,
"recovered share of full training" = (prior − mean)/(trained − mean) per model.
