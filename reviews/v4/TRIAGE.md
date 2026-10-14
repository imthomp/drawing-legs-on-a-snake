# Persona review v4: triage (2026-10-13)

**Scores (Overall):**
- 2.5: r01 sub-character expert, r04 LLM skeptic, r05 vocabulary extension, r08 multilingual
- 3.0: r02 practitioner, r03 statistics, r06 evaluation, r07 Chinese linguist, r09 clarity
- Mean 2.78; the area chair predicts 2.75 (Findings).
- Consensus: the §5 result (new embeddings vs. LoRA/pinyin) is solid. The structure null and §7 zero-data claims are overstated and rest on an unvalidated judge.

## A. Errors and text fixes (no new runs) — do all
1. **Appendix B judge prompt is the old pairwise A/B prompt** (src/llm_eval_v2.py), not the yes/no marked-word judge (7/10 reviewers).
   - Replace it with the llm_word_judge.py prompt.
   - Document the marking, how P(yes)/(P(yes)+P(no)) is computed, and how sentences with several marked characters are handled.
   - Drop or relabel the stale pairwise table (Table 13).
2. **Overclaims vs. the significance pattern:**
   - "every held-out split" (3.3B Traditional is n.s.);
   - "one or two pairs" (3.3B at 2 pairs is n.s.);
   - "at every budget" (600M names unstarred at 5 and 10);
   - "fine-tuning alone does nothing" (Traditional Mandarin 600M LoRA alone +3.2*);
   - "five places ... it does not in any" (four are listed, and radical > mean in 1 cell).
   - Rewrite the abstract, intro and conclusion to match.
3. **Not test-selected:** say that rows are added for every CJK char NLLB maps to <unk> (~23.9k), with pairs mined for all 4,971 that have ≥5 WMT19 occurrences. Reviewer r02 read this as test-set selection.
4. **Init details:** norm rescaling to the mean known norm, how gloss and pinyin vectors are computed, ridge alphas and fitting sets. State that structure ridges are fit on trained rows and the gloss ridge on known rows (an asymmetry r01/r05 raise; see B3).
5. **M2M-100 citation** should be Fan et al. 2021, not the NLLB paper.
6. **1,989 vs. 1,914:** the benchmark covers sentences affected for any of the four models.
7. **WMT24++:** the English side was public before Qwen2.5; only the Chinese side is post-cutoff. Soften the claim.
8. **Cantonese:** narrow to "Traditional-script Cantonese text". The fix is trained on OpenCC-converted Mandarin. Report Cantonese-only vs. shared unknown chars (B5).
9. **Neighbor probe:** the meaning/sound/shape statistics use different reference sets. Present each against its own control and don't rank magnitudes, or standardize (z vs. null).
10. **Memorization argument** ("pinyin saw the same pairs"): pinyin collapses homophones, so it can't memorize char→word. Drop the argument or rephrase it.
11. **Labels:** names/words mean target rates in Tables 1/3 but judge subsets in Tables 4/5/Fig 1. Use "name-only / other sentences" consistently. Use one name for the method.
12. **Appendix cleanup:**
    - drop the off-topic Tables 13–15 (pairwise judges, Zh→Ja, mBERT/XLM-R probes) or move them to a clearly marked legacy section;
    - fill the blank Max-length cell in Table 17;
    - fix the Table 9 bold caption;
    - make the star conventions consistent.
13. **Framing (area chair):**
    - lead with the diagnosis, the structure result and no-data;
    - present LoRA-alone as a sanity check;
    - scope to NLLB and the source side;
    - put the Qwen upper bound in the abstract;
    - add a deployment paragraph (cost, params added, unaffected sentences untouched).

## B. Analyses on existing outputs (CPU / login node) — do all
1. **Structure null as a bound:** CIs and TOST equivalence (margin ±3 pts) for radical/pred vs. mean (zero-data and few-shot); minimum detectable effect. Recast "adds nothing" as "no gain above X".
2. **Character-clustered bootstrap** (resample held-out chars) for zero-data and few-shot; compare with sentence-level.
3. **Weighted vs. equal weight, and the combination vs. each component.** Decide the headline: equal weight is the a-priori choice.
4. **Unaffected sentences:** verify the frozen fix leaves them byte-identical (the strongest deployment argument).
5. **Cantonese-only vs. shared unknown chars,** with pair counts.
6. **Name-target precision audit** (manual sample) + subtypes; false positives (He/Can/Long), partial-name credit.
7. **Judge vs. target per-item agreement;** judge threshold sweep.
8. **Cost:** params added, GPU-hours per fix.
9. **Cascade** from existing outputs: NLLB on unaffected sentences + Qwen on affected ones.

## C. New GPU experiments (cheap first)
1. **Non-Qwen judge** (e.g. Llama-3.1-70B / Gemma-2-27B) on Table 1, zero-data and WMT24++ (self-preference concern; 7/10).
2. **Size-matched byte-fallback LLMs:** Qwen2.5-0.5B/1.5B/3B zero-shot vs. NLLB-600M/1.3B/3.3B (inference only).
3. **Variant-copy init** (Unihan variant / traditional↔simplified row) and **semantic-only vs. phonetic-only component inits.** Zero-data swap at eval, no training.
4. **Compositional structure on unseen chars:** component embeddings trained inside other chars, evaluated on held-out chars (the Saunders-style test, r01's top ask).
5. **Seeds for the few-shot curve** (2 more) and **character-disjoint splits** for zero-data.
6. Later / optional: gloss-in-input baseline; Zh→X with the same fix; non-NLLB zero-data by deleting known-char rows.

## D. Human evaluation (user's decision before sending)
- Power: 50 zero-data items can't detect 4–6 pt differences (r03, r06). Options: more items, or position the human eval as judge calibration only.
- Include Qwen outputs, so judge self-preference can be measured.
- Stratify a calibration sample by judge P(yes).
- No native mainland or Cantonese annotator (r07). Note it as a limitation, or recruit.
- Any change needs ANALYSIS_PLAN amendment 3 before annotation.
