# Reviewer 1 (domain: MT, tokenization / vocabulary extension, Chinese NLP)

Paper: "Parts, Definitions, or Usage? What a Pretrained Translation Model Needs to Learn a Character It Cannot Read"
Read: latex/main.tex (with numbers taken from latex/macros.tex and the built PDF), the main and appendix tables, notes/prereg_review_experiments.md, notes/prereg_followup_experiments.md, and selected results/*.json, results/*.csv, src/*.py. I did not read notes/panel_2026-12/ or the human-eval key.

## Summary

NLLB-200 maps many common Chinese characters to `<unk>` (1,048 of the 3,500 Tier-1 characters; 32% of pooled WMT20/21 + FLORES+ sentences are affected; main.tex:49, 79). The fix adds one trainable embedding row per unreadable character and keeps the rest of the model frozen (main.tex:84). For characters with no parallel data, the paper compares three kinds of evidence for the new row: parts (radical, component, glyph and stroke priors), definitions (a CC-CEDICT entry mapped through the encoder as an initialization, or turned into training pairs), and usage (ten or twenty LLM-written example pairs). Each is scored by the share of the gain recovered relative to a reference trained on all real mined pairs (≤50 per character), using two LLM judges (main.tex:86-88). Findings:
- Parts do nothing (0 of 37 comparisons significant).
- The dictionary prior recovers about half the gain.
- Ten LLM examples recover about 80%. The pre-registered 80% bar was narrowly missed in both runs (main.tex:121).
- Removing the dictionary from the teacher prompt does not hurt.
- Definition pairs recover 39–46% and definitional sentences 58–63%.
- A Gemma-4 teacher recovers 95–101% (main.tex:132).

In English→Chinese, untrained priors flood the output while usage-trained rows reach 80–85% precision (main.tex:141; table_writing.tex). The reading ordering carries over to new tokens in frozen Qwen2.5 LLMs, but writing does not (main.tex:150-154). A small Cantonese illustration is included (main.tex:159). The human evaluation section is a placeholder (main.tex:163).

## Strengths

1. **Real, under-documented problem with clean measurement.** The coverage audit makes a concrete case that closed-vocabulary MT is broken for everyday Chinese (main.tex:79). The FLORES+-wide audit showing the three worst varieties are all Chinese is useful.
2. **Good experimental discipline.** Every arm uses one training path and only the evidence changes (main.tex:72). The design has pre-registered decision rules (notes/prereg_review_experiments.md:24-27; notes/prereg_followup_experiments.md:50-61), character-clustered bootstrap CIs (main.tex:88, 201), two judges from different families with agreement reported (main.tex:88), a contamination check (main.tex:123), and missed bars are reported honestly (main.tex:121). This is above the norm for the area.
3. **The confound-isolation experiment is the best part of the paper** (Table 3, main.tex:130-132). It separates information from training mechanism, controls for teacher (no-dictionary prompt, second teacher) and format (definitional sentences), and adds a coverage-matched reanalysis. The format caveat about pinyin in the English side is disclosed (main.tex:132).
4. **Including generation (writing) is a valid point the vocabulary-extension literature tends to skip.** The emission-count reporting (table_writing.tex) makes the failure mode visible.
5. **Frozen model with byte-identical unaffected outputs** (main.tex:99) is a deployable property. The new routing is implemented as stated (src/unk_embedding_init.py:201-215).

## Weaknesses

**W1 [major] The writing claim compares untrained rows to trained rows. It does not compare kinds of evidence.** In Table 4 every parts, sound and definition row is "swapped into the same trained model" after training, so those rows never receive a gradient (main.tex:141; table_writing.tex caption; prereg A, notes/prereg_review_experiments.md:7-9). The usage row (and real data) is trained on pairs. The flooding (thousands of emissions, precision ≤0.5%) is therefore at least as consistent with "an untrained row placed off-centre gets a high output logit" as with anything specific to definitions. The mean row, also untrained, is never emitted (results/into_zh_summary.json, heldout_s1 `mean`: hyp_occurrences 0). Hewitt (2021), already cited at main.tex:72, makes exactly this point about new rows dominating the softmax. That is the reason he recommends mean initialization. The arms that would test "definitions cannot be written" in NLLB were never run in the writing direction: definition pairs (def10), definitional sentences, and the prior plus a few definition pairs. The 10-example usage arm (the reading headline), the no-dictionary arm and the Gemma-4 arm were not run there either. Table 4 uses the 20-example arm (table_writing.tex:20). So the claims in the abstract (main.tex:49, "Usage is also the only zero-data evidence that lets NLLB write the character"), the findings list (main.tex:63) and the conclusion (main.tex:167, "Definitions help a model read the character but not write it") go beyond what was tested. Either run def10/defsent10 en→zh in NLLB, or restate the result as "untrained priors break generation; any trained row we tested does not".

**W2 [major] The LLM writing result contradicts the "weaker form" framing under the paper's own pre-registered criterion.** The pre-registered rule says a row "breaks generation" if precision is below 10% or chrF drops by more than 1 point (notes/prereg_followup_experiments.md:89-90). In the LLM, usage breaks generation in 4 of 4 cells (macros: `\YLlmBrokenSynth{}=4`; precision 3.3–9.6%, chrF −4.0 to −6.1). The untrained definition start breaks in 1 of 4 (`\YLlmBrokenGloss{}=1`, chrF 0.0), and even the real-data reference breaks in 3 of 4. By the pre-registered measure, the definition start is the least harmful option for writing in the LLM. The text at main.tex:154 ("The NLLB lesson holds in weaker form: of the zero-data options, usage writes far better than definitions") picks one comparison (usage vs definition pairs) and leaves out the other. The abstract's "The ordering carries over to new tokens added to a frozen decoder-only LLM" (main.tex:49) is correct for reading only and should say so. The findings bullet (main.tex:64) is closer to accurate. Report the pre-registered verdict plainly: prediction (2) failed, and usage also breaks generation.

**W3 [major] The real-data reference saturates quickly, and the paper never compares LLM data with real data at the same budget.** "Recovered share" uses all ≤50 mined pairs as the denominator (main.tex:86). Each held-out character has about 47 real pairs on average (12,103 extra pairs for 258 characters: data/unk_train_pairs_k50_zs_nllb-600M_s1_few50.jsonl vs …_s1.jsonl). The paper's own real-pair learning curve (results/fewshot_judge.csv, split s1, mean init, Qwen judge, all sentences) shows:
- NLLB-600M: 10 real pairs already recover (0.134−0.066)/(0.155−0.066) ≈ 76% of the 50-pair gain.
- NLLB-3.3B: 2 real pairs recover ≈ 66% and 10 recover ≈ 63%.
- 20 real pairs score below 10 on NLLB-600M (0.122 vs 0.134), the same non-monotonicity the paper leaves unexplained for LLM examples (main.tex:121).

So "ten LLM examples recover about three quarters" means roughly "ten LLM examples are about as good as ten real pairs". That is a useful result, but it is a different and more modest headline than "three quarters of the full-data gain". The abstract's statement that a second teacher recovers "about all of it" (main.tex:49, 132) should likewise be read against a reference that 2–10 real pairs nearly reach. This curve appears only in an appendix figure (main.tex:185-187) and is not cited in the main text. Please add matched-budget real-pair rows (real-k for k=10, 20) to Tables 2/3. Also report absolute judged accuracies: the reference reaches only 16–45% of held-out sentences correct, and the reference gain is 10–19 points (results/confirmation_decision.json, `rate_full50`, `full50_gain`). Shares of a gain that small have wide CIs, as the >100% upper bounds in Table 3 show (table_info.tex:12-16).

**W4 [major] The most realistic zero-data baselines are missing: monolingual data and FOCUS/WECHSEL-style transfer.** "No parallel data" is not "no data". All held-out characters are in the 3,500 most common Chinese characters, and unlimited monolingual Chinese text contains them. Usage evidence is free there: (a) a FOCUS/WECHSEL-style initialization from static embeddings (fastText) trained on monolingual Chinese, mapped into NLLB space over shared characters; (b) back-translating monolingual sentences that contain the character with NLLB itself, or with the 32B LLM already in use. These are the standard tools in the vocabulary-extension literature the paper cites (main.tex:72), and neither is tested. The word "monolingual" does not appear in the paper. The only FOCUS-style row is a "gloss neighbours" prior in an appendix table (table_zs.tex:20), which is a definition-based variant, not distributional. Without (a) and (b), "usage helps most" cannot be separated from "LLM knowledge helps most", and the practical recommendation to generate with an LLM is not compared with the cheaper default. An obvious system-level baseline is also missing: the LLM rewrites the source span into characters NLLB can read (or simply translates). Its cost should at least be discussed next to the one-row fix.

**W5 [major] The same model writes the examples, judges reading, and (in §8) belongs to the student's family. The paper never states this.** Qwen2.5-32B-Instruct writes the usage examples (main.tex:119, 213) and is the primary judge (main.tex:88). The new-token students in §8 are Qwen2.5 models (main.tex:150). The usage row is trained to reproduce the teacher's preferred English rendering of the character, and the same model then decides whether a translation is "correct". The pre-registration names this risk for the Gemma teacher (notes/prereg_followup_experiments.md:58-59), and the data mitigate it somewhat: the Gemma-4 examples score 101% under Qwen, and Qwen's examples score 85% under Qwen vs 78% under Gemma (table_info.tex:12, 16). But the paper should state the overlap, report the per-judge gap as a self-preference check, and note that the Gemma-4 teacher and the Gemma-2 judge share a family. This is a large part of why the pending human evaluation (W6) matters.

**W6 [major] The submission is incomplete: the human evaluation section is a placeholder.** §9 is a red `[PENDING: ...]` note (main.tex:163; visible in the PDF). The appendix licence/annotator text (main.tex:226) and the code URL (main.tex:31) are also pending. Every reading claim rests on two LLM judges whose absolute rates differ by about 2× (main.tex:88), and the Limitations section says the calibrating human evaluation is pending (main.tex:171). I would expect ARR reviewers to treat the paper as unfinished until §9 contains results, especially for "usage minus definitions", which is the planned primary test.

**W7 [major] The motivating case (Cantonese, true zero-data characters) does not support the usage recommendation.**
- Under the only judge/model cell the text reports (Gemma, NLLB-3.3B), the dictionary prior reaches 37% and the LLM examples 35% (macros `\YYueNllbBigGPrior`, `\YYueNllbBigGTeacher`). Definitions are at least as good as usage here.
- Under Qwen every condition sits at 2–6% and nothing is significant.
- The teacher produced usable examples for only 14 of 27 characters (main.tex:159).
- NLLB-600M/Gemma is computed (`\YYueNllbGTeacherDeltaP` p=0.241) but not mentioned, so the reported cell looks selected.

More broadly, the held-out characters are selected from test-set characters that have mined WMT19 pairs (main.tex:86). By construction they are characters with real usage, which the LLM teacher knows well. The headline result is for "characters missing from this corpus", not "characters for which usage data cannot be found". The text partly concedes this (main.tex:159, 171). The abstract and conclusion (main.tex:49, 167) should be scoped accordingly, and the Cantonese numbers should report all four judge×model cells.

**W8 [minor] "Parts do not help" rests on an equivalence margin that is large relative to the effects studied.** The ±3-point margin (main.tex:107; table_zsbounds.tex:22) is compared with a mean→reference gain of only about 10–19 points and a dictionary-prior gain of about 5–8 points (results/confirmation_decision.json). An effect of 3 points would be about 20–30% of the full-data gain, or half the definition effect. Six of the 37 comparisons are not inside even this margin (macros `\SBZsEquiv{}=31` of `\SBZsCells{}=37`). "Bound their effect near zero" (main.tex:60) should be restated relative to the reference gain, for example "less than X% of the full-data gain". The idiom framing (main.tex:66, 167) reads as stronger than the evidence. Parts are also tested only as initializations or as LoRA input. A trained component pathway, which is what the cited from-scratch work (main.tex:70) does, is not tested at the same budget, so the scope "as a prior" should stay explicit.

**W9 [minor] The definition-pair arm is a weak instantiation.** The source is the bare character and the target an isolated sense (main.tex:130). This is far out of distribution for a sentence-level MT model, and the arm also covers fewer characters (main.tex:132). The definitional-sentence control fixes the format but adds pinyin-as-translation in 39% of pairs (main.tex:132). Lexicon-based synthetic data is a stronger definition-only arm with established precedent: substitute the gloss into real sentences, or build pseudo-parallel sentences from dictionary entries (Hu et al. 2019; Peng et al. 2020; Fadaee et al. 2017). Without it, "definitions trained as pairs do no better" (main.tex:61) holds for this particular format only.

**W10 [minor] Positioning against CoLLEGe and DefinitionEMB is slightly off.** main.tex:72 says each "tests understanding" while this paper adds generation.
- CoLLEGe (COLM 2024) produces both input and output embeddings for the new token and evaluates generative tasks such as definition generation. Its arXiv abstract also says it learns from definitions as well as examples, so it is not "one kind of evidence".
- DefinitionEMB evaluates BART-large on summarization, a generation task, according to the arXiv v2 abstract. Its venue is UNVERIFIED: I could not find an Anthology entry, and the bib lists it as arXiv (custom.bib).

The real distinguishing point is narrower: whether the new token itself is emitted correctly in generation. Hewitt (2021) already raised this for initialization, so W1 also affects the novelty claim. The paper's novelty is the controlled comparison of evidence types under a single training path, plus the MT/closed-vocabulary setting. It is not a new method, and the paper should say so plainly.

**W11 [minor] The LLM section uses a different definition prior than NLLB.** "Gloss" in §8 is the mean of the entry's subword rows (notes/prereg_followup_experiments.md:80). In NLLB it is the encoder-mapped entry plus pinyin (main.tex:112). The two are not "as in NLLB" (main.tex:152). In NLLB the plain static "gloss" was the one that flooded output (table_writing.tex). Also, the LLM already reads these characters through bytes, and gains 1.7–2.0× the reference doing so (main.tex:152), so the setup is a simulation. That is fine, but the text should say so.

**W12 [minor] The 10-vs-20 anomaly may be a property of the training recipe.** The same non-monotonicity appears with real pairs (W3), which points to training dynamics such as epochs per character or overfitting of a single row. It should be connected to the real-pair curve rather than left as "we do not explain it" (main.tex:121).

**W13 [minor] The writing evaluation has limited scope.** chrF barely moves even for real data: +0.5–0.9 on a base of about 18 (main.tex:139; results/into_zh_summary.json). A chrF of about 18 for NLLB en→zh is low, and a short explanation would help (script normalization? Traditional/Simplified mix?). The writable set is restricted to the trained rows plus the test characters (main.tex:141). In a real deployment all 23,865 rows would be writable, and the flooding and competition behaviour could differ a lot. The authors acknowledge this, but it limits the deployment claim.

**W14 [style] Small fixes:**
- Table 5 caption defines "n/a = never emitted", but no n/a appears and the zero-emission row shows "0.0%" precision (table_llm.tex).
- Table 3 caption renders the word "dagger" in the PDF instead of the symbol (table_info.tex:19).
- "Qwen2.5-1.5B" vs "Qwen2.5-1.5B-Instruct" is inconsistent between main.tex:150 and the Table 5 caption.
- Gemma-4-31B is used but not cited (custom.bib has no entry). The model exists (Google, April 2026).
- Pei et al. 2025 is cited as arXiv, but arXiv lists it as ACL 2025.
- CoLLEGe is cited as arXiv, but it appeared at COLM 2024.
- Uncited bib entries (minixhofer-etal-2024-zero, meng-etal-2019-glyce, sun-etal-2014-radical) suggest related work was trimmed. Zero-shot tokenizer transfer and Glyce in particular belong in §2.

## Questions for the authors

1. What happens in English→Chinese for rows trained on definition pairs (def10) or definitional sentences, and for the dictionary prior followed by a short training run on any pairs? If those rows write at high precision, is the writing result about training rather than evidence type (W1)?
2. Please give recovered shares for k = 1, 2, 5, 10, 20 real pairs on the same pilot and confirmation splits used in Tables 2/3, so LLM-k and real-k can be compared directly (W3).
3. Did you try a distributional prior from monolingual Chinese (fastText/FOCUS/WECHSEL-style), or back-translated monolingual sentences containing the character? Why is monolingual data excluded from the "no data" setting (W4)?
4. How large is the per-judge gap when teacher and judge are the same model (Qwen→Qwen vs Qwen→Gemma, Gemma-4→Gemma-2 vs Gemma-4→Qwen), and does the human evaluation sample include the Gemma-4 arm (W5)?
5. For Cantonese, what are all four model×judge cells, and does usage beat the prior anywhere (W7)?
6. What are the absolute judged accuracies of mean, prior, usage and reference in Table 2? How many sentences and characters per cell enter the pooled shares?
7. What does writing look like when all 23,865 new rows are writable (W13)?
8. Is the ±3-point equivalence margin pre-registered, and how was it chosen relative to the reference gain (W8)?

## Missing references

(Not checked online unless marked; the citations under W10 were checked against arXiv as noted there.)
- Vocabulary/tokenizer transfer: Minixhofer et al. 2024, *Zero-Shot Tokenizer Transfer* (NeurIPS 2024; already in custom.bib but uncited). Liu et al. 2024, *OFA* (NAACL Findings). Gee et al. 2022, *Fast Vocabulary Transfer*. Mundra et al. 2024, an empirical comparison of vocabulary expansion and initialization. Cui et al. 2023, Chinese-LLaMA vocabulary extension.
- Few-shot / rare-word embedding learning from context: Herbelot & Baroni 2017; Lazaridou et al. 2017; Khodak et al. 2018 (à la carte); Schick & Schütze 2019 (attentive mimicking, form-and-context); Hu et al. 2019 (HiCE); Pinter et al. 2017 (Mimick).
- Rare-word data augmentation and lexicon-based synthetic data for NMT: Fadaee et al. 2017 (ACL); Hu et al. 2019 (domain adaptation by lexicon induction, ACL); Peng et al. 2020 (dictionary-based data augmentation); Arthur et al. 2016 (incorporating discrete translation lexicons).
- Unknown-word handling in NMT: Luong et al. 2015 (rare word problem); Jean et al. 2015.
- Dictionary-in-prompt / lexical constraints as alternatives for the writing direction: Hokamp & Liu 2017; Post & Vilar 2018; Ghazvininejad et al. 2023 (dictionary-based phrase-level prompting).
- Glyph-based Chinese representations: Meng et al. 2019 (Glyce; in bib but uncited); Sun et al. 2021 (ChineseBERT).

## Overall assessment

This is a careful and unusually transparent empirical study of a real and under-reported deployment problem. The information-vs-mechanism experiment (Table 3) is convincing, and I believe its reading-direction conclusion: within this training path, ten LLM-written usage pairs teach a frozen MT model a new character much better than the same dictionary content as pairs or as an initialization. There are three problems with how far the paper takes this:
- The headline numbers are shares of a reference that a handful of real pairs nearly reaches. The honest summary is "about as good as ten real pairs", not "three quarters to all of the full-data gain".
- The writing result, sold as the second main contribution, compares untrained with trained rows. In the LLM it fails the paper's own pre-registered criterion for usage as well.
- The standard zero-parallel-data baselines in this literature (monolingual distributional transfer, back-translation) are absent. The only true zero-data test (Cantonese) favours definitions as much as usage.

Novelty is moderate. The fix itself is standard, and the contribution is the controlled comparison in an MT/closed-vocabulary setting. With the pending human evaluation, matched-budget real baselines, a writing test on trained definition rows, and scoped claims, I would see this as a solid Findings paper, and possibly main conference if the writing result survives W1.

## Scores

- **Overall: 2.5 / 5** (borderline; Findings-level in its current form, not main conference. With W1–W3 and W6 resolved: 3.5, Findings to borderline main.)
- **Soundness: 3 / 5** (reading comparisons are sound and well controlled; the writing claim, the share framing, and missing baselines limit support for the headline claims)
- **Excitement: 2.5 / 5** (a useful, practical, well-executed negative-and-positive result for a niche setting; the method is not new)
- **Confidence: 4 / 5** (I checked the key numbers against results/*.json and the pre-registrations; I did not rerun experiments)
