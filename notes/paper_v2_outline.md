# Paper v2 — abstract + outline (draft, 2026-10-02)

All numbers below are from the corrected reruns (v8 grid, concept_erasure_v2, crossscript_v2b,
judgments_v2, unk_train_k50). In the .tex every number is an SSOT macro. [P] = pending job.

## Working title
**Drawing Legs on a Snake: Sub-Character Decomposition Hurts Pretrained Chinese MT — Give Unknown
Characters Embeddings Instead**

## Abstract (draft)
Decomposing Chinese characters into radicals, strokes, or input-method codes is a recurring proposal
for low-resource Chinese MT. We revisit it for pretrained translation models (opus-mt, NLLB-200)
under LoRA fine-tuning, on a held-out newstest sample, with 5 seeds and corrected paired bootstrap
tests. Every alternative to raw characters is worse in every condition: radical, Cangjie, Wubi,
pinyin, byte, and random-index encodings lose 0.34–0.53 COMET from zero-shot through 1,000 training
pairs, and linguistically motivated decompositions are no better than non-linguistic controls;
morpheme and SentencePiece segmentation lose 0.003–0.055. Three LLM judges with randomized
presentation order agree. Pretrained encoders do linearly encode Kangxi radical membership (2–3× the
majority baseline), and a probe trained on Chinese characters transfers to disjoint Japanese and
Korean characters — but concept erasure provides no evidence that this structure is used: a probe
trained on shuffled labels, erased the same way, hurts translation exactly as much. The problem
sub-character methods target is real but narrower: NLLB has embeddings for only 3,719 CJK characters,
so 24% of our newstest sentences contain an unknown character. Decomposing only those characters
(the standard fix) lowers COMET; giving them their own embeddings trained on mined parallel data, with
the model frozen, raises COMET on affected sentences by 0.011–0.023. Radical-informed initialization
of those embeddings is no better than a mean initialization. Keep characters whole; add the ones the
model cannot see.

(≈200 words; trim to venue limit. Numbers to macro-ize: 0.34–0.53, 0.003–0.055, 2–3×, 3,719, 24%,
0.011–0.023.)

## Contributions
1. Controlled evaluation of 10 input representations × 2 pretrained MT models × {0, 50, 250, 1000}
   training pairs × 5 seeds on held-out newstest: raw characters win everywhere; harm is generic
   vocabulary mismatch (radicals ≈ random-index ≈ byte). Replicates on Zh→Ja (NLLB) and with three
   LLM judges.
2. Probing with proper baselines: radical membership is decodable (2–3× majority) and transfers across
   character sets (Chinese → Ja/Ko-exclusive known chars, 3.6–7.6× majority) — while 38–70% of kanji/hanja
   are [UNK] to mBERT/XLM-R.
3. A methods result: matched-rank random-subspace controls are insufficient for concept erasure.
   A shuffled-label-probe subspace removes similar variance and hurts about as much as the radical
   subspace, with small significant differences in BOTH directions (NLLB: radical more harmful at 5/13
   positions, less at 2/13; opus: less at 2/7, never more; joint erasure: radical less harmful in both).
   Claim = no CONSISTENT evidence of use, not "exactly as much".
4. The fix: vocabulary extension for <unk> characters with embeddings trained on mined data
   (frozen model) improves affected sentences; selective decomposition hurts; radical init ≈ mean init.
   Data-matched LoRA comparison [P]; opus-mt replication [P].

## Outline
1. **Introduction** — the decomposition intuition; why pretrained models change the question;
   four findings; "drawing legs on a snake".
2. **Related work** — sub-character NMT (Shi 2015, Zhao 2019, Saunders 2020, Han 2025, Si et al.
   TACL 2023 [fix bib]); BLEU vs neural metrics; probing & control tasks (Hewitt & Liang 2019 —
   verify), INLP (Ravfogel 2020), amnesic probing (Elazar 2021 — verify); vocabulary extension /
   embedding init (Hewitt 2021 blog — verify citability; FOCUS 2023; WECHSEL 2022; ZeTT 2024; OMP
   2025); cross-lingual shared vocabulary (Pires 2019 — fix characterization; Wu & Dredze 2019 —
   verify claim).
3. **Experimental setup** — models; data (WMT19 train pool, held-out newstest-2018 sample of 500,
   unseen-char set with provenance caveat); 10 representations (CJK-only transforms); LoRA config;
   seeds; metrics (COMET primary, corpus BLEU/chrF secondary); statistics (seed-averaged per-sentence
   paired bootstrap, B=10k, Holm over 144).
4. **Decomposition hurts** — Table: ΔCOMET grid (test split); fig: ΔCOMET by train size per rep;
   judges table; Zh→Ja paragraph; BLEU paragraph (BLEU agrees with COMET; no length artifact beyond
   one anecdote) — short.
5. **What the encoder knows** — probe vs majority/shuffled; cross-script transfer table incl. UNK
   fraction; concept erasure figure (radical vs random vs shuffled-probe, per layer, both models) +
   variance removed; interpretation: no causal evidence; the control matters.
6. **Unknown characters: the real gap and a fix** — coverage stats (3,719 known; 24% newstest
   sentences affected for NLLB); selective decomposition (hurts); zero-shot init (no gain); trained
   embeddings (gain); init comparison; LoRA data-matched [P]; opus replication [P]; examples of names
   (赵 → Zhao) [check predictions].
7. **Discussion** — practitioner advice; why decomposition fails (pretraining mismatch); limits of
   probing/erasure.
8. **Limitations** — 2 MT models; unseen set from WMT19 train (likely seen in pretraining) + PUA junk;
   probes on isolated characters; single-step nullspace projection leaves radical info decodable;
   no human eval; activation-patching attempt dropped (method invalid) — mention or omit.
Appendix: full grids (both splits, all sizes), per-layer erasure tables, cross-script full table,
representation examples, hyperparameters, judge prompt + position-bias stats, mined-data stats.

## Dropped from v1 (do NOT reintroduce)
causal "radical structure is used" claim; activation-patching irreversibility; BLEU inflation
artifact; "36× chance"; cross-lingual co-occurrence mechanism; drift test as evidence; old Table 1
numbers (contaminated test set + label bug); old judge numbers; opus-mt Zh→Ja.

## Status 2026-10-02
- main.tex rewritten on this outline; all numbers via scripts/generate_macros_v2.py (898 macros);
  scripts/check_hardcoded.py → 0 literals; bib rebuilt from verified entries; figures from
  scripts/plot_v2_figures.py. Two \PENDING markers: LoRA data-matched control, opus-mt replication.
