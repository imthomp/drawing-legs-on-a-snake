# Follow-Up Paper Ideas from subchar-mt

Generated 2026-08-13 — content developed during this paper but cut for space (8-page main body limit) or better suited to a dedicated venue.

---

## 1. Phonetic Radical Probe → Distributional Phonological Encoding in CJK Multilingual Models

**Core finding**: mBERT's phonetic radical probe (kPhonetic series, 145 effective classes) is at 3.9× effective chance — above the scrambled control (0.9×) but far below the semantic radical (22.2×). The frequency gradient is non-monotonic (high=1.9×, mid=5.4×, low=2.3×).

**Paper story**: Characters sharing a phonetic component often share Mandarin pronunciation (homophones/near-homophones). The probe recovers phonological neighborhood structure from distributional co-occurrence, not visual glyph structure. This connects to phonological neighborhoods in NLP (homophones appearing in similar contexts), orthographic depth effects, and the question of whether text-only multilingual models capture any phonological structure.

**Extensions to develop**:
- Test on Japanese on'yomi (kJapaneseOn) and Korean Sino-Korean readings (kKorean) — characters that share a phonetic component but in a different language context
- Probe Mandarin tone separately from rhyme — do tonal categories cluster in embedding space?
- Test whether the phonetic probe transfers across writing systems (e.g., characters that appear in both Simplified and Traditional Chinese)
- Multilingual phoneme probing benchmark: does mBERT encode any cross-lingual phonological structure?

**Venue**: EMNLP or COLING, Cognitive Aspects of Computational Language Processing or Multilingual NLP track.

**Relevant code**: `src/probe_phonetic_radical.py`, `results/probing/probe_phonetic_results.csv`

---

## 2. Cross-Script Radical Encoding → General Paper on CJK Structure in Multilingual Encoders

**Core finding**: mBERT and XLM-R encode Kangxi radical membership 9–14× above chance for Japanese-exclusive and Korean-exclusive characters (characters NOT in Chinese WMT19 top-3000). The encoding generalizes to characters encountered primarily in non-Chinese contexts — because radical structure is a property of shared Unicode code points.

**Paper story**: Multilingual encoders implicitly acquire cross-lingual orthographic structure as a side effect of training on multiple languages that share a writing system. CJK is the proof of concept: the same Unicode code points appear in Chinese, Japanese, and Korean text, so the model learns a unified representation of the radical system without ever being told this. General principle: any writing-system property shared across multilingual training data will emerge in multilingual representations.

**Extensions to develop**:
- Expand to Arabic-Persian-Urdu (shared Arabic script, but different orthographic conventions)
- Expand to Han unification vs. regional variants (Traditional Chinese vs. Simplified vs. Japanese simplifications)
- Longitudinal study: does radical encoding strengthen with more multilingual training data?
- Diachronic angle: characters borrowed from Chinese into Vietnamese (Chữ Nôm) — does the model encode radical structure for those too?

**Venue**: ACL main, Multilingual NLP track or Computational Typology workshop.

**Relevant code**: `src/probe_radicals.py`, `results/probing/crossscript_probe_results.csv`

---

## 3. Drift Character Test → Distributional Semantics of Logograms

**Core finding**: 17/17 drift characters (meanings diverged from radical's semantic field) are assigned by the mBERT probe to a different radical. Embedding neighbors cluster by semantic field: 球 (ball/玉jade) → sports implements, 服 (clothing/月moon) → garments, 机 (machine/木wood) → vehicles.

**Paper story**: The probe recovers radical membership as a proxy for distributional semantic field, not as a direct classifier of visual radical identity. This is evidence that Chinese character representations in multilingual models are fundamentally distributional (semantic), not visual. The drift test is a clean diagnostic for distinguishing these two hypotheses.

**Extensions to develop**:
- Curate a larger drift character dataset (the current 17 are hand-picked)
- Test whether a vision-language model (e.g., mBERT with visual input augmentation) assigns drift characters differently
- Comparison with stroke-based or component-based character embeddings — do those show radical-identity encoding rather than semantic clustering?
- Japanese semantic change: 気 (spirit/steam → feeling/mood) — does its radical (water, 水) still cluster semantically?

**Venue**: NAACL or ACL, Semantics track or Cognitive NLP.

**Relevant code**: `src/probe_confusion.py`, `results/probing/probe_drift_results.csv`, `results/probing/probe_top_confusions.csv`

---

## 4. Mechanistic Interpretability: Layer-by-Layer Concept Erasure in CJK Encoders

**Core finding** (already in appendix of subchar-mt): opus-mt front-loads radical encoding at the embedding layer (0.65 COMET drop from layer-0 erasure alone); NLLB-600M distributes it across early transformer layers. The depth gradient follows from unconditional vs. conditional expected value of radical features under each training regime.

**Paper story**: A mechanistic interpretability paper focused on WHERE and HOW CJK character structure is encoded in multilingual encoders. Uses concept erasure, activation patching, and probing as complementary tools. The unconditional/conditional EV framework gives a theoretical prediction that generalizes beyond CJK (any script that's a minority in the training data should show distributed, context-conditional encoding of script-specific features).

**Extensions to develop**:
- Apply to Arabic-script encoders: does an encoder trained heavily on Arabic front-load Arabic morphological structure?
- Apply to Thai/Khmer (languages with no spaces): does word boundary encoding show the same depth gradient pattern?
- Full layer-by-layer analysis for NLLB (currently only 4 conditions in main paper, full in appendix)
- Causal mediation analysis: which attention heads are responsible for the radical-predictive subspace?

**Venue**: EMNLP, Interpretability and Analysis track, or BlackboxNLP workshop.

**Relevant code**: `src/concept_erasure.py` (if exists), concept erasure results in `results/ce/`
