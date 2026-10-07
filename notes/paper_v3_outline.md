# Subchar v3 outline (DRAFT for Isaac to rework) — Findings-positioned rebuild

Status: drafted 2026-10-07 11:35 while the K=5 seeds / shuffled control / init-distance check finish (~13:40).
Go/no-go at 13:40. Checkpoint: complete draft + human eval by 2026-10-10, else hold for next cycle.

## Working title (reviewer suggestion)
Drawing Legs on a Snake: Missing Characters in Pretrained Chinese MT Need a Slot, Not Their Radicals

## One-sentence thesis
Closed-vocabulary MT models cannot represent many Chinese characters; giving each missing character a trainable
embedding lets the model use training data it previously could not read, while character structure (radicals,
components) adds nothing over a plain slot, and pinyin is a name-only shortcut that damages ordinary words.

## Positioning
Diagnostic + negative result + practical guidance for closed-vocabulary MT models still in deployment.
Not a competitive method: a byte-fallback LLM (Qwen2.5-7B) beats every remedy; say so up front.

## Structure (4 pages)
1. Introduction (~0.6 col)
   - Coverage gap: NLLB covers 3,719 CJK chars; 32% of recent test sentences affected.
   - Long-standing proposal: decomposition. Idiom (short) — structure as the "legs".
   - Contributions: (i) diagnosis; (ii) comparison of remedies on names vs ordinary words; (iii) structure adds
     nothing (init at two budgets, component embeddings, whole-input grid); (iv) honest limits (seen words, LLM).
2. Related work (~0.4 col): sub-character MT; rare/unknown words (Luong, Gulcehre, Sennrich: names transliterate,
   words translate); vocabulary extension + init (Artetxe, Garcia, Hewitt, FOCUS/WECHSEL); glyph/pinyin features
   (Glyce, ChineseBERT); open-vocabulary alternatives (byte BPE, ByT5, CANINE, Salesky).
3. Setup (~0.4 col): models, held-out pool, two target types (names; content words via CC-CEDICT, gloss must be in
   reference), metrics (COMET, MetricX), stats (sentence bootstrap, Holm).
4. Remedies (Table 1 + ~0.8 col)
   - Table 1: untouched | LoRA alone | pinyin input (+LoRA) | component emb. (+LoRA) | char emb. only (frozen) |
     char emb. + LoRA; columns: names, content words, COMET (NLLB-3.3B, NLLB-600M; opus/M2M in appendix or compact).
   - Main method = frozen embeddings only (reviewer); LoRA optional, helps names slightly.
   - Findings: embedding is what lets the model use the data (LoRA alone adds nothing on content words);
     pinyin gets names, damages content words; component emb. helps but trails char emb. ~20 pt on names.
   - Limits in-line: 84% of names / 94% of content words seen in mined data; unseen too thin (state counts).
   - Qwen: one sentence + appendix (beats all; may have seen test sets).
5. Does structure help? (Table 2 + ~0.6 col)
   - Table 2: init mean | radical | pinyin | shuffled pinyin at 5 and 50 pairs; names, unseen names, content, COMET.
   - Radical null at both budgets [+ distance check: radical inits distinct from mean? PENDING 13:40].
   - Sound prior = low-data trade-off: names (incl. unseen) up, content words down at 5 pairs; both vanish at 50.
   - Shuffled pinyin below mean -> the right reading matters.
   - Whole-input decomposition grid + probe/erasure: one sentence each -> appendix.
6. Human evaluation (~0.3 col): word-level, blinded, 100 items [PENDING annotator]; pre-registered plan.
7. Conclusion (~0.2 col): idiom callback: a missing character needs a slot, not its radicals.
Limitations: closed-vocab only; seen-word dominance; init results NLLB-600M (K=5) / two NLLB sizes; single LLM;
Qwen exposure; automatic metrics are proxies; mixed (mean+pinyin) init untested (future work).

## Appendix
Whole-input grid (old Table 2/4), erasure + probing, Qwen details, opus/M2M rows, seen/unseen tables, MetricX,
human-eval protocol, settings + statistics tables, examples, embedding-neighbor probe if clean.

## Numbers this depends on (all from SSOT macros)
content_words.csv, name_recovery.csv, name_seen_unseen.csv, unk_v3_stats.csv, unk_v3_metricx_stats.csv,
k5_stats.csv (3 seeds pending), init_distance.csv (pending), embedding_neighbors.csv (optional).
