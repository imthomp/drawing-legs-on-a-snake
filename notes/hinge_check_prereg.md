# Hinge check: do standard MT metrics misrank remedies for unreadable characters? (written 2026-12-05, before analysis)

**Question.** The paper's evaluation angle only works if sentence-level metrics lead to *wrong decisions* on these
failures, not merely smaller effects. This check decides whether to pursue a main-track evaluation framing.

**Data (existing outputs only, no new runs).** NLLB-3.3B, the 1,914 held-out sentences containing a character it cannot
read; the systems judged in judge_main (untouched, LoRA alone, pinyin, pinyin+LoRA, radical+LoRA, components+LoRA, new
embeddings frozen and +LoRA, gloss and variant substitution with and without LoRA, Qwen2.5 0.5/1.5/3/7B). Scores:
per-sentence COMET-22 (all systems) and MetricX-24 (where computed); both LLM judges (Qwen2.5-32B, Gemma-2-27B);
benchmark name and content-word targets (release/score.py rules).

**Analyses.**
1. Pairwise decisions within the NLLB remedies (practitioner choice, same base model): for every pair, the paired
   bootstrap sign and significance (Holm within metric) under COMET, MetricX, each judge, and the targets.
2. Rank agreement (Kendall tau) between each metric's system ranking and each judge's, over the NLLB remedies and over
   all systems.
3. Segment level: within each system, can COMET / MetricX tell judge-correct from judge-wrong sentences (AUC)? And for
   sentences the fix repairs (untouched judged wrong, fix judged right), the share where COMET also prefers the fix.

**Decision rule (fixed now).**
- **Strong yes (main-track evaluation story):** at least one NLLB-remedy pair where a metric significantly prefers A
  while BOTH judges significantly prefer B (Holm), or tau(COMET, judges) <= 0.4 over the NLLB remedies.
- **Weak (Findings / WMT challenge-set story):** no significant reversals, but the metrics miss most judge-significant
  differences (COMET significant on fewer than half of the pairs both judges find significant), or segment AUC < 0.65.
- **No:** metrics agree with the judges on direction and mostly on significance.
Judges are themselves unvalidated against humans; any "yes" is provisional until the human evaluation.
