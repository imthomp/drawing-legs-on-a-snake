# Pre-registration: the recipe row in writing (h) and an LLM-rewriting baseline (i)

Isaac approved both ("pre-register and run those jobs!", 2026-12-09). Mock panel 3 (notes/panel_2026-12-08c/triage.md)
raised them. This file was written before any code for h or i existed and before any output of either was seen.
Extra seeds (also in panel 3) are NOT part of this; they wait for the advisors.

## h. Writing with the recipe row
Why: the paper says a row trained on ten LLM-written examples is safe to generate, but no writing run used the
recipe's own row. The runs so far are synth (20 examples, prior start) and synth10_mean (10 examples, mean start).
Run: src/train_into_zh.py --mode synth --heldout_split <sp> --data unk_train_pairs_k50_zs_<m><sp>_synth10.jsonl
--init_override results/unk_v3_zs<sp>/<m>/zs_rich_inits.pt gm_full_ctx_py --tag synth10_prior<sp>. That is exactly the
e recipe (notes/prereg_followup_experiments.md, e) with the dictionary prior as the start. NLLB-600M and NLLB-3.3B x
files _s1/_s2: 4 cells, the same cells as Table 4 and e, so the arm is directly comparable with them.
Measures: those of e (src/writing_trained.py definitions): recall, precision, emissions, chrF, and "breaks generation"
(precision < 10% or chrF more than 1 point below the mean row of the same split).
Reading h1: "the recipe row is safe to generate" holds if synth10_prior breaks generation in 0 of 4 cells. If it breaks
in any cell, the paper drops "safe to generate" for the recipe and says in which cells it breaks.
Descriptive: recall and precision next to synth10_mean, synth (20, prior) and few50.

## i. LLM rewriting of the source (a practical baseline without new rows)
Why: the obvious alternative to teaching the model a character is to remove the character from the input. An LLM
rewrites each sentence so that it no longer contains a character the model cannot read, then the model translates the
rewrite. This needs no training, but it costs one LLM call per affected sentence at inference time, and it cannot help
the model write the character (English->Chinese). The second point is stated, not tested.
Cells: the confirmation cells (NLLB-600M and NLLB-3.3B x splits _s3/_s4), where the headline number comes from.
Sentences: the judged test sentences of each cell (the same list and order as zs_preds_mean.json).
Rewriter: Qwen2.5-32B-Instruct, the LLM that wrote the usage examples, so both routes use the same LLM knowledge.
Greedy decoding, max 256 new tokens, vLLM (src/llm_generate.py). Prompt, fixed now:

    The Chinese sentence below will be translated into English by a machine translation system that cannot read
    these characters: {chars}. Rewrite the sentence in Simplified Chinese so that it means exactly the same thing but
    contains none of those characters, for example by using a synonym or a paraphrase. Keep everything else
    unchanged. Answer with only the rewritten sentence.

    Sentence: {zh}

{chars} = the held-out characters of the cell that occur in the sentence, separated by "、".
Post-processing: first non-empty line, surrounding quotes and whitespace stripped. If the answer is empty or still
contains any held-out character of the cell, the original sentence is used (fallback; the count is reported).
Translation: the cell's zero-data model (results/unk_v3_zs<sp>/<m>/mean_cjk_newrows.pt, held-out rows at the mean
initialization, as in the mean arm), U.translate, the same settings as src/eval_swapped.py. Output:
results/unk_v3_zs<sp>/<m>/zs_preds_rewrite.json. The rewritten sources go to results/rewrite/<m><sp>.json.
Judging: both judges, src/llm_word_judge.py --only_zs, variants mean gm_full_ctx_py full50 synth10_prior rewrite,
tag _zsrewrite<sp>_<m>. The judge sees the ORIGINAL Chinese sentence (marked character), the reference and the
translation, as for every other arm.
Measures: the recovered share of rewrite (pooled over the 4 cells: sum of gains over the mean row divided by the sum of
full50 gains), and the pooled contrast synth10_prior - rewrite in judged-correct points. 95% CIs by the character-
clustered joint bootstrap (recovered_ci.joint_resamples, B = 4,000, one shared draw). Readings, each under both judges:
- i1 "the recipe beats rewriting": the CI of synth10_prior - rewrite lies above 0.
- i2 "rewriting beats the recipe": the CI lies below 0.
- Otherwise "neither is shown better". The paper reports which, whatever it is.
Descriptive: the fallback rate; share of rewrites that differ from the original; recovered shares per cell; whether the
re-judged mean / full50 / synth10_prior items reproduce the stored confirmation judgments (the judge is deterministic).
If rewriting wins on reading, the paper says so and keeps the recipe's case to what rewriting cannot do (writing the
character, no LLM at inference). No other baseline is added after seeing these results.

## Amendment (2026-12-09, after the smoke run, before the full run)
The smoke run (4 sentences per cell, 16 in all, nothing judged) showed the fixed prompt mostly fails: in 11 of 16
sentences the LLM kept the character, because it sits in a name or term with no synonym (赣 in 赣州, the surname 魏,
铀 "uranium"), so the sentence fell back to the original; in one it changed a name (张克俭 -> 张克江). That makes the
baseline a straw man. The prompt is changed once, to let the rewriter write such parts in pinyin or describe a term in
other characters. Everything else is unchanged. This can only help the baseline. The smoke outputs are discarded.
Prompt used for the full run:

    The Chinese sentence below will be translated into English by a machine translation system that cannot read
    these characters: {chars}. Rewrite the sentence in Simplified Chinese so that it means exactly the same thing but
    contains none of those characters. Use a synonym or a paraphrase; if a character is part of a name, or of a term
    with no synonym, write that part in pinyin with tone marks (for example 赣州 -> Gànzhōu) or describe it with other
    characters. Never change any other part of a name. Keep everything else unchanged. Answer with only the rewritten
    sentence.

    Sentence: {zh}

## Order
1. This file (committed first). 2. Code: src/rewrite_baseline.py (prompts / translate stages), src/recipe_analyze.py
(readings h1, i1/i2), tests. 3. Smoke: 16 sentences of one cell, rewrite + translate, no judging. 4. Full runs: 4 h jobs,
1 rewrite job (all cells) -> 8 judge jobs. 5. Outcome recorded below, then audit, macros, paper.

## Outcome (analysed 2026-12-10, src/recipe_analyze.py -> results/recipe_baseline.json)

- **h1 HOLDS:** the recipe row (synth10_prior) breaks English->Chinese generation in 0/4 cells (recall 12-15%,
  precision 86-90%, chrF change -0.12 to -0.28).
- **i: neither i1 nor i2.** The judges disagree in direction. Qwen: rewrite recovers 39% [17, 58] of the reference
  gain, recipe 77% [63, 91]; recipe minus rewrite +5.0 points of judged accuracy [+2.3, +7.6]. Gemma: rewrite 94%
  [76, 117], recipe 77% [65, 88]; recipe minus rewrite -3.0 [-6.7, +0.5]. Rewrite fell back to the original sentence
  for 22-23% of sentences per cell.
- Descriptive (added after the result): the disagreement is about names. On name-only sentences the rewrite (which
  writes tone-marked pinyin that NLLB copies, e.g. "Fù Kūnbǎo"; 33% of rewrite outputs contain a tone mark) beats the
  recipe under both judges (Qwen 20% vs 12% judged correct; Gemma 57% vs 25%). On other sentences the recipe beats the
  rewrite under both (Qwen 20% vs 12%; Gemma 35% vs 31%). Gemma accepts the pinyin names far more often than Qwen,
  which is what flips the pooled direction. Consistent with sec:reading (pinyin recovers names, not words).
