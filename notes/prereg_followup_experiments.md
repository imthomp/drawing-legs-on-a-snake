# Pre-registration: follow-up experiments after the mock review panel (2026-12-07, before any run)

Context: notes/panel_2026-12/triage.md. The panel accepted the reading result (usage pairs beat definition pairs) but
raised four objections: definition and usage arms differ in format (isolated sense vs sentence) as well as content; one
teacher (Qwen2.5-32B) wrote every usage example; 20 examples did worse than 10 in all 8 cells with no explanation; the
paper says nothing about models other than NLLB. One experiment per objection. Splits use the pre-registration's
numbering (files: _s1 = split 2, _s2 = split 3; the pilot splits). Pooled recovered shares, judges (Qwen2.5-32B,
Gemma-2-27B, p_yes > 0.5) and character-clustered CIs exactly as in notes/prereg_review_experiments.md.

## a. Definitions as sentences (format vs content)
defsent10_mean: the same teacher (Qwen2.5-32B-Instruct, greedy) and the same dictionary input as the usage arm, but the
prompt asks for definitional sentences ("X 是/指/的意思是 ..."), not example sentences of use
(src/llm_teacher_data.py --mode defsent); same filters (contains the character, 12-gram leak guard, duplicates); first 10
kept pairs per held-out character; mean start; same training recipe as synth10_mean / def10_mean.
Pre-stated reading: if synth10_mean > defsent10_mean under both judges, the usage gain is content (usage), not format
(sentences); if defsent10_mean >= synth10_mean under both judges, sentence format is enough and the paper's claim
narrows to "sentences, not isolated senses"; mixed otherwise. defsent10_mean vs def10_mean is reported as the format
effect holding content (roughly) fixed.

## b. A second teacher from another family
gsynth10_mean: Gemma-4-31B-it (greedy, vLLM; a newer environment because the project venv's transformers cannot load
it: src/llm_generate.py), the identical usage prompt with the dictionary entry, same filters, first 10 kept pairs, mean
start, same recipe. Gemma-4 is a different family from the Qwen teacher and of similar size. Note: one judge is a Gemma
(Gemma-2-27B); a self-preference effect would show up as a judge disagreement, which we report.
Pre-stated reading: the usage result replicates with another teacher if gsynth10_mean > def10_mean under both judges.
gsynth10_mean vs synth10_mean (teacher dependence) is descriptive.

## c. Why do 20 examples do worse than 10?
synthlate10_prior: the dictionary-prior start (as synth10_prior / synth20_prior) trained on teacher examples 11-20
alone (ranks 10-19 of the same pairs file; characters with fewer than 11 kept pairs get fewer or none).
Let g = synth10_prior - synth20_prior (pooled share). Pre-stated reading, per judge: "later examples are worse" if
synth10_prior - synthlate10_prior >= g/2; "more examples per character hurt (quantity)" if it is < g/2. If the two
judges disagree, mixed. Because ranks 10-19 cover fewer characters, the coverage-matched recomputation
(src/coverage_matched.py logic: sentences whose marked characters all have pairs in every compared arm) is reported
alongside, descriptively.

a-c: both NLLB sizes x splits 2-3 (4 cells), one judge run per cell over mean, gm_full_ctx_py, full50, synth10_mean,
def10_mean, defsent10_mean, gsynth10_mean, synth10_prior, synth20_prior, synthlate10_prior. Re-judged existing arms must
reproduce their stored verdicts exactly (judging is deterministic); a mismatch is an audit failure.

## d. Does it transfer to adding tokens to a decoder-only LLM?
src/llm_newtok.py. Qwen2.5-1.5B-Instruct (tied embeddings, as NLLB) and Qwen2.5-7B-Instruct (untied); the held-out
characters of NLLB-600M splits 2 and 3 (4 cells). Each held-out character is replaced in every input and target by a
fresh token on one of the model's unused rows; all weights frozen except the new rows. Arms: native (original text;
context only), mean, gloss (mean of the CC-CEDICT entry's subword rows: the definition start), def10, synth10,
gloss_synth10, real50 (every mined real pair; the recovered-share reference). Training: zh->en and en->zh chat examples
from every pair, loss on the answer, Adam lr 1e-3, batch 16, 3 epochs. Greedy decoding.
Reading (zh->en, judged sentences of the split, both judges): pooled recovered share (arm - mean) / (real50 - mean).
Writing (en->zh, same sentences): recall / precision of the new tokens against the held-out characters of the reference,
emissions, chrF (new tokens mapped back to their characters).
Validity gate: if real50 - mean (pooled reading accuracy) is not positive with a clustered CI excluding 0 under both
judges, the LLM setup failed and the experiment is reported as uninformative.
Pre-stated readings: (1) reading transfers if synth10 > def10 under both judges; (2) "judge a start on generation"
transfers if gloss breaks generation (new-token precision < 10% or chrF drop > 1 vs mean) in at least 3 of 4 cells while
synth10 does not. Anything else in d is descriptive.

## Not changed
The human evaluation (human_eval/usage_eval/ANALYSIS_PLAN.md) covers the original arms only and is not altered.

## Clarification (2026-12-07, before any result of a-d exists)
d (2): "while synth10 does not" means synth10 breaks generation in none of the 4 cells. Analysis code:
src/followup_analysis.py (a-c), src/llm_newtok_analyze.py (d), written before the runs finished.

## a2. Definitional sentences without pinyin (2026-12-08, after the a-d results, before this run)
Why: after the results, src/pinyin_naming.py found that 39% of the defsent pairs give the character's pinyin in the
English where a translation belongs (usage pairs 6-8%), so defsent partly teaches the character as a name.
defsentnp10_mean: identical to defsent10_mean (same teacher Qwen2.5-32B-Instruct, greedy; same dictionary input; same
definitional instruction) except (1) the prompt adds "Never write the pinyin or any other romanization of the character
in the English; translate what it means instead" (src/llm_teacher_data.py --mode defsent_np) and (2) a filter drops pairs
whose English contains one of the character's toneless pinyin readings as a word, except readings that are common
English words (he, she, an, long, you, single letters; frozen in ENGLISH_READINGS, chosen from usage-pair counts before
this run). First 10 kept pairs, mean start, same recipe, 4 pilot cells, one judge run per cell (tag zsfollow2) over mean,
gm_full_ctx_py, full50, synth10_mean, def10_mean, defsent10_mean, defsentnp10_mean (re-judged arms must reproduce).
Pre-stated reading (as a): usage content, not format, explains the gain if synth10_mean > defsentnp10_mean under both
judges; if defsentnp10_mean >= synth10_mean under both, the earlier format result was a pinyin artifact. Reported with
the share of defsentnp pairs still naming the character by pinyin (src/pinyin_naming.py) and character coverage.

## d, bug-fix rerun (2026-12-08, before the rerun)
The mock panel found that src/llm_newtok.py cut every training prompt to its last 80 tokens, which removed the chat
template and instruction from 34.6% of real50 prompts (synth 0.4%, def 0%); real50 is the denominator of every share.
Fix: prompts are never cut; a pair whose zh or en side exceeds 160 tokens is dropped, same rule for every arm (real50
loses 3-12 of ~12,100 pairs; others none). All d cells are rerun with otherwise identical settings and the pre-registered
readings above are re-applied to the rerun; the first run's numbers are superseded (kept in git history, 8b595f0).
Added, descriptive only: Llama-3.1-8B-Instruct (another family, untied; new rows appended by resizing the embeddings),
same two splits, analysed the same way and pooled with the Qwen cells as a secondary summary ("all6").

## e. Writing with trained rows (2026-12-08, before any run; mock panel 2, notes/panel_2026-12-08/triage.md)
Why: in the writing test (notes/prereg_review_experiments.md A) every parts/sound/definition row was an untrained swap,
while usage and real-data rows were trained, so "only usage can be written" carried the training-path confound that B
removed for reading. Here every arm is trained the same way: src/train_into_zh.py --mode synth (zero-data data plus
the arm's pairs, reversed to English->Chinese), mean start (no --init_override), same recipe and writable set as the
existing synth/few50 writing runs; NLLB-600M and NLLB-3.3B x splits 2-3 (files _s1/_s2), 4 cells. Arms (training files
already built for reading): def10_mean, defsent10_mean, defsentnp10_mean (a2), synth10_mean, nodict10_mean, gsynth10_mean.
Measures (src/into_zh_analyze.py definitions): recall / precision of the held-out characters, emissions, chrF; "breaks
generation" as pre-registered for A (precision < 10% or chrF more than 1 point below the mean row of the same split).
Pre-stated reading: "usage, not definitions, can be written" holds for trained rows if def10_mean and defsent10_mean
each break generation in >= 3 of 4 cells while synth10_mean and gsynth10_mean break in none. If the definition arms
do not break, the writing claim narrows to untrained starts (the paper then says so). Everything else descriptive.

## Outcomes recorded 2026-12-08 (after the runs; analysis code was committed before them)
- a2 (src/followup_a2.py): usage beats defsentnp10_mean under both judges (pre-stated rule met; contrast CIs exclude 0).
  defsentnp10 recovers about the same as defsent10 (within 2 points) while covering fewer characters (filter drops pairs
  that still give pinyin). Pinyin does not explain the usage-definition gap. Audit v10 D: OK.
- e (src/writing_trained.py): pre-stated reading FAILS. No trained arm breaks generation in any cell (0 of 24); all
  write at >= 82% precision. Definitions are rarely written (recall 1-2%), definitional sentences 4-8%, usage 11-18%.
  Per the rule above, the writing claim narrows to untrained starts; the paper says so. Audit v10 E: OK.
- d bug-fix rerun: Qwen2.5-7B and Llama-3.1-8B ran out of GPU memory on real50 (untruncated prompts are longer). Fix:
  oversized batches are split into micro-batches with token-weighted gradient accumulation (same update, one optimizer
  step per batch of 16; MAX_TRAIN_TOKENS=3072; regression test). 1.5B runs completed without needing it, unchanged.
  7B / Llama resubmitted 2026-12-08.

## f. Monolingual-embedding prior, FOCUS-style (2026-12-08, before any code ran; mock panel 2 triage, Isaac approved)
Why: reviewers asked for a zero-data baseline from monolingual embeddings (FOCUS, Dobler & de Melo 2023; WECHSEL).
It is also usage without an LLM: distributional evidence from monolingual Chinese text.
Auxiliary space: the static input (word-piece) embeddings of bert-base-chinese (trained on Chinese Wikipedia only).
Anchors: every CJK character with a pretrained NLLB row that is also a single token in the BERT vocabulary. For each
held-out character that is a BERT token: cosine similarity to every anchor in BERT space, sparsemax over the
similarities (as in FOCUS), row = weighted sum of the anchors' NLLB input embeddings, rescaled to the mean known-CJK
norm (as every other prior). Held-out characters not in the BERT vocabulary keep the mean row (coverage reported).
Evaluation: swapped into the zero-data model exactly as the other priors (src/zs_rich_priors.py path, mean-init
reproduction check), pilot cells (NLLB-600M / 3.3B x files _s1/_s2), both judges; the judge run re-judges mean, full50,
gm_full_ctx_py, synth10_mean, def10_mean and must reproduce their stored verdicts. Name: focus_bert.
Pre-stated readings (pooled recovered share, character-clustered joint bootstrap, per judge):
  (1) "a monolingual prior helps reading" if focus_bert > 0 with CI excluding 0 under both judges;
  (2) "LLM usage beats monolingual usage" if synth10_mean - focus_bert > 0 with CI excluding 0 under both judges.
  Comparison with the dictionary prior (gm_full_ctx_py) and writing behaviour are descriptive.
- f (src/focus_analysis.py), recorded 2026-12-08: both readings hold. focus_bert recovers 47% (Qwen) / 36% (Gemma),
  CIs exclude 0; synth10_mean beats it by 38-42 points, CIs exclude 0. Dictionary prior - focus: 7-12 points, CIs span 0
  (descriptive). Coverage 253/258 per split. Re-judged arms reproduce stored verdicts. Audit v10 F: OK.
- d bug-fix rerun, recorded 2026-12-08 (all 6 cells finished; audit v10 C 0 flags): validity gate passes (+13 / +20
  points). Reading transfers (Qwen cells, pre-registered): synth10 85% vs def10 15-17%; with Llama (all6, descriptive)
  92-94% vs 11-19%. Writing prediction FAILS again: untrained gloss start essentially never emitted; every trained row
  (def10, synth10, gloss_synth10, real50) breaks generation in all 6 cells (precision 0.1-30%, chrF drops). The
  over-production is not a truncation artifact. Next: pre-register an output calibration for new LLM rows.
