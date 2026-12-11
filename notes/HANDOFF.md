# Handoff: subchar-mt, "Drawing Legs on a Snake" (written 2026-10-31; updated 2026-12-04)

Details and history are in notes/research_log.md. This file is the current state and what comes next.

## RESUME HERE (2026-12-10, late night): panel-4 quick fixes applied; prereg w awaits Isaac
No DL_ jobs queued or running. Everything committed and pushed. Gates: prose 0, pdf 0, check_hardcoded 0, pytest,
ruff, repokit 0 errors. Body 7.88 of 8 pages.
- Panel 4 (notes/panel_2026-12-10/triage.md) "claims that must change": all applied except scoping "use does the
  work" in the abstract/intro/conclusion, which waits for experiment w. Exchange rate dropped (from the prior, ten
  examples ~ one real pair, YPriorOnePairShare); margin over tested cells (YMarginTestedShare 27-46%); definitions
  "two fifths to three fifths"; abstract names the missed bar; rewrite names/other split with CIs moved to appendix
  app:rewritesplit (body keeps one sentence); judge kappa (YJudgeKappa) and 65/68 scoped; CIs called single-run;
  per-seed table tab:seeds + split-name mapping in the appendix; reference can exceed 100%; multiplicity, simulated
  scope and A100/H100 sentences in Limitations; seen/new-words paragraph in sec:usage (src/context_split.py).
- Prereg w power-checked (src/wordsplit_power.py): cannot resolve (expected effect 0.6-3 points vs half-width 3-6).
  Recommended NOT running it. NEXT (pending Isaac): scope "use does the work" in abstract/intro/conclusion to what
  the context split shows (examples' lead over the prior comes from words they contain; on new words they match the
  prior and still beat definitions as training pairs).
- Human evaluation is still the critical path (Isaac).

## Earlier (2026-12-08, night): every pre-registered follow-up (incl. g2) is done and in the paper
No DL_ jobs queued or running. Everything committed and pushed. Gates: prose 0, pdf 0, check_hardcoded 0,
pytest, ruff, audit_v10 0 flags, audit_chuvash 0 flags. Body 7.93 of 8 pages (no room: any addition needs a trim).
**Results now in the paper:**
- f (FOCUS-style prior, bert-base-chinese): 36-47% recovered (CIs exclude 0); usage leads by 38-42 points.
- Chuvash (notes/prereg_chuvash.md): none of the 3 readings holds; parts help 3.3B only (+3.3 chrF++); LLM usage fails
  (Gemma-4 teacher usable for 4/7 forms); mean row is worse than <unk>. Appendix app:chuvash + Limitations.
- LLM rerun (Qwen2.5-1.5B/7B + Llama-3.1-8B, bug-fixed, no truncation): reading transfers (usage 85-94% vs definitions
  11-19%); every trained row is still over-produced in writing (not a truncation artifact). The untrained rows are never
  emitted. results/llm_newtok/ per-arm predictions (37 MB) are tracked like results/unk_v3/ (the audit reads them).
- MetricX cross-check (other session, audit/mtscore_metricx_report.md): corpus delta reproduces; never make
  per-segment MetricX claims. Cleanup done (legacy CSVs -> results/legacy/, model dirs symlinked to archive).
**g DONE (2026-12-08, notes/prereg_llm_calibration.md; audit_v10 G 0 flags):** a logit bias fit on the teacher's
held-out examples 11-20 does NOT fix LLM writing (usage still breaks in 5/6 cells; bias small because the rows already
look calibrated on teacher-style text, F1 0.71-0.78). Usage still written best (holds); reading unchanged (holds). The
bias does catch definition rows in 7B/8B (+14-20 chrF). In the paper: sec:llm "Calibration" paragraph, intro bullet,
Limitations. **g2 DONE (2026-12-08, notes/prereg_llm_monocal.md; audit_v10 H 0 flags):** bias fit on Chinese Wikipedia with free
generation (data/mono_calib_s{1,2}.jsonl not committed: regenerate with src/mono_calib_data.py). Reading 1 (fixes
writing) FAILS: usage still breaks in 3/6 cells (Qwen-7B both, chrF 2.6-3.0 below mean; Llama s2 by 1.03). It is a real
improvement: |b*| 4-6, usage precision 3-25% -> 16-48%, F1 0.06-0.30 -> 0.16-0.37. Readings 2 and 3 hold. Definition
rows want b* -16 (grid edge) and still break everywhere. Paper: sec:llm Calibration paragraph rewritten (g + g2), intro
bullet. Output calibration of new LLM rows remains open (Limitations unchanged).
Body: Limitations starts p9 (reportkit 8.08 incl. heading; 0 gates). No room for more text.
**Panel 3 DONE (notes/panel_2026-12-08c/, triage.md):** 2.5 / 3 / 3, all Findings. Abstract/intro reframed method-first
(5e7caf1, DRAFT for Isaac's markup; previous version at edbeeaf). All three reviewers: method claims are the weakest
part ('five to ten real pairs', 'safe to generate' untested for the recipe row, confirmation bar missed). Verified bugs
fixed (page overflow, stale Limitations, Gemma seed count). Margin now stated as 18-23% of the reference gain.
**Advisors (corrected 2026-12-08 from Isaac's email history):** Steve Richardson read the October draft; Dr. Ringger
received it but never opened it (knows the paper only from a short email summary). Richardson said it needed "quite a bit more work", and Ringger asked Isaac to pick ONE paper (Isaac paused this one).
The update is a reply in that thread to both advisors, combined with the other projects' updates and drafted in the
mt-rl-policy-effects session; do not send a separate one. **RUNNING (2026-12-09, Isaac approved all three):**
- h (notes/prereg_recipe_baseline.md): recipe row (synth10_prior) in writing, 4 DL_intozh_synth10_prior jobs.
- i: LLM-rewriting baseline (prompt amended once after the smoke; see prereg), DL_rewrite -> 8 DL_judgerewrite.
- s (notes/prereg_seeds.md): seeds 1-2, 64 trainings + post/pack/judges (DL_seed_*), suffix <sp>r<seed> with
  symlinked data (scripts/slurm/submit_seeds.sh links), --untagged_seed. Placement: soonest A100/H100, never standby.
**Seeds status 2026-12-10:** last two 3.3B chains running (s1r2 prior, s4r1 synth10/20 training), then pack + judges.
h/i ANALYSED 2026-12-10 (notes/prereg_recipe_baseline.md Outcome): h1 holds; i neither (judges split, rewrite wins on
names, recipe on other words); IN the paper (sec:usage paragraph, Setup, sec:writing, Limitations). s1r2 3.3B chain resubmitted on A100 (prior 16267492 ->
pack 16267493 -> judges 16267507/16267522); seeds DONE and analysed 2026-12-10 (s1, s3, s4 hold; s2 fails: ten vs twenty is noise);
IN the paper (headline numbers seed-averaged, ten-vs-twenty = noise; tab:remedies moved to appendix to fit).
Framing DECIDED 2026-12-10: analysis-first. Panel 4 DONE (3/3/3.0; notes/panel_2026-12-10/triage.md).
Context split done (src/context_split.py): examples' lead over the prior is not established in new contexts; examples
beat definitions there. prereg w (notes/prereg_wordsplit.md) DRAFTED, awaiting Isaac's approval; then implement
(heldout_chars --exclude_splits, wordsplit data, submit script) and launch. Quick fixes from the triage: in progress.
Human eval (Isaac) is the critical path.
**Isaac's line edits applied 2026-12-10:** abstract tightened; "arm" -> "condition" everywhere; "examples" defined once
(use = example sentences); real pair, condition, cell defined in Setup; idiom removed; colons/semicolons cut in body;
new body figure fig:evidence (src/plot_evidence.py) with tab:info moved to the appendix; contamination detail moved to
the appendix; table ranges as [min, max]; General Standard table cited (prc-2013-general); CJK mono font set (the 【】
of the judge prompt were missing before). Body 7.91 of 8 pages. Zero-data example tab:zsexample added in the body
(镁; src/zero_data_example.py); Cantonese moved to the appendix to fit. Body 7.87 of 8.
When done: `PYTHONPATH=src .venv/bin/python src/recipe_analyze.py` (h, i) and `src/seeds_analyze.py` (s); outcomes into
the preregs, audit_v10 sections, macros, paper (headline numbers switch to seed-averaged estimates).
**Next: Isaac decides framing (recommend analysis-first + one hedged recipe sentence) and whether to run the recipe-row
writing test / extra seeds; then apply the triage S fixes.**
Isaac: read the paper, human-eval packet, renew cluster account (expires ~Jan 5).

## Earlier (2026-12-08, late) (2026-12-08, late): a2 and e done and written in; d rerun for 7B/Llama running
**Running:** DL_newtok_{s1,s2}_{qwen2.5-7b,llama3.1-8b} (4 GPU jobs, 2:30 limit, started ~now) + 8 judge jobs
(afterok). First attempt ran out of GPU memory on real50; fixed with token-weighted gradient accumulation
(src/llm_newtok.py micro_batches, MAX_TRAIN_TOKENS=3072; same update). Qwen2.5-1.5B rerun + judges are done.
When they finish: `PYTHONPATH=src .venv/bin/python src/llm_newtok_analyze.py`, regenerate macros, rewrite the LLM
section + Table (sec:llm, table_llm.tex) and the intro LLM bullet, add Llama to audit/audit_v10.py section C (LLMS
list), rerun the audit (C currently shows 17 expected DIFFs: llm_newtok.json is from the old truncated run).

**New results today (all pre-registered, audited in audit_v10 D/E, in the paper):**
- a2, definitional sentences with pinyin forbidden: 58-61% recovered (vs 58-63% with pinyin), usage 20-24 points
  ahead, CIs exclude 0 (both judges). 0.6% of pairs still give pinyin (was 39%). Covers fewer chars (190-202 vs
  252-255 of 258). Pinyin does not explain the gap.
- e, writing with trained rows: pre-registered prediction FAILED. 0 of 24 trained arm-cells break generation; all
  >= 82% precision. Recall: definitions 1-2%, definitional sentences 4-8%, usage 11-18%, real 28-34%. Writing claim
  narrowed (abstract, intro, sec:writing, conclusion): untrained priors break writing; trained rows are safe; usage is
  written most often.
- Stats: every pooled CI now uses one shared character draw across cells (recovered_ci.joint_resamples); CIs widened
  (all-8 synth10 Qwen 69-93%); defsent - def CI now includes 0 under Qwen (text never claimed it excluded 0).
- Framing fixes: pre-registration scope stated exactly; confirmation splits share 227/443 characters with the pilot
  (stated); abstract headlines the confirmation run; few-seed claim is for <= 2 real pairs (fixed); Qwen is both teacher
  and judge (disclosed; Gemma teacher wins under Qwen judge); all four Cantonese cells reported; real-pair equivalent
  (10 LLM examples ~ 5-10 real pairs, descriptive); def10 median 2 distinct senses (32% one sense); contamination check
  over all teacher files (2 near-duplicates of 1,583, all in nodict). Table info caption dagger bug fixed.

**Still to do (Isaac approved the main-track list):** missing citations (a la carte, HiCE, Herbelot & Baroni; CoLLEGe
-> COLM 2024, Pei -> ACL 2025, Gemma-4; verify via Crossref/ACL); absolute accuracy columns in Tables usage/info/llm;
main-text figure (reading share vs writing recall per evidence type); generation calibration for LLM rows (after d);
monolingual-embedding (FOCUS-style) baseline: pre-register then run; more languages: present the low-resource
diacritic-letter option (Chuvash, Meadow Mari, Khakas, Karakalpak; Tamasheq) to Isaac. Isaac: read paper, human-eval
packet, renew cluster account (expires ~Jan 5).

## Earlier state (2026-12-08, afternoon)
No DL_ jobs queued or running. Everything committed and pushed.

**Results (notes/prereg_followup_experiments.md; results/followup_abc.json, results/llm_newtok.json):**
- a, definitional sentences: 58-63% recovered vs usage 78-85%; usage - defsent 20-22 points, CIs exclude 0 (supported:
  content, not format). Defsent beats bare definitions by 18-19 points on all sentences but only 4-6 on coverage-matched
  ones. Caveat found after the results (src/pinyin_naming.py, descriptive): 39% of defsent pairs give the character's
  pinyin in the English (usage 6-8%); disclosed in the text and Limitations.
- b, Gemma-4-31B teacher: 95-101% recovered, 55 points above definitions, 15-16 above the Qwen teacher (both judges,
  CIs exclude 0). Usage replicates; the teacher matters.
- c, examples 11-20: pre-stated g/2 rule split between the judges; every CI spans 0, including the 10-vs-20 gap itself.
  Reported as unexplained noise.
- d, new tokens in Qwen2.5-1.5B/7B: validity gate passed (real50 - mean +13 / +20 points). Reading transfers: usage 81-86%
  vs definitions 15-18% (gloss start 44-45%). The pre-registered writing prediction FAILED: the untrained gloss start is
  essentially never emitted (the model writes the character through its own tokens), while every trained row is
  over-emitted (usage precision 3-10%, definitions 0.1-2%, even real50 9-37%). Reported as such in a new section.
- Audit: re-judged existing arms reproduce all stored verdicts; audit/audit_v10.py recomputes everything with fresh code.

**Next:** Isaac reads the revised paper (abstract and intro updated; body 6.8 of 8 pages). Optionally re-run the mock
panel on the revision. Human-eval packet still to send. Decide main track vs Findings. Possible follow-up: a defsent
arm with a prompt that forbids pinyin in the English (would close the caveat on a).

**Panel fixes done (no decision needed):** split numbering now follows the pre-registration ($s_1$ selection, pilot
$s_2,s_3$ = files _s1/_s2, confirmation $s_4,s_5$ = files _s3/_s4); clustering sensitivity (src/cluster_sensitivity.py:
connected components instead of the first character moves no CI endpoint by more than 8 points and no conclusion flips;
24% of judged pilot sentences have more than one held-out character); claims narrowed (parts "in the models we test";
writing: 6 of 7 break and pinyin is never emitted; writable-set scope and the precision/recall trade-off stated);
coverage-matched result labelled descriptive; CoLLEGe and DefinitionEMB contrasted in related work; FOCUS, MT-Patcher
and SynOPUS bib entries completed from Crossref; audit v8 now recomputes the chrF half of the contamination rule (1 of
1,583 near-duplicates, matches; 0 flags). All gates at 0.

**Still open:** Isaac reads the abstract and paper; human-eval packet to >= 2 native annotators; responsible-NLP
checklist, AI-assistance disclosure, anonymous code link; possibly a main-text figure; main track vs Findings after a-d.

## Earlier state (2026-12-07, evening)
**Reviewer experiments (notes/prereg_review_experiments.md), both preregistered readings favour usage:**
- B, information matching (results/reviewer_information.json; 4 cells, pooled within judge, Qwen / Gemma):
  nodict10_mean 0.902 / 0.851, synth10_mean 0.853 / 0.783, prior 0.544 / 0.488, def10_mean 0.456 / 0.395.
  Usage criterion met. Asking the teacher with no dictionary entry is at least as good as with it, so the gain comes from
  usage sentences, not from the dictionary's information. Definitions trained through the same path do worse than the
  encoder-read prior.
- A, writing (results/reviewer_writing.json): every structure and definition initialization (radical, pred_struct,
  pred_glyph, gloss, gloss_mapped, prior) "breaks generation" in 4/4 cells (precision < 1%, chrF drops). pinyin never
  emits (0 emissions, so it is not "broken", it just never writes). The writing result replicates on _s2 (600M synth recall 0.189
  at 0.818 precision; 3.3B 0.196 at 0.853).
- Caveats to state in the paper: def10 covers 228-237 of 258 held-out characters (characters without a CC-CEDICT
  entry get no pairs) vs 249-251 for synth10 and 243-249 for nodict10. def10 inputs are the isolated character, so
  "definition vs usage" also differs in input format (bare character vs sentence). The preregistration gives no
  similarity tolerance, so report the observed differences. nodict >= synth probably holds only because Qwen already
  knows these common characters (Cantonese: the teacher covered only 14/27).
- Independent audits: audit/audit_v9.py (fresh code, 0 flags: training rows, items == preds, pooled shares, usage
  criterion, writing recall/precision/emissions for every family). Codex's COMET-22 rerun via mtscore
  (audit/mtscore_comet.py, job 16146931): 1,914 pairs, delta matches to 6e-10, passed
  (audit/mtscore_comet_full_comparison.json).

**Done later on 2026-12-07 (evening):**
- Coverage-matched robustness check (prereg addendum, descriptive): src/coverage_matched.py -> results/coverage_matched.json.
  Usage beats definitions by 26-31 points on the 83% of sentences all arms cover (CIs exclude 0). Dictionary in the prompt:
  no evidence that it helps (most CIs include 0; Gemma matched: no-dictionary significantly better). def10 vs prior: CIs include 0.
- **Paper rewritten around Framing Y** in latex/main.tex ("Parts, Definitions, or Usage? ..."); the old paper is
  latex/archive/main_framing_x_2026-12-07.tex. New generated tables: table_usage, table_info, table_writing; new Y* macros
  in scripts/generate_macros_v2.py. New citations checked against arXiv/Crossref. The body is 5.3 of 8 pages.
  Gates: check_hardcoded 0, reportkit prose 0 / pdf 0 (reportkit.toml added), repokit OK, pytest + ruff clean.
- Isaac has not yet reviewed the abstract or paper.
- Mock three-reviewer ARR panel completed; reviews and triage are in `notes/panel_2026-12/`.

**Next:**
1. Isaac reviews the abstract and paper.
2. Human eval (Isaac approved the design 2026-12-07): plan human_eval/usage_eval/ANALYSIS_PLAN.md (committed before
   annotation). The packet is built: human_eval/usage_eval/items.csv (200 items, 862 outputs) + INSTRUCTIONS.md. Send it to
   >= 2 native annotators. key.csv and sample.json (secret seed + weights) are gitignored and exist only on the cluster
   copy: do NOT delete or regenerate them, or the labels cannot be decoded. Score with
   `PYTHONPATH=src .venv/bin/python src/usage_eval.py score human_eval/usage_eval/annotator_*.csv`, then add HE macros and
   replace the PENDINGNOTE in §9 of latex/main.tex.
3. Then the next ARR cycle.

## HISTORY (superseded resume block, 2026-12-07 midday): reviewer experiments running
Isaac authorized drafting from Framing Y. The draft is in `latex/framing_y_draft.tex` and uses generated macros for
all empirical quantities. The abstract currently uses completed pilot, confirmation, and initial writing results.

- Independent COMET-22 scoring audit: `audit/mtscore_comet.py` checks `VNllbBigHeldLoraEmb` (new embeddings
  + LoRA vs. untouched NLLB-3.3B on affected held-out sentences) through the existing mtscore parquet CLI.
  The fixed slice passed and Slurm job 16146931 advanced to the full comparison. Audit artifacts are under
  `/nobackup/archive/usr/it238/scratch_mtscore_comet.XC2tQxF9/`.

Reviewer analysis jobs are queued with successful-completion dependencies on the existing GPU jobs:

- Writing analysis: 16146927. Runs `into_zh_analyze.py` and the independent raw-prediction checks in
  `reviewer_analysis.py writing`, then writes `results/reviewer_writing.json`.
- Information-matching analysis: 16146928. Runs `reviewer_analysis.py information`, which checks training rows and
  independently recomputes rates from the raw judge items, then writes `results/reviewer_information.json`.

The no-dictionary teacher job 16145478 completed successfully. All dependent no-dictionary training jobs have started.
The generation counts and filter outcomes are in `results/llm_teacher_nodict_stats.json`.

After both reports exist, check their Slurm exit states, review the preregistered contrasts, and use the verified results
to update the draft and `notes/five_questions.md`. The preregistration gives no numeric tolerance for deciding whether
definition-only and usage recovered shares are similar. Report the observed difference without inventing a cutoff.

### Earlier scheduler snapshot
**Status at Mon 2026-12-07 09:05:** 17 DL_ jobs running, 16 pending, none failed. DL_defpairs done
(data/definition_pairs.jsonl); DL_teacher_nodict writing data/llm_teacher_nodict_pairs.jsonl (resumable: rerun
`src/llm_teacher_data.py --splits _s1 _s2 --no_dict --prefix llm_teacher_nodict` if it times out, then resubmit the
nodict10_mean trainings). Check with `squeue -u $USER`; never move jobs to standby (preemption cancels them).

- Framing chosen with an independent reviewer: **"Parts, definitions or usage?"** (notes/framing_comparison.md).
- Done today: contamination check (1/1,583 near-duplicates; no effect), clustered CIs (results/recovered_ci.json; usage
  0.72-0.90 vs definition 0.47-0.61 over 8 cells), independent audit v8 (0 flags). See research_log 2026-12-07.
- RUNNING (scripts/slurm/submit_review_experiments.sh; names DL_intozh_swaps*, DL_intozh_synth_s2*, DL_intozh_few50_s2*,
  DL_teacher_nodict, DL_defpairs, DL_{synth,nodict,def}10_mean*, DL_packinfo*, DL_judgeinfo*). When done:
  - writing test: `PYTHONPATH=src .venv/bin/python src/into_zh_analyze.py` (now covers _s1 and _s2 and every swapped
    initialization); apply the pre-stated reading in notes/prereg_review_experiments.md (A);
  - information matching: pooled recovered shares of synth10_mean / nodict10_mean / def10_mean from
    results/llm_word_judge_zsinfo_s{1,2}_<model>{,_gemma-2-27b-it}.csv (adapt pilot_decision.read_rates / decide, or a
    small script + test); apply the pre-stated interpretation (B).
  - rerun audit_v8-style checks for the new arms; update five_questions.md, research_log, this block.

## HISTORY (superseded resume block, 2026-12-07): all experiments finished; decisions pending with Isaac
- **Pilot:** PARTIAL by 0.0001 (synth20_prior 0.7999 / 0.748). **Confirmation:** NOT CONFIRMED by the pre-registered rule
  (synth10_prior 0.773 Qwen / 0.766 Gemma vs 0.80 / 0.70; 4/4 cells beat the prior). Across 8 cells LLM-written examples
  recover ~75-80% of the full-data gain vs ~50-55% for the dictionary prior; claim "about three quarters", never ">= 80%".
- **Into-Chinese:** the full fix makes NLLB write 38% / 44% (600M / 3.3B) of the characters it could not produce, at 46-53%
  precision; for held-out characters LLM examples give 19% / 15% recall at ~80% precision (49-62% of real-data recall),
  while the dictionary prior alone floods the output (precision < 1%, chrF -5.3 on 600M).
- **Cantonese:** illustrative case only (49 sentences; 3.3B/Gemma significant; Qwen judge at floor).
- Results: results/pilot_decision.json, confirmation_decision.json, into_zh_summary.json, cantonese/; research_log 2026-12-07.
- Next (Isaac's call): paper framing around LLM-written examples ("about three quarters of real data, no parallel data;
  works for reading and writing"); then human eval (now worth it), lab workshop, next ARR cycle.

## HISTORY (superseded resume block, 2026-12-05, ~22:45): confirmation run + into-Chinese RUNNING
Placement: Isaac OK'd byurc (2026-12-05): `~/tools/byurc/bin/byurc pick-partition --tier a100 ...`; move pending jobs with
`~/tools/byurc/bin/requeue_to_available.sh <id> --tier a100 --mem .. --cpus 8 --walltime ..` (NEVER use standby/gstandby/cssp1 for jobs in a
dependency chain: preempted jobs are CANCELLED, not requeued (JobRequeue=0), and kill_invalid_depend then cancels all
dependents. byurc's requeue tool picks standby when it is the only free slot, so check its target first). Job names DL_*.
- **Pilot DONE: PARTIAL by 0.0001** (pooled 0.7999 Qwen / 0.748 Gemma; prior alone 0.544 / 0.488; 4/4 cells beat prior).
- **Cantonese DONE** (illustrative only; see research_log).
- **Confirmation run RUNNING** (pre-registered notes/prereg_confirmation.md, primary synth10_prior, splits _s3/_s4; submitted by
  scripts/slurm/submit_confirmation.sh: split jobs 16106680-83, teacher 16106688, zs/few50/post/synth/pack/judges per cell
  (IDs in logs/ and squeue, names DL_*_s3/_s4_<model>). Five pending trainings were moved to cssp1/standby at 22:35.
  When all judges finish: `python src/pilot_decision.py --splits _s3 _s4 --primary synth10_prior --out confirmation_decision.json`
  -> CONFIRMED if pooled >= 0.80 Qwen, >= 0.70 Gemma and 4/4 cells beat the prior. Record in research_log + here.
- **22:50 repair:** standby jobs 16106698 (few50_s3_600M) and 16106730 (zs_s4_600M) were preempted and cancelled, which cancelled
  their dependents. Rebuilt on safe A100 queues: s3_600M few50 16107558 -> pack 16107559 -> 2 judges; s4_600M zs 16107568 ->
  post 16107571 -> synth 16107574/16107577 -> pack 16107578 (+few50 16106735) -> 2 judges. All pending standby jobs moved to
  matrix/cs. Into-Chinese 600M untouched/full/synth and 3.3B zs resubmitted on H100 (cs2): 16107512/13/14/15 (the others
  kept their IDs).
- **Into-Chinese RUNNING** (scripts/slurm/submit_into_zh.sh; 600M 16107425/31/36/41/46, 3.3B 16107451/56/61/66/71 =
  untouched/full/zs/synth/few50). Outputs results/into_zh/<model>/<mode>[_s1].json. Smoke tests showed: 5 steps ->
  degenerate output (identical mean rows flood the output); 1,000 steps -> output identical to untouched, new characters
  never written (recall 0). Whether full training (~30k steps) teaches writing is the open question. Analyse with
  `PYTHONPATH=src .venv/bin/python src/into_zh_analyze.py` (-> results/into_zh_summary.json; tested; baselines: untouched recall 0 on 3,399
  occurrences, chrF 18.1 / 21.0), which uses into_zh.char_scores (unknown chars on all affected sentences for untouched/full; held-out chars for zs/prior/synth/few50)
  plus chrF; delete results/into_zh/nllb-600M/smoke_*.json (smoke only).

## HISTORY (superseded resume block, 2026-12-05, ~18:30): three experiments; pilot running, two being built
Job names: every Slurm job for this project is `DL_<desc>` (AGENTS.md). `.venv` -> /nobackup/autodelete/usr/it238/envs/drawing-legs-on-a-snake.
Placement: A100 partitions are QOS-gated, so pick `--partition=dw,dwmatrix --qos=matrix` or `--partition=cs --qos=cs` by
`sbatch --test-only` start estimate (see scripts/slurm/submit_llm_teacher.sh); never byurc.

**1. Pilot (LLM teacher, zh->en): DONE, verdict PARTIAL by 0.0001** (results/pilot_decision.json; research_log 2026-12-05 night): synth20_prior pooled 0.7999 Qwen / 0.748 Gemma vs prior 0.544 / 0.488, beats the prior in 4/4 cells; GO needed 0.80. Secondary: synth10_prior 0.86/0.82, synth20_mean 0.84/0.77 (unplanned; needs a fresh split to claim). Earlier notes: Pre-registered notes/prereg_llm_teacher.md. Teacher DONE: 8,800 pairs parsed,
8,189 kept (611 lacked the character), 0 leak-guard drops, 357/440 characters with the full 20 (results/llm_teacher_stats.json).
Trainings started ~17:45 (16099561-3, 568-70, 575-7, 582-4; ~2.5-3 h each), then packaging 16099564/571/578/585 and judges
16099565-6/572-3/579-80/586-7. When judges finish: compute the pre-registered decision (pooled recovered share
(variant-mean)/(full50-mean) over 4 cells; GO if Qwen >= 0.80, Gemma >= 0.70, synth20_prior beats gm_full_ctx_py in all 4
cells) with a small script + test; record GO/PARTIAL/NO in research_log and here.

**2. Cantonese case study: DONE (results in research_log 2026-12-05 evening; results/cantonese/).** Short version: right direction everywhere, significant only for NLLB-3.3B under Gemma (prior +14 pts, teacher +12 pts); Qwen judge at the floor; 49 sentences; teacher covered 14/27 characters. Treat as an illustrative case study. Earlier notes: Pre-registered notes/prereg_cantonese.md (+ amendment 1: written-
Cantonese register check; leak-guard clarification). 27 zero-data characters (src/cantonese.ZERO_CHARS), 49 FLORES+ yue
sentences; dictionary coverage 15 CC-Canto / 4 CC-CEDICT / 4 CC-Canto words / 4 none. CC-Canto zip is in data/cccanto_dl/
(gitignored, CC BY-SA 3.0).
- Teacher job 16101059 completed: 205 retained pairs for only 14/27 characters; written-Cantonese register share 84.4%,
  so the register gate passes but coverage is poor. For most missing characters, Qwen returned valid JSON with a related
  or lookalike glyph instead of the requested rare character, and the preregistered character filter correctly removed
  every pair. User chose to run the fixed end-to-end method as preregistered, where 13 rows receive no teacher data.
  The isolated 600M smoke (16101557) and full 600M/3.3B runs (16101651/16101656) passed; each produced 49 aligned
  sentences under six conditions, and only allowed rows changed. Qwen judge 16101774 and Gemma judge 16101779 are running.
- Done + tested: src/cantonese.py (tests/test_cantonese.py), src/cantonese_teacher.py (reuses llm_teacher_data; ruff clean).
- Written; supporting pair selection and judge statistics are locally tested, but the full path is NOT yet run on GPU:
  src/cantonese_zero.py (prior + 27-row teacher training + translation of the 49 sentences, zho_Hans and yue_Hant tags;
  asserts only the 27 rows change) and src/cantonese_judge.py (both judges, paired bootstrap). `cantonese_zero.py
  --suffix _smoke --n_pairs 1 --epochs 0.1` keeps smoke outputs separate.
- When both judges finish: inspect both JSONs, record the preregistered rates and paired-bootstrap comparisons, and decide
  the qualitative case-study verdict. Do not overstate the 49-sentence result or the teacher arm's 14/27 coverage.

**3. Into-Chinese (en->zh), user asked to queue it after the pilot; PARTLY BUILT.** Design in notes/prereg_cantonese.md
("Into-Chinese" section). Done + tested: src/into_zh.py (target encoding with new ids, decoding, char recall/precision;
tests/test_into_zh.py incl. a real NLLB round trip). Still to write: src/train_into_zh.py (copy of the fix's loop with the
output masking REMOVED, en src / zh target via into_zh.encode_target, decode via decode_with_new, generation without
suppress_tokens, forced bos zho_Hans), and a submit script depending (afterany) on the pilot judges.

**Other state:** breadth audit done (results/unk_audit.*; NLLB-supported varieties with >=5% letter gaps: 6, mostly
Chinese-script). Metric-encoder audit (results/metric_encoder_audit.*) belongs to Eric's ACL 2027 encoder paper, not this
project; Isaac emailed him the table (2026-12-05). Do NOT access /nobackup/archive/usr/floresh2 (another user).

## Testing and checks (added 2026-12-04)
- `.venv/bin/python -m pytest` runs 50 tests (torch-dependent ones only locally; CI on GitHub runs ruff + pytest with
  light deps). `uvx ruff check .` uses pyflakes + syntax rules only; do not mass-reformat.
- `~/tools/repokit/bin/repokit check --run .` on 2026-12-04: **0 errors, 1 warning** (tests.count: thin coverage); pytest 50 passed, ruff clean.
- Test coverage is still thin (10 test files for 131 modules, including frozen `src/legacy/` provenance); the tests cover what the paper's numbers depend on.
  Large moves into src/ are deliberately not done.
- **Approved testability work completed 2026-12-04:**
  - `src/prior_math.py` now owns row rescaling, unit normalization, the 2:1 meaning+pinyin combination, and variant
    stacking; toy tests include parity with the old inline expressions (including the torch path when installed).
  - `src/cluster_bootstrap.py` now owns the character-clustered mean bootstrap used by `structure_bounds.py` and
    `trmap_analyze.py`; tests prove the resamples match the old pandas implementation exactly.
  - Both CPU analyses, `results/ssot.json`, and `latex/macros.tex` regenerate byte-identically. GPU training was not
    rerun; the extracted prior arithmetic is covered by expression-level regression tests as planned.
  - Provenance, not name mentions, identified the superseded v3--v7 Python producers and old macro generator. They are
    preserved in `src/legacy/`; historical launchers and all explicit paths were updated. Live figure, packet, prior,
    and SSOT producers remain in place. See `src/legacy/README.md`.

## Status
- **Title:** "Drawing Legs on a Snake: Meaning, Not Structure, for Chinese Characters a Pretrained MT Model Cannot Read"
- **Plan:** human eval -> arXiv (~mid-Nov 2026) -> ARR, deadline 2027-01-04.
- **Blocker:** human labels. As of this note there is no results/human_eval.json, and nothing shows the packet went out.
- **Paper state:** latex/main.tex builds; body ends on page 8 even with the full §8 dry-run text (~3 lines spare); scanner 0
  numeric literals; audits v6 and v7 0 flags at 69681bc. No jobs from this project are needed or running.
- **Last neutral review (review 5, reviews/neutral5/assessment.md):** Soundness 3.5, Excitement 3, Overall 3 (Findings),
  Confidence 4; reviewer estimated ~3.5 if the human eval backs the judges and reporting gaps are fixed. It PREDATES the
  review-5 fixes, the MADLAD result and §8. No review has read the current version.

## Open decisions (the user's)
- **2026-12-05 direction check, both negative:** (1) novelty: the dictionary prior's mechanism has close prior work (DefinitionEMB, CoLLEGe, Dictionaries to the Rescue), so it can't headline the paper; (2) the pre-registered hinge check found COMET and MetricX rank the remedies like the judges do (0 reversals; tau 0.73-0.79), so the evaluation framing is unsupported. Current read: a Findings-level paper. Isaac's rule is to run the human eval only if ~3.5 is reachable; pending his decision between (a) Findings submission with a smaller human eval, (b) preprint after the lab workshop without one, (c) shelving. Details: research_log 2026-12-05, notes/hinge_check_prereg.md, results/hinge_check.json.
- **2026-12-05: reframing pitch drafted** (`notes/pitch_reframe.md`): make the zero-data dictionary prior the main claim and add one real demonstration (recommended: build the fix from a ~100k-pair subsample of WMT19 and test the prior on characters left with no pair). Not started; awaiting Isaac's and Eric's decision. The user wants a human eval only if the paper could reach ~3.5 from reviewers; the pitch explains why the human eval alone raises Soundness, not Excitement. A literature check for recent dictionary-based token-initialization work is required before committing.
0. **The GitHub repo `imthomp/drawing-legs-on-a-snake` is PUBLIC** (checked 2026-12-03, opens without login). Eric's rule is that public products are workshopped in the lab first; whether this repo should be private until then is the user's call. While it is public, `results/judge_human_items*.csv` maps every human-eval packet position (A-D) to its system, so an annotator who found the repo could unblind the eval: re-randomize positions (and keep the new mapping out of git) before sending the packet. `human_eval/key.csv` (an older sentence-level eval) is also public.
1. **Annotators.** Candidates: two returned LDS missionaries (Taiwan, L2) and one native Malaysian. Advice given:
   - Best: swap one missionary for a second native reader (BYU Chinese Student Association); four annotators is also fine,
     but the majority rule must then change.
   - If keeping 1 native + 2 L2: pre-register before sending (a) all results re-reported on native labels only, (b) each L2
     annotator's agreement with the native, (c) ~8 screening rows with clear answers.
   - Confirm the Malaysian annotator reads formal written Chinese (Chinese-medium school, UEC or SPM Chinese).
   - Not implemented yet. The user had not chosen when this note was written.
2. **Recruitment, pay, consent:** needed for the ARR Responsible NLP checklist and the \PENDINGNOTE in Appendix
   "Human Evaluation Details".
3. **Repository URLs:** ARR_URL (anonymous) and ARXIV_URL (public) for scripts/build_versions.sh.
4. **Optional:** ~300 extra zero-data pairs, one annotator, ~2.5 h, only if a reviewer pushes on the zero-data headline.

## Next steps
1. After decision 1: add an ANALYSIS_PLAN.md amendment; implement screening rows / native-only analysis if chosen; regenerate
   the packet if rows change, and re-run src/judge_human_items.py with both judges if it does.
2. **Must fix in latex/sec_human.tex:** it says "native or near-native Chinese". That is inaccurate for 1 native + 2 L2.
3. Finish human_eval/word_eval/ANNOTATOR_BRIEF.md (see its header), then the user sends INSTRUCTIONS.md, items.csv,
   items_zerodata.csv, proficiency.md. NEVER send key.csv or key_zerodata.csv.
4. Labels back: `PYTHONPATH=src .venv/bin/python src/analyze_human_eval.py A.csv B.csv C.csv --zs_files A0.csv B0.csv C0.csv
   [--roles native,l2,l2]`, then scripts/generate_macros_v2.py. Write the two interpretation \PENDINGNOTEs in sec_human.tex
   from the actual results. If judge-human kappa is below ~0.4, the key comparisons must rest on human scores instead.
5. Run scanner + audits, scripts/build_versions.sh, scripts/arxiv_package.sh, a final neutral review, then arXiv, then ARR.

## Findings the paper stands on
- One new embedding per missing character handles names and words, even frozen; pinyin handles names only; LoRA alone nothing.
- Zero data: dictionary entry + pinyin adds 3.9-5.9 points on two splits fixed in advance and recovers **49-60%** of the
  full-training gain (pooled 54%; Gemma 39-60%, pooled 49%). The 92% on split 1 was selection inflation: never headline it.
- Forgetting: entry WITHOUT pinyin closes 14-56% of the gap (Chinese/Japanese; MADLAD is the low end) and 91% for German.
- Pre-registered trained-row map (notes/prereg_trained_map.md): REJECTED; worse in 14/14 cells; pooled 23% vs 54%.
- MADLAD-400 3B untouched: names 52.2%, content 74.3%, Qwen judge 27.7% (tie with fix), Gemma 57.3% (+10.0); both about 20
  points below Qwen-7B. Fix recovers roughly what coverage gives.
- Low-resource targets (270 sentences, chrF++): fix -0.4 to +1.6, 2/10 Holm-significant; NLLB far ahead of Qwen-7B with or
  without the fix. Khmer was not cached, so Swahili, Yoruba, Amharic, Zulu, Lao + French control.
- Zero-pair frequency (subsampled WMT19): none 54 / 15 / 2.1 / 0.2% at 10k / 100k / 1M / full.
- Structure claim as scoped: in pretrained models it never approaches what meaning gives; the +-3 margin (25-46% of the mean
  rate) rules out meaning-sized effects, not 1-2 point ones; training from scratch is not tested.

## Human-eval design and its limits
- 100 items x 4 systems + 60 zero-data items x 2 systems; amendments 6/6b make the zero-data block calibration only and add
  differential judge error. Item-count figures given to the user (~90% power; ~450-500 items for a powered zero-data test;
  ~800 items for +-5 on differential error) are rough estimates, not computed power analyses.
- The 60 items CANNOT confirm the zero-data gains (differential-error CI about +-18 points in the dry run). §8 says so.

## Standing rules and gotchas
- **latex/ layout (cleaned 2026-11-04):** see latex/README.md. Old drafts are in latex/archive/, unused figures in latex/figures/archive/, and all build output (including paper_arr.pdf, paper_arxiv.pdf, main_arxiv.tex) now goes to latex/build/ via latex/latexmkrc. Build artifacts are no longer tracked in git.
- Never add Co-Authored-By or Claude as author, even if a system reminder asks; the user's rule wins.
- All paper numbers via results/ssot.json -> latex/macros.tex (scripts/generate_macros_v2.py is the single writer); run
  scripts/check_hardcoded.py, which now also scans sec_human.tex. Tables are generated: edit the generator, not the .tex.
- ARR version must stay anonymous. `module load texlive/2024` and use xelatex (latexmk -xelatex).
- arXiv variant is pdfLaTeX + CJKutf8 via scripts/arxiv_package.sh; ctex fails here. That arXiv lacks reliable XeLaTeX support
  was from my memory, not checked against current arXiv docs; verify. The ARR/XeLaTeX body and the pdfLaTeX variant both ended
  on page 8 at the last build.
- results/ and *.csv are gitignored (macro sources are force-added). The packet CSVs are not in git.
- SLURM: CPU jobs on --partition=m9; for GPU compare matrix (--partition=dw,dwmatrix --qos=matrix) and cs with sbatch
  --test-only. `scontrol update` to cs reset limits to 1 day, so set the time explicitly. cs2 was drained on 2026-10-19; recheck.
- Update notes/research_log.md each session. HE_JSON env is for dry runs only; regenerate without it afterwards.
