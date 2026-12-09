#!/bin/bash
# Follow-up experiments (notes/prereg_followup_experiments.md). Placement: byurc --prefer safe, A100 tier (no standby:
# preempted jobs are cancelled here and kill their dependents). Usage: scripts/slurm/submit_followup.sh [abc|d|e|all]
#   a: defsent10_mean (definitional sentences, Qwen teacher)   b: gsynth10_mean (Gemma-4-31B teacher)
#   c: synthlate10_prior (teacher examples 11-20, prior start)  -> packaged, judged with both judges per cell
#   d: src/llm_newtok.py (Qwen2.5-1.5B / 7B, NLLB-600M splits 2-3) -> judged with both judges
#   g: src/llm_newtok_calib.py (notes/prereg_llm_calibration.md) -> judged with both judges; g_smoke: 16 sentences
#   h: recipe row (synth10_prior) in writing; i: LLM-rewriting baseline (notes/prereg_recipe_baseline.md); i_smoke
set -e
cd "$(dirname "$0")/../.."
WHAT=${1:-all}
git -C ~/tools/byurc pull -q 2>/dev/null || true
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
VLLM=/nobackup/autodelete/usr/it238/envs/amanamt-vllm/bin/python  # transformers 5.22 + vLLM 0.34 (Gemma-4 support)
gpu() {  # mem walltime [sbatch args...]
  local mem=$1 walltime=$2 place; shift 2
  place=$("$HOME/tools/byurc/bin/byurc" pick-partition --tier a100 --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --prefer safe --format sbatch 2>/dev/null | tail -1)
  case "$place" in --partition*) ;; *) echo "byurc gave no placement: $place" >&2; exit 1;; esac
  case "$place" in *standby*) echo "refusing standby placement: $place" >&2; exit 1;; esac
  sbatch --parsable --nodes=1 -c 8 $place --mem="$mem" --time="$walltime" "$@"
}
cpu() { local mem=$1 t=$2; shift 2; sbatch --parsable --nodes=1 -c 2 --mem=$mem --time=$t "$@"; }
JUDGES="Qwen/Qwen2.5-32B-Instruct google/gemma-2-27b-it"

if [ "$WHAT" = abc ] || [ "$WHAT" = all ]; then
  T_ARGS="--n 20 --splits _s1 _s2"
  DEFSENT=$(gpu 100G 1:10:00 -J DL_teacher_defsent -o logs/DL_teacher_defsent_%j.out --wrap="$E0; \$P src/llm_teacher_data.py $T_ARGS --mode defsent --prefix llm_teacher_defsent")
  GGEN=$(gpu 100G 1:30:00 -J DL_teacher_gemma -o logs/DL_teacher_gemma_%j.out --wrap="$E0; \$P src/llm_teacher_data.py $T_ARGS --teacher google/gemma-4-31B-it --prefix llm_teacher_gemma --stage prompts && $VLLM src/llm_generate.py google/gemma-4-31B-it data/llm_teacher_gemma_prompts.jsonl data/llm_teacher_gemma_raw.jsonl && \$P src/llm_teacher_data.py $T_ARGS --teacher google/gemma-4-31B-it --prefix llm_teacher_gemma --stage pairs")
  echo "teachers: defsent $DEFSENT, gemma $GGEN"
  for m in nllb-600M nllb-3.3B; do
    if [ $m = nllb-3.3B ]; then bf=--bf16; T=2:45:00; else bf=""; T=2:10:00; fi
    TRN="\$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --epochs 3 --eval_at 100000"
    for sp in _s1 _s2; do
      PRIOR="--init_override results/unk_v3_zs${sp}/$m/zs_rich_inits.pt gm_full_ctx_py"
      A=$(gpu 128G $T --dependency=afterok:$DEFSENT -J DL_defsent10_mean${sp}_$m -o logs/DL_defsent10_mean${sp}_${m}_%j.out --wrap="$E0; \$P src/teacher_train_data.py $m $sp 10 llm_teacher_defsent_pairs.jsonl defsent && $TRN --data unk_train_pairs_k50_zs_${m}${sp}_defsent10.jsonl --out unk_v3_info${sp}/$m --tag_suffix _defsent10_mean")
      B=$(gpu 128G $T --dependency=afterok:$GGEN -J DL_gsynth10_mean${sp}_$m -o logs/DL_gsynth10_mean${sp}_${m}_%j.out --wrap="$E0; \$P src/teacher_train_data.py $m $sp 10 llm_teacher_gemma_pairs.jsonl gsynth && $TRN --data unk_train_pairs_k50_zs_${m}${sp}_gsynth10.jsonl --out unk_v3_info${sp}/$m --tag_suffix _gsynth10_mean")
      C=$(gpu 128G $T -J DL_synthlate10_prior${sp}_$m -o logs/DL_synthlate10_prior${sp}_${m}_%j.out --wrap="$E0; \$P src/teacher_train_data.py $m $sp 10 llm_teacher_pairs.jsonl synthlate 10 && $TRN --data unk_train_pairs_k50_zs_${m}${sp}_synthlate10.jsonl --out unk_v3_synth${sp}/$m --tag_suffix _synthlate10_prior $PRIOR")
      PK=$(cpu 8G 0:15:00 --dependency=afterok:$A:$B:$C -J DL_packfollow${sp}_$m -o logs/DL_packfollow${sp}_${m}_%j.out --wrap="$E0; \$P src/prep_ref_judge.py $m $sp unk_v3_info${sp} mean_cjk_defsent10_mean defsent10_mean && \$P src/prep_ref_judge.py $m $sp unk_v3_info${sp} mean_cjk_gsynth10_mean gsynth10_mean && \$P src/prep_ref_judge.py $m $sp unk_v3_synth${sp} mean_cjk_synthlate10_prior synthlate10_prior")
      for jm in $JUDGES; do
        gpu 100G 0:30:00 --dependency=afterok:$PK -J DL_judgefollow${sp}_$m -o logs/DL_judgefollow${sp}_${m}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $sp --tag _zsfollow${sp}_$m --zs_variants mean gm_full_ctx_py full50 synth10_mean def10_mean defsent10_mean gsynth10_mean synth10_prior synth20_prior synthlate10_prior" >/dev/null
      done
      echo "$m$sp defsent=$A gsynth=$B synthlate=$C pack=$PK"
    done
  done
fi

if [ "$WHAT" = d ] || [ "$WHAT" = all ]; then
  for llm in ${D_LLMS:-qwen2.5-1.5b qwen2.5-7b llama3.1-8b}; do  # D_LLMS: subset to (re)run
    # measured (first run): 1.5B 0:29-0:44, 7B 1:44; Llama-8B assumed like 7B; real50 prompts are now longer, so +40%
    case $llm in qwen2.5-1.5b) T=1:10:00;; *) T=2:30:00;; esac
    for sp in _s1 _s2; do
      N=$(gpu 128G $T -J DL_newtok${sp}_$llm -o logs/DL_newtok${sp}_${llm}_%j.out --wrap="$E0; \$P src/llm_newtok.py --llm $llm --split $sp")
      for jm in $JUDGES; do
        gpu 100G 1:00:00 --dependency=afterok:$N -J DL_judgenewtok${sp}_$llm -o logs/DL_judgenewtok${sp}_${llm}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model nllb-600M --suffix $sp --preds_dir results/llm_newtok/$llm/${sp#_} --tag _newtok${sp}_$llm --zs_variants native mean gloss def10 synth10 gloss_synth10 real50" >/dev/null
      done
      echo "$llm$sp newtok=$N"
    done
  done
fi

if [ "$WHAT" = g_smoke ]; then
  gpu 64G 0:30:00 -J DL_calib_smoke -o logs/DL_calib_smoke_%j.out --wrap="$E0; \$P src/llm_newtok_calib.py --llm qwen2.5-1.5b --split _s1 --arms synth10 --limit 16"
fi

if [ "$WHAT" = g ]; then
  for llm in ${D_LLMS:-qwen2.5-1.5b qwen2.5-7b llama3.1-8b}; do
    # measured d rerun (7 arms): 1.5B 0:45, 7B 1:51, Llama 2:14; g trains 3 of them and generates 6 times
    case $llm in qwen2.5-1.5b) T=1:10:00;; *) T=2:45:00;; esac
    for sp in _s1 _s2; do
      N=$(gpu 128G $T -J DL_calib${sp}_$llm -o logs/DL_calib${sp}_${llm}_%j.out --wrap="$E0; \$P src/llm_newtok_calib.py --llm $llm --split $sp")
      for jm in $JUDGES; do
        gpu 100G 0:45:00 --dependency=afterok:$N -J DL_judgecalib${sp}_$llm -o logs/DL_judgecalib${sp}_${llm}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model nllb-600M --suffix $sp --preds_dir results/llm_newtok/$llm/${sp#_} --tag _newtokcal${sp}_$llm --zs_variants mean def10_raw def10_cal synth10_raw synth10_cal real50_raw real50_cal" >/dev/null
      done
      echo "$llm$sp calib=$N"
    done
  done
fi

if [ "$WHAT" = e ]; then
  # e: writing with trained rows; defsentnp waits for the a2 teacher job if A2_TEACHER is set
  for m in nllb-600M nllb-3.3B; do
    if [ $m = nllb-3.3B ]; then bf=--bf16; T=2:45:00; else bf=""; T=2:10:00; fi  # measured 1:43-2:06 (synth mode)
    for sp in _s1 _s2; do
      for arm in def10 defsent10 defsentnp10 synth10 nodict10 gsynth10; do
        dep=""; pre=""
        if [ $arm = defsentnp10 ]; then
          pre="\$P src/teacher_train_data.py $m $sp 10 llm_teacher_defsentnp_pairs.jsonl defsentnp && "
          [ -n "$A2_TEACHER" ] && dep="--dependency=afterok:$A2_TEACHER"
        fi
        gpu 128G $T $dep -J DL_intozh_${arm}_mean${sp}_$m -o logs/DL_intozh_${arm}_mean${sp}_${m}_%j.out --wrap="$E0; ${pre}\$P src/train_into_zh.py --model $m $bf --mode synth --heldout_split $sp --data unk_train_pairs_k50_zs_${m}${sp}_${arm}.jsonl --tag ${arm}_mean${sp}" >/dev/null
      done
      echo "$m$sp e submitted"
    done
  done
fi

if [ "$WHAT" = f ]; then
  # f: FOCUS-style monolingual prior (bert-base-chinese), swapped into the zero-data model; prior jobs measured 0:06
  for m in nllb-600M nllb-3.3B; do
    if [ $m = nllb-3.3B ]; then bf=--bf16; else bf=""; fi
    for sp in _s1 _s2; do
      F=$(gpu 64G 0:30:00 -J DL_focus${sp}_$m -o logs/DL_focus${sp}_${m}_%j.out --wrap="$E0; \$P src/focus_prior.py --model $m --suffix $sp $bf")
      for jm in $JUDGES; do
        gpu 100G 0:40:00 --dependency=afterok:$F -J DL_judgefocus${sp}_$m -o logs/DL_judgefocus${sp}_${m}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $sp --tag _zsfocus${sp}_$m --zs_variants mean gm_full_ctx_py full50 synth10_mean def10_mean focus_bert" >/dev/null
      done
      echo "$m$sp focus=$F"
    done
  done
fi

# h and i (notes/prereg_recipe_baseline.md). i_smoke: 4 sentences per cell rewritten, one cell translated, no judging.
RW="\$P src/rewrite_baseline.py"
GEN="$VLLM src/llm_generate.py Qwen/Qwen2.5-32B-Instruct data/rewrite_prompts.jsonl data/rewrite_raw.jsonl --max_tokens 256 --max_model_len 1024"
if [ "$WHAT" = i_smoke ]; then
  gpu 100G 0:30:00 -J DL_rewrite_smoke -o logs/DL_rewrite_smoke_%j.out --wrap="$E0; $RW prompts --limit 4 && $GEN && $RW translate --model nllb-600M --suffix _s3 --limit 4"
fi
if [ "$WHAT" = h ]; then
  for m in nllb-600M nllb-3.3B; do
    if [ $m = nllb-3.3B ]; then bf=--bf16; T=2:45:00; else bf=""; T=2:10:00; fi  # e measured 1:43-2:06 (synth mode)
    for sp in _s1 _s2; do
      gpu 128G $T -J DL_intozh_synth10_prior${sp}_$m -o logs/DL_intozh_synth10_prior${sp}_${m}_%j.out --wrap="$E0; \$P src/train_into_zh.py --model $m $bf --mode synth --heldout_split $sp --data unk_train_pairs_k50_zs_${m}${sp}_synth10.jsonl --init_override results/unk_v3_zs${sp}/$m/zs_rich_inits.pt gm_full_ctx_py --tag synth10_prior${sp}"
    done
  done
fi
if [ "$WHAT" = i ]; then
  TR="$RW translate --model nllb-600M --suffix _s3 && $RW translate --model nllb-600M --suffix _s4 && $RW translate --model nllb-3.3B --suffix _s3 --bf16 && $RW translate --model nllb-3.3B --suffix _s4 --bf16"
  RWJ=$(gpu 100G 1:00:00 -J DL_rewrite -o logs/DL_rewrite_%j.out --wrap="$E0; $RW prompts && $GEN && $TR")
  echo "rewrite $RWJ"
  for m in nllb-600M nllb-3.3B; do
    for sp in _s3 _s4; do
      for jm in $JUDGES; do
        gpu 100G 0:40:00 --dependency=afterok:$RWJ -J DL_judgerewrite${sp}_$m -o logs/DL_judgerewrite${sp}_${m}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $sp --tag _zsrewrite${sp}_$m --zs_variants mean gm_full_ctx_py full50 synth10_prior rewrite" >/dev/null
      done
    done
  done
fi
