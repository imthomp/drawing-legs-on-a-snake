#!/bin/bash
# Fallback for a d-rerun job that hits its time limit: rerun only the real50 arm (afternotok on the original), then
# both judges. LLM=llama3.1-8b SPLITS="_s1 _s2" bash scripts/slurm/submit_newtok_fallback.sh
set -e
cd "$(dirname "$0")/../.."
LLM=${LLM:-llama3.1-8b}
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
gpu() {
  local mem=$1 walltime=$2 place; shift 2
  place=$("$HOME/tools/byurc/bin/byurc" pick-partition --tier a100 --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --prefer safe --format sbatch 2>/dev/null | tail -1)
  case "$place" in --partition*) ;; *) echo "byurc gave no placement: $place" >&2; exit 1;; esac
  case "$place" in *standby*) echo "refusing standby placement: $place" >&2; exit 1;; esac
  sbatch --parsable --nodes=1 -c 8 $place --mem="$mem" --time="$walltime" "$@"
}
for sp in ${SPLITS:-_s1 _s2}; do
  N=$(squeue -u "$USER" -h -n DL_newtok${sp}_$LLM -o %i)
  [ -n "$N" ] || { echo "no running DL_newtok${sp}_$LLM"; continue; }
  # measured: real50 training 3 x ~18 min on Llama-8B + generation; 1:30 limit
  F=$(gpu 128G 1:30:00 --dependency=afternotok:$N -J DL_newtokfb${sp}_$LLM -o logs/DL_newtokfb${sp}_${LLM}_%j.out --wrap="$E0; \$P src/llm_newtok.py --llm $LLM --split $sp --arms real50")
  for jm in Qwen/Qwen2.5-32B-Instruct google/gemma-2-27b-it; do
    gpu 100G 1:00:00 --dependency=afterok:$F -J DL_judgenewtokfb${sp}_$LLM -o logs/DL_judgenewtokfb${sp}_${LLM}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model nllb-600M --suffix $sp --preds_dir results/llm_newtok/$LLM/${sp#_} --tag _newtok${sp}_$LLM --zs_variants native mean gloss def10 synth10 gloss_synth10 real50" >/dev/null
  done
  echo "$sp: original $N -> fallback $F (+2 judges)"
done
