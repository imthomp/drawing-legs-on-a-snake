#!/bin/bash
# Follow-up g2 (notes/prereg_llm_monocal.md). Usage: bash scripts/slurm/submit_monocal.sh data|run|smoke [DATA_JOB]
#   data: CPU, src/mono_calib_data.py (the Wikipedia shard must already be in the HF cache: compute nodes are offline)
#   run:  per LLM x split, src/llm_newtok_monocal.py (GPU, A100 tier via byurc --prefer safe, never standby), then both
#         judges (afterok); optional DATA_JOB makes the GPU jobs wait for the data job
set -e
cd "$(dirname "$0")/../.."
WHAT=${1:-run}; DEP=${2:+--dependency=afterok:$2}
git -C ~/tools/byurc pull -q 2>/dev/null || true
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
gpu() {  # mem walltime [sbatch args...]
  local mem=$1 walltime=$2 place; shift 2
  place=$("$HOME/tools/byurc/bin/byurc" pick-partition --tier a100 --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --prefer safe --format sbatch 2>/dev/null | tail -1)
  case "$place" in --partition*) ;; *) echo "byurc gave no placement: $place" >&2; exit 1;; esac
  case "$place" in *standby*) echo "refusing standby placement: $place" >&2; exit 1;; esac
  sbatch --parsable --nodes=1 -c 8 $place --mem="$mem" --time="$walltime" "$@"
}
JUDGES="Qwen/Qwen2.5-32B-Instruct google/gemma-2-27b-it"
if [ "$WHAT" = data ]; then
  sbatch --parsable --nodes=1 -c 2 --mem=32G --time=1:00:00 -J DL_monodata -o logs/DL_monodata_%j.out --wrap="$E0; \$P src/mono_calib_data.py"
fi
if [ "$WHAT" = smoke ]; then
  gpu 64G 0:40:00 $DEP -J DL_monocal_smoke -o logs/DL_monocal_smoke_%j.out --wrap="$E0; \$P src/llm_newtok_monocal.py --llm qwen2.5-1.5b --split _s1 --arms synth10 --limit 16 --calib_limit 24"
fi
if [ "$WHAT" = run ]; then
  for llm in qwen2.5-1.5b qwen2.5-7b llama3.1-8b; do
    # estimate: 2 arms x (1 back-translation + 8 bias generations of ~774 calibration sentences + test read/write)
    case $llm in qwen2.5-1.5b) T=1:30:00;; *) T=3:30:00;; esac
    for sp in _s1 _s2; do
      N=$(gpu 128G $T $DEP -J DL_monocal${sp}_$llm -o logs/DL_monocal${sp}_${llm}_%j.out --wrap="$E0; \$P src/llm_newtok_monocal.py --llm $llm --split $sp")
      for jm in $JUDGES; do
        gpu 100G 0:45:00 --dependency=afterok:$N -J DL_judgemono${sp}_$llm -o logs/DL_judgemono${sp}_${llm}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model nllb-600M --suffix $sp --preds_dir results/llm_newtok/$llm/${sp#_} --tag _newtokmono${sp}_$llm --zs_variants mean def10_raw synth10_raw def10_mono synth10_mono" >/dev/null
      done
      echo "$llm$sp monocal=$N"
    done
  done
fi
