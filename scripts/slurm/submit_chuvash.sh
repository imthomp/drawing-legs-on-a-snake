#!/bin/bash
# Chuvash-letters experiment (notes/prereg_chuvash.md). Placement: byurc --prefer safe, A100 tier, no standby.
# Teacher (Gemma-4-31B via vLLM) -> usage pairs -> arms; arms without LLM data start at once.
set -e
cd "$(dirname "$0")/../.."
git -C ~/tools/byurc pull -q 2>/dev/null || true
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
VLLM=/nobackup/autodelete/usr/it238/envs/amanamt-vllm/bin/python
gpu() {
  local mem=$1 walltime=$2 place; shift 2
  place=$("$HOME/tools/byurc/bin/byurc" pick-partition --tier a100 --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --prefer safe --format sbatch 2>/dev/null | tail -1)
  case "$place" in --partition*) ;; *) echo "byurc gave no placement: $place" >&2; exit 1;; esac
  case "$place" in *standby*) echo "refusing standby placement: $place" >&2; exit 1;; esac
  sbatch --parsable --nodes=1 -c 8 $place --mem="$mem" --time="$walltime" "$@"
}
TEACH=$(gpu 100G 0:40:00 -J DL_chv_teacher -o logs/DL_chv_teacher_%j.out --wrap="$E0; $VLLM src/llm_generate.py google/gemma-4-31B-it data/chuvash/prompts.jsonl data/chuvash/usage_raw.jsonl && \$P src/chuvash_fix.py pairs")
echo "teacher $TEACH"
for m in nllb-600M nllb-3.3B; do
  if [ $m = nllb-3.3B ]; then bf=--bf16; TF=2:30:00; else bf=""; TF=1:45:00; fi  # full: ~12.7k steps (CJK runs: ~25.6k steps in 1:43-2:06 on 600M)
  for arm in unk strip mean parts real10_mean full usage10_mean usage10_parts; do
    dep=""; T=0:40:00
    case $arm in usage10_*) dep="--dependency=afterok:$TEACH";; full) T=$TF;; esac
    gpu 64G $T $dep -J DL_chv_${arm}_$m -o logs/DL_chv_${arm}_${m}_%j.out --wrap="$E0; \$P src/chuvash_fix.py run --model $m --arm $arm $bf" >/dev/null
  done
  echo "$m submitted"
done
