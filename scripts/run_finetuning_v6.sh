#!/bin/bash
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --gres=gpu:1
#SBATCH --partition=cs
#SBATCH --qos=cs
#SBATCH --job-name=mt_v6
#SBATCH --output=logs/finetune_v6_%A_%a.out
#SBATCH --error=logs/finetune_v6_%A_%a.err

# v6: constructive interventions (gloss_train, domain_sp, selective_oov, baseline)
# 4 reps × 2 models × 5 train sizes × 5 seeds = 200 conditions

PROJECT_DIR="/home/it238/projects/drawing-legs-on-a-snake"
cd "$PROJECT_DIR"
PYTHON="$PROJECT_DIR/.venv/bin/python"

echo "Job: $SLURM_ARRAY_JOB_ID  task $SLURM_ARRAY_TASK_ID  node $SLURM_NODELIST  $(date)"

module purge
module load python/3.12
module load cuda/12.8.1-jesavxf
module load cudnn/8.9.7.29-12-3s4v3zq

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HUB_OFFLINE=1

mkdir -p models_v6 logs

# Poll for CUDA runtime readiness before launching the experiment.
# torch.cuda.is_available() called too early poisons CUDA's error state (Error 802).
# We spin in a fresh Python process until the runtime is actually ready.
echo "Waiting for CUDA runtime..."
nvidia-smi -L
$PYTHON - <<'CUDA_WAIT'
import sys, time, torch
for i in range(20):
    if torch.cuda.is_available():
        print(f"  CUDA ready after {i*3}s: {torch.cuda.get_device_name(0)}")
        sys.exit(0)
    print(f"  CUDA not ready yet ({i*3}s elapsed)...", flush=True)
    time.sleep(3)
print("  CUDA never became available — aborting.")
sys.exit(1)
CUDA_WAIT
[ $? -ne 0 ] && { echo "✗ CUDA unavailable"; exit 1; }

$PYTHON - <<'EOF'
import os
os.environ.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1'})
from datasets import load_dataset
from transformers import MarianTokenizer, AutoTokenizer
for name, fn in [
    ("WMT19",   lambda: load_dataset('wmt19', 'zh-en', split='train[:1]')),
    ("opus-mt", lambda: MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-zh-en')),
    ("NLLB",    lambda: AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M')),
]:
    try:
        fn(); print(f"  {name}: OK")
    except Exception as e:
        print(f"  {name}: MISSING — {e}"); import sys; sys.exit(1)
EOF
[ $? -ne 0 ] && exit 1

LOG="logs/v6_${SLURM_ARRAY_JOB_ID}_task${SLURM_ARRAY_TASK_ID}.log"
PYTHONPATH="$PROJECT_DIR/src" $PYTHON src/legacy/finetune_experiment_v6.py 2>&1 | tee "$LOG"

EXIT_CODE=${PIPESTATUS[0]}
[ $EXIT_CODE -eq 0 ] && echo "✓ Task $SLURM_ARRAY_TASK_ID done." || \
    { echo "✗ Failed (exit $EXIT_CODE)"; exit $EXIT_CODE; }
echo "Finished: $(date)  Runtime: ${SECONDS}s"
