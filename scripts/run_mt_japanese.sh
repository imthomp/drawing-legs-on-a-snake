#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=cs
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --job-name=mt_japanese
#SBATCH --output=logs/mt_japanese_%j.out
#SBATCH --error=logs/mt_japanese_%j.err

PROJECT_DIR="/home/it238/projects/drawing-legs-on-a-snake"
cd "$PROJECT_DIR"
PYTHON="$PROJECT_DIR/.venv/bin/python"

echo "Job: $SLURM_JOB_ID  node $SLURM_NODELIST  $(date)"

module purge
module load python/3.12
module load cuda/12.8.1-jesavxf
module load cudnn/8.9.7.29-12-3s4v3zq

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HUB_OFFLINE=1

mkdir -p results logs

$PYTHON - <<'CUDA_WAIT'
import sys, time, torch
for i in range(20):
    if torch.cuda.is_available():
        print(f"  CUDA ready: {torch.cuda.get_device_name(0)}")
        sys.exit(0)
    time.sleep(3)
print("  CUDA unavailable"); sys.exit(1)
CUDA_WAIT
[ $? -ne 0 ] && exit 1

# Verify models and data are cached
$PYTHON - <<'EOF'
import os; os.environ.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1'})
from transformers import AutoTokenizer
try:
    AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M')
    print("  NLLB-200: OK")
except Exception as e:
    print(f"  NLLB-200: MISSING — {e}"); import sys; sys.exit(1)
# Check flores+ cache
from datasets import load_dataset
try:
    ds = load_dataset('openlanguagedata/flores_plus', 'jpn_Jpan', split='devtest')
    print(f"  Flores+ ja: OK ({len(ds)} sentences)")
except Exception as e:
    print(f"  Flores+ ja: MISSING — {e}"); import sys; sys.exit(1)
EOF
[ $? -ne 0 ] && exit 1

PYTHONPATH="$PROJECT_DIR/src" $PYTHON src/mt_japanese_zeroshot.py

EXIT_CODE=$?
[ $EXIT_CODE -eq 0 ] && echo "✓ Japanese zero-shot MT done." || { echo "✗ Failed"; exit $EXIT_CODE; }
echo "Finished: $(date)  Runtime: ${SECONDS}s"
