#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=cs
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --job-name=mt_probe_gen
#SBATCH --output=logs/probe_generalist_%j.out
#SBATCH --error=logs/probe_generalist_%j.err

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

mkdir -p results/probing logs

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

# Verify models are cached
$PYTHON - <<'EOF'
import os; os.environ.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
from transformers import AutoTokenizer
for mid in ['bert-base-multilingual-cased', 'xlm-roberta-large']:
    try:
        AutoTokenizer.from_pretrained(mid); print(f"  {mid}: OK")
    except Exception as e:
        print(f"  {mid}: MISSING — {e}"); import sys; sys.exit(1)
EOF
[ $? -ne 0 ] && exit 1

PYTHONPATH="$PROJECT_DIR/src" $PYTHON src/probe_generalist_models.py

EXIT_CODE=$?
[ $EXIT_CODE -eq 0 ] && echo "✓ Generalist probe done." || { echo "✗ Failed"; exit $EXIT_CODE; }
echo "Finished: $(date)  Runtime: ${SECONDS}s"
