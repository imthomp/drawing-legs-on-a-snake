#!/bin/bash
#SBATCH --job-name=probe_mdeberta
#SBATCH --output=logs/probe_mdeberta_%j.out
#SBATCH --error=logs/probe_mdeberta_%j.err
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=cs
#SBATCH --qos=cs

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

# Wait for CUDA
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

PYTHONPATH="$PROJECT_DIR/src" $PYTHON src/probe_mdeberta.py 2>&1 | tee logs/probe_mdeberta_${SLURM_JOB_ID}.log

EXIT_CODE=${PIPESTATUS[0]}
[ $EXIT_CODE -eq 0 ] && echo "Done." || { echo "Failed (exit $EXIT_CODE)"; exit $EXIT_CODE; }
echo "Finished: $(date)  Runtime: ${SECONDS}s"
