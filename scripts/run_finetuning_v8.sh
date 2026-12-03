#!/bin/bash
#SBATCH --time=10:00:00
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=cs
#SBATCH --qos=cs
#SBATCH --job-name=mt_v8
#SBATCH --output=logs/finetune_v8_%A_%a.out
#SBATCH --error=logs/finetune_v8_%A_%a.err

# v8: corrected main grid (label/BLEU/test-set/rep fixes). Task index -> seed. Resumable.
PROJECT_DIR="/home/it238/projects/drawing-legs-on-a-snake"
cd "$PROJECT_DIR"
PYTHON="$PROJECT_DIR/.venv/bin/python"
echo "Job: $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID node $SLURM_NODELIST $(date)"
module purge
module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p models_v8 logs
$PYTHON - <<'CUDA_WAIT'
import sys, time, torch
for i in range(20):
    if torch.cuda.is_available(): print("CUDA ready:", torch.cuda.get_device_name(0)); sys.exit(0)
    time.sleep(3)
sys.exit(1)
CUDA_WAIT
[ $? -ne 0 ] && { echo "CUDA unavailable"; exit 1; }
PYTHONPATH="$PROJECT_DIR/src" $PYTHON src/finetune_experiment_v8.py --save_predictions --extract_states "$@"
echo "Finished: $(date) Runtime: ${SECONDS}s"
