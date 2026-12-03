#!/bin/bash
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=cs
#SBATCH --qos=cs
#SBATCH --job-name=ce_v2
#SBATCH --output=logs/ce_v2_%j.out
#SBATCH --error=logs/ce_v2_%j.err
# usage: sbatch scripts/run_concept_erasure_v2.sh <opus-mt|nllb-600M>
PROJECT_DIR="/home/it238/projects/drawing-legs-on-a-snake"; cd "$PROJECT_DIR"
module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "Job $SLURM_JOB_ID model=$1 $(date)"
PYTHONPATH="$PROJECT_DIR/src" .venv/bin/python src/concept_erasure_v2.py --model "$1" "${@:2}"
echo "Finished $(date) ${SECONDS}s"
