#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=cs
#SBATCH --qos=cs
#SBATCH --exclude=cs-1-2
#SBATCH --job-name=mt_correlation
#SBATCH --output=logs/correlation_%j.out
#SBATCH --error=logs/correlation_%j.err

# Correlation analysis: does radical encoding confidence predict MT degradation?
# Loads saved probing reps, re-trains probe for per-char confidence,
# then translates test set under baseline vs radicals, computes ΔCOMET,
# and correlates with confidence. Expected: negative Spearman r.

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

# Check required assets
$PYTHON - <<'EOF'
import os
os.environ.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1'})
from pathlib import Path
import sys

PROJECT = Path('/home/it238/projects/drawing-legs-on-a-snake')
checks = [
    ('kRSUnicode.txt',         lambda: PROJECT/'data'/'kRSUnicode.txt'),
    ('radical_reps_opus-mt',   lambda: PROJECT/'results'/'probing'/'radical_reps_opus-mt.npz'),
    ('radical_reps_nllb-600M', lambda: PROJECT/'results'/'probing'/'radical_reps_nllb-600M.npz'),
]
for name, fn in checks:
    p = fn()
    if not p.exists():
        print(f"  MISSING file: {p}"); sys.exit(1)
    print(f"  {name}: OK ({p.stat().st_size // 1024}KB)")

from datasets import load_dataset
from transformers import MarianTokenizer, AutoTokenizer
from comet import download_model, load_from_checkpoint
for name, fn in [
    ("WMT19",      lambda: load_dataset('wmt19','zh-en',split='train[:1]')),
    ("opus-mt",    lambda: MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-zh-en')),
    ("nllb-600M",  lambda: AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M', src_lang='zho_Hans')),
    ("COMET",      lambda: load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))),
]:
    try:
        fn(); print(f"  {name}: OK")
    except Exception as e:
        print(f"  {name}: MISSING — {e}"); sys.exit(1)
EOF
[ $? -ne 0 ] && exit 1

PYTHONPATH="$PROJECT_DIR/src" $PYTHON src/correlation_probe_mt.py

EXIT_CODE=$?
[ $EXIT_CODE -eq 0 ] && echo "✓ Correlation analysis done." || \
    { echo "✗ Failed (exit $EXIT_CODE)"; exit $EXIT_CODE; }
echo "Finished: $(date)  Runtime: ${SECONDS}s"
