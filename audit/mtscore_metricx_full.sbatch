#!/bin/bash
#SBATCH --job-name=DL_mtscore_metricx_full
#SBATCH --partition=cs2
#SBATCH --qos=cs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/nobackup/archive/usr/it238/drawing-legs-on-a-snake/audit_mtscore_metricx/%x-%j.out
# Full stage only, judged by AMENDMENT 2 in audit/mtscore_metricx.py (the slice failed the original float tolerances).
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OUT=/nobackup/archive/usr/it238/drawing-legs-on-a-snake/audit_mtscore_metricx
SNAKE=/home/it238/projects/drawing-legs-on-a-snake
(cd /home/it238/tools/mtscore && .venv/bin/python -m mtscore.run --metric MetricX-24-L --items "$OUT/full.parquet" --out "$OUT/full")
cd "$SNAKE" && .venv/bin/python audit/mtscore_metricx.py full "$OUT"
