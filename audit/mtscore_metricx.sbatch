#!/bin/bash
#SBATCH --job-name=DL_mtscore_metricx
#SBATCH --partition=cs2
#SBATCH --qos=cs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/nobackup/archive/usr/it238/drawing-legs-on-a-snake/audit_mtscore_metricx/%x-%j.out
# Placement: cs2 H100 under qos=cs (not standby), start estimate "now" on 2026-12-08. COMET twin ran 4 min on cs2.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OUT=/nobackup/archive/usr/it238/drawing-legs-on-a-snake/audit_mtscore_metricx
SNAKE=/home/it238/projects/drawing-legs-on-a-snake
MTS=/home/it238/tools/mtscore
cd "$SNAKE"
PYTHONPATH=src .venv/bin/python audit/mtscore_metricx.py prepare "$OUT"
for stage in slice full; do
  (cd "$MTS" && .venv/bin/python -m mtscore.run --metric MetricX-24-L --items "$OUT/$stage.parquet" --out "$OUT/$stage")
  .venv/bin/python audit/mtscore_metricx.py "$stage" "$OUT"   # exits non-zero (stops) if the slice fails
done
cp "$OUT/full_comparison.json" "$SNAKE/audit/mtscore_metricx_full_comparison.json"
