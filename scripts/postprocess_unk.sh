#!/bin/bash
# Post-process coverage-fix runs: MetricX for new outputs, all analyses, macros, PDF. Safe to rerun.
set -e
module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq texlive/2024
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src
cd /home/it238/projects/drawing-legs-on-a-snake
PY=.venv/bin/python
$PY src/score_metricx.py
$PY src/analyze_unk_v3.py > logs/postprocess_analyze_unk_v3.txt
$PY src/name_recovery.py > logs/postprocess_name_recovery.txt
$PY src/name_seen_unseen.py > logs/postprocess_name_seen_unseen.txt
$PY scripts/generate_macros_v2.py
(cd latex && latexmk -xelatex -interaction=nonstopmode -quiet main.tex > /dev/null 2>&1 || true)
python3 scripts/check_hardcoded.py || true
echo POSTPROCESS_DONE
