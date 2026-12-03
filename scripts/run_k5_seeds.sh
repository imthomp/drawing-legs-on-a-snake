#!/bin/bash
# K=5 low-budget sweep, extra seeds + shuffled-pinyin control; 3 parallel chains on one GPU (NLLB-600M is small).
module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src
cd /home/it238/projects/drawing-legs-on-a-snake
run() { .venv/bin/python src/train_unk_embeddings.py --model nllb-600M --init $1 --lora --seed $2 --data unk_train_pairs_k5.jsonl --epochs 3 --eval_at 100000 --out unk_v3_k5/nllb-600M > logs/k5_seed_${1}_s$2.log 2>&1; }
( run pinyin_shuf 0; run pinyin_shuf 1; run pinyin_shuf 2 ) &
( run mean_cjk 1; run mean_cjk 2; run comp_nbrs 1 ) &
( run pinyin_str 1; run pinyin_str 2; run comp_nbrs 2 ) &
wait; echo K5_SEEDS_DONE
