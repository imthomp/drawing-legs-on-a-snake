#!/bin/bash
# Unknown-character fix, v3: 4 models × {unk, lora_unk, mean_cjk, lora_mean_cjk, lora_comp_nbrs}; held-out eval.
# usage: bash scripts/submit_unk_v3.sh <mine_nllb_jobid> <mine_m2m_jobid> <mine_opus_jobid>
cd /home/it238/projects/drawing-legs-on-a-snake
ENV='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd /home/it238/projects/drawing-legs-on-a-snake; PYTHONPATH=src .venv/bin/python src/train_unk_embeddings.py'
declare -A DATA=( [nllb-600M]=unk_train_pairs_k50.jsonl [nllb-3.3B]=unk_train_pairs_k50.jsonl [m2m100-1.2B]=unk_train_pairs_k50_m2m100-1.2B.jsonl [opus-mt]=unk_train_pairs_k50_opus-mt.jsonl )
declare -A DEP=( [nllb-600M]=$1 [nllb-3.3B]=$1 [m2m100-1.2B]=$2 [opus-mt]=$3 )
for m in nllb-3.3B nllb-600M m2m100-1.2B opus-mt; do
  if [ $m = nllb-3.3B ]; then RES="--partition=m13h --qos=gpu --mem=128G"; EXTRA="--bf16"; else RES="--partition=m9g,m13l,m13h --qos=gpu --mem=64G"; EXTRA=""; fi
  for c in unk lora_unk mean_cjk lora_mean_cjk lora_comp_nbrs; do
    init=${c#lora_}; LORA=""; [[ $c == lora_* ]] && LORA="--lora"
    D=""; [ $c != unk ] && D="--dependency=afterok:${DEP[$m]}"
    sbatch --parsable $D --time=1-12:00:00 --cpus-per-task=8 --gres=gpu:1 $RES --job-name=u3_${m}_$c \
      --output=logs/u3_${m}_${c}_%j.out --error=logs/u3_${m}_${c}_%j.err \
      --wrap="$ENV --model $m --init $init $LORA $EXTRA --data ${DATA[$m]} --epochs 3 --eval_at 100000 --out unk_v3/$m"
  done
done
