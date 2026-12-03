#!/bin/bash
# Close the initialization gaps (2026-10-07): K=5 sweep on NLLB-3.3B / opus-mt / M2M (3 seeds), mean_pinyin arm
# everywhere, and K=50 pinyin_str / pinyin_shuf / mean_pinyin where missing. One job per run.
cd /home/it238/projects/drawing-legs-on-a-snake
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src; cd /home/it238/projects/drawing-legs-on-a-snake; .venv/bin/python'
declare -A K50=( [nllb-600M]=unk_train_pairs_k50.jsonl [nllb-3.3B]=unk_train_pairs_k50.jsonl [opus-mt]=unk_train_pairs_k50_opus-mt.jsonl [m2m100-1.2B]=unk_train_pairs_k50_m2m100-1.2B.jsonl )
declare -A K5=( [nllb-600M]=unk_train_pairs_k5.jsonl [nllb-3.3B]=unk_train_pairs_k5.jsonl [opus-mt]=unk_train_pairs_k5_opus-mt.jsonl [m2m100-1.2B]=unk_train_pairs_k5_m2m100-1.2B.jsonl )
bf() { [[ $1 == nllb-3.3B || $1 == m2m100-1.2B ]] && echo --bf16; }
sub() {  # model init seed data out time dep
  local dep=""; [ -n "$7" ] && dep="--dependency=afterok:$7"
  sbatch --parsable --partition=cs2,cs --qos=cs --gres=gpu:1 --cpus-per-task=8 --mem=128G --time=$6 $dep \
    -J ig_${1}_${2}_s$3_$(basename $5) -o logs/ig_${1}_${2}_s$3_$(basename $5)_%j.out \
    --wrap="$E0 src/train_unk_embeddings.py --model $1 --init $2 --lora --seed $3 $(bf $1) --data $4 --epochs 3 --eval_at 100000 --out $5"
}
MO=$(sbatch --parsable --partition=m9 --cpus-per-task=4 --mem=32G --time=6:00:00 -J mine_k5_opus -o logs/mine_k5_opus_%j.out --wrap="$E0 src/mine_unk_pairs.py 5 opus-mt")
MM=$(sbatch --parsable --partition=m9 --cpus-per-task=4 --mem=32G --time=6:00:00 -J mine_k5_m2m -o logs/mine_k5_m2m_%j.out --wrap="$E0 src/mine_unk_pairs.py 5 m2m100-1.2B")
declare -A DEP=( [nllb-3.3B]="" [opus-mt]=$MO [m2m100-1.2B]=$MM )
for m in nllb-3.3B opus-mt m2m100-1.2B; do            # K=5 sweep on three more models
  sub $m unk 0 ${K5[$m]} unk_v3_k5/$m 3:00:00 "${DEP[$m]}"
  for init in mean_cjk comp_nbrs pinyin_str pinyin_shuf mean_pinyin; do for s in 0 1 2; do
    sub $m $init $s ${K5[$m]} unk_v3_k5/$m 3:00:00 "${DEP[$m]}"; done; done
done
for s in 0 1 2; do sub nllb-600M mean_pinyin $s ${K5[nllb-600M]} unk_v3_k5/nllb-600M 3:00:00 ""; done   # mixed init, K=5, 600M
for m in nllb-600M nllb-3.3B; do for init in pinyin_shuf mean_pinyin; do sub $m $init 0 ${K50[$m]} unk_v3/$m 8:00:00 ""; done; done
for m in opus-mt m2m100-1.2B; do for init in pinyin_str pinyin_shuf mean_pinyin; do sub $m $init 0 ${K50[$m]} unk_v3/$m 8:00:00 ""; done; done
echo "mining: $MO $MM"
