#!/bin/bash
# Round 5 (2026-10-12): seeds for main remedies, extra judge, structure baselines (zs + few-shot), few-shot completion,
# zero-data on nllb-1.3B / mbart-50 / madlad-3b, embedding-neighbor probe.
cd /home/it238/projects/drawing-legs-on-a-snake
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd /home/it238/projects/drawing-legs-on-a-snake; P=.venv/bin/python'
CS="--partition=cs2,cs --qos=cs"; MX="--partition=dw,dwmatrix --qos=matrix"
G="--gres=gpu:1 --cpus-per-task=8"
bf() { case $1 in nllb-3.3B|m2m100-1.2B|madlad-3b) echo --bf16;; esac; }
K50() { case $1 in nllb-*) echo unk_train_pairs_k50.jsonl;; *) echo unk_train_pairs_k50_$1.jsonl;; esac; }
ZSV="mean gloss_mapped2_pinyin1 gloss_mapped_pinyin perchar gloss_mapped pinyin radical pred_struct pred_struct2 pred_stroke pred_glyph shuffled_gloss_mapped"
post() { # model sfx dep queue
  local dep=""; [ -n "$3" ] && dep="--dependency=afterok:$3"
  sbatch --parsable $dep $4 $G --mem=160G --time=8:00:00 -J r5_post_$1$2 -o logs/r5_post_$1$2_%j.out \
    --wrap="$E0; \$P src/zero_shot_inits.py --model $1 --suffix '$2' && \$P src/eval_swapped.py --model $1 $(bf $1) --suffix '$2' && \$P src/llm_word_judge.py --only_zs --model $1 --suffix '$2' --tag _zs_$1$2 --zs_variants $ZSV"; }
# A) seeds for the main remedies (K=50)
for m in nllb-600M nllb-3.3B; do for s in 1 2; do
  for c in "unk --lora" "unk --lora --decompose pinyin" "mean_cjk" "mean_cjk --lora"; do
    sbatch --parsable $CS $G --mem=128G --time=12:00:00 -J r5_seed_${m}_s$s -o logs/r5_seed_${m}_s${s}_%j.out \
      --wrap="$E0; \$P src/train_unk_embeddings.py --model $m --init $c --seed $s $(bf $m) --data $(K50 $m) --epochs 3 --eval_at 100000 --out unk_v3/$m" >/dev/null
  done; done; done
# B) extra judge (main 600M, Traditional/Cantonese, WMT24++)
sbatch --parsable $CS $G --mem=160G --time=8:00:00 -J r5_judge_extra -o logs/r5_judge_extra_%j.out --wrap="$E0; \$P src/judge_extra.py" >/dev/null
# D) structure baselines in the zero-data setting (base split, regenerates zs_inits.pt with pred_struct2 / pred_stroke)
D600=$(post nllb-600M "" "" "$CS"); D33=$(post nllb-3.3B "" "" "$CS")
# C) few-shot completion and E) few-shot structure baselines (after zs_inits.pt is regenerated)
few() { # model n variant dep
  sbatch --parsable --dependency=afterok:$4 $MX $G --mem=128G --time=12:00:00 -J r5_few_$1_n$2_$3 -o logs/r5_few_$1_n$2_$3_%j.out \
    --wrap="$E0; \$P src/train_unk_embeddings.py --model $1 --init mean_cjk $(bf $1) --data unk_train_pairs_k50_zs_$1_few$2.jsonl --epochs 3 --eval_at 100000 --out unk_v3_few/$1 --tag_suffix _few$2_$3 --init_override results/unk_v3_zs/$1/zs_inits.pt $3" >/dev/null; }
fewmean() { sbatch --parsable $MX $G --mem=128G --time=12:00:00 -J r5_few_$1_n$2_mean -o logs/r5_few_$1_n$2_mean_%j.out \
    --wrap="$E0; \$P src/train_unk_embeddings.py --model $1 --init mean_cjk $(bf $1) --data unk_train_pairs_k50_zs_$1_few$2.jsonl --epochs 3 --eval_at 100000 --out unk_v3_few/$1 --tag_suffix _few$2" >/dev/null; }
for m in nllb-600M nllb-3.3B; do D=$D600; [ $m = nllb-3.3B ] && D=$D33
  for n in 1 2 5 10 20; do few $m $n gloss_mapped2_pinyin1 $D; done
  for n in 10 20; do fewmean $m $n; few $m $n gloss_mapped_pinyin $D; few $m $n perchar $D; done
  for n in 1 2 5; do for v in radical pred_struct pred_glyph; do few $m $n $v $D; done; done
done
# F) zero-data on more models
for m in nllb-1.3B mbart-50 madlad-3b; do
  dep=""
  if [ $m != nllb-1.3B ]; then
    MJ=$(sbatch --parsable --partition=m9 --cpus-per-task=4 --mem=48G --time=10:00:00 -J r5_mine_$m -o logs/r5_mine_${m}_%j.out \
      --wrap="$E0; \$P src/mine_unk_pairs.py 50 $m && \$P src/heldout_chars.py $m"); dep="--dependency=afterok:$MJ"
  fi
  sbatch --parsable $dep $CS $G --mem=128G --time=4:00:00 -J r5_unk_$m -o logs/r5_unk_${m}_%j.out \
    --wrap="$E0; \$P src/train_unk_embeddings.py --model $m --init unk $(bf $m) --data $(K50 $m) --epochs 3 --eval_at 100000 --out unk_v3/$m" >/dev/null
  T=$(sbatch --parsable $dep $CS $G --mem=160G --time=12:00:00 -J r5_zstrain_$m -o logs/r5_zstrain_${m}_%j.out \
    --wrap="$E0; \$P src/train_unk_embeddings.py --model $m --init mean_cjk $(bf $m) --data unk_train_pairs_k50_zs_$m.jsonl --epochs 3 --eval_at 100000 --out unk_v3_zs/$m")
  post $m "" $T "$CS" >/dev/null
done
# G) embedding-neighbor probe (validation, then learned rows for both NLLB sizes)
sbatch --parsable $CS $G --mem=96G --time=4:00:00 -J r5_neighbors -o logs/r5_neighbors_%j.out \
  --wrap="$E0; \$P src/embedding_neighbors.py --model nllb-600M --rows results/_validation/pinyin_init_rows.pt && mv results/embedding_neighbors.csv results/_validation/neighbors_on_pinyin_init.csv; \$P src/embedding_neighbors.py --model nllb-600M && \$P src/embedding_neighbors.py --model nllb-3.3B" >/dev/null
echo "round 5 submitted"
