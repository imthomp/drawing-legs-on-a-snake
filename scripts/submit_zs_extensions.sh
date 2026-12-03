#!/bin/bash
# All five zero-data extensions (2026-10-10). Alternates qos=cs (cs2,cs) and qos=matrix (dw,dwmatrix).
cd /home/it238/projects/drawing-legs-on-a-snake
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src; cd /home/it238/projects/drawing-legs-on-a-snake; P=.venv/bin/python'
VARS="mean gloss_mapped_pinyin gloss_mapped2_pinyin1 perchar gloss_mapped pinyin radical shuffled_gloss_mapped"
N=0
q() { N=$((N+1)); if [ $((N % 2)) -eq 0 ]; then echo "--partition=dw,dwmatrix --qos=matrix"; else echo "--partition=cs2,cs --qos=cs"; fi; }
bf() { [[ $1 == nllb-3.3B || $1 == m2m100-1.2B ]] && echo --bf16; }
train() { # model sfx -> jobid
  sbatch --parsable $(q) --gres=gpu:1 --cpus-per-task=8 --mem=128G --time=10:00:00 -J zsx_train_$1$2 -o logs/zsx_train_$1$2_%j.out \
    --wrap="$E0; \$P src/train_unk_embeddings.py --model $1 --init mean_cjk $(bf $1) --data unk_train_pairs_k50_zs_$1$2.jsonl --epochs 3 --eval_at 100000 --out unk_v3_zs$2/$1"; }
post() { # model sfx dep -> jobid
  local dep=""; [ -n "$3" ] && dep="--dependency=afterok:$3"
  sbatch --parsable $dep $(q) --gres=gpu:1 --cpus-per-task=8 --mem=160G --time=6:00:00 -J zsx_post_$1$2 -o logs/zsx_post_$1$2_%j.out \
    --wrap="$E0; \$P src/zero_shot_inits.py --model $1 --suffix '$2' && \$P src/eval_swapped.py --model $1 $(bf $1) --suffix '$2' && \$P src/llm_word_judge.py --only_zs --model $1 --suffix '$2' --tag _zs_$1$2 --zs_variants $VARS"; }
# 1) new combinations on the base split (no training)
A600=$(post nllb-600M "" ""); A33=$(post nllb-3.3B "" "")
# 2) robustness splits, 3) traditional/Cantonese, 5) opus-mt / M2M
for m in nllb-600M nllb-3.3B; do for sfx in _s1 _s2 _hant; do T=$(train $m $sfx); post $m $sfx $T > /dev/null; done; done
for m in opus-mt m2m100-1.2B; do T=$(train $m ""); post $m "" $T > /dev/null; done
# 4) few-shot curve (frozen): mean init vs mapped gloss+pinyin vs per-character prior, n = 1 2 5
for m in nllb-600M nllb-3.3B; do D=$A600; [ $m = nllb-3.3B ] && D=$A33
  for n in 1 2 5; do
    sbatch --parsable $(q) --gres=gpu:1 --cpus-per-task=8 --mem=128G --time=10:00:00 -J few_${m}_n${n}_mean -o logs/few_${m}_n${n}_mean_%j.out \
      --wrap="$E0; \$P src/train_unk_embeddings.py --model $m --init mean_cjk $(bf $m) --data unk_train_pairs_k50_zs_${m}_few$n.jsonl --epochs 3 --eval_at 100000 --out unk_v3_few/$m --tag_suffix _few$n" > /dev/null
    for v in gloss_mapped_pinyin perchar; do
      sbatch --parsable --dependency=afterok:$D $(q) --gres=gpu:1 --cpus-per-task=8 --mem=128G --time=10:00:00 -J few_${m}_n${n}_$v -o logs/few_${m}_n${n}_${v}_%j.out \
        --wrap="$E0; \$P src/train_unk_embeddings.py --model $m --init mean_cjk $(bf $m) --data unk_train_pairs_k50_zs_${m}_few$n.jsonl --epochs 3 --eval_at 100000 --out unk_v3_few/$m --tag_suffix _few${n}_$v --init_override results/unk_v3_zs/$m/zs_inits.pt $v" > /dev/null
    done
  done
done
echo "submitted; base posts $A600 $A33"
