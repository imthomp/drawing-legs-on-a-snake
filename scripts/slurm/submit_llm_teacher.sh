#!/bin/bash
# LLM-teacher pilot (notes/prereg_llm_teacher.md): teacher generation -> prior rows -> 12 trainings -> package + judges.
# Per BYU_ORC_AGENTS.md: no partition; a100 is a real requirement (32B teacher/judges need 80 GB; keeps training on the
# same GPU type as the matched references). Time limits: reference runs took 1:50 (600M) / 2:20 (3.3B), +25%.
set -e
cd "$(dirname "$0")/../.."
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
G="--nodes=1 --gres=gpu:a100:1 -c 8"
GEN=$(sbatch --parsable $G --mem=100G --time=3:00:00 -J snake_teacher -o logs/snake_teacher_%j.out --wrap="$E0; \$P src/llm_teacher_data.py --n 20 --batch 8")
echo "teacher $GEN"
for m in nllb-600M nllb-3.3B; do
  if [ $m = nllb-3.3B ]; then a=--bf16; b=""; T=2:55:00; else a=""; b=--bf16; T=2:20:00; fi
  for sp in _s1 _s2; do
    R="src/zs_rich_priors.py --model $m --suffix $sp --only none --save_inits gm_full_ctx_py"
    INIT=$(sbatch --parsable $G --mem=96G --time=0:40:00 -J snake_prior${sp}_$m -o logs/snake_prior${sp}_${m}_%j.out --wrap="$E0; \$P $R $a || \$P $R $b")
    TR=""
    for v in synth20_prior synth10_prior synth20_mean; do
      n=${v#synth}; n=${n%%_*}
      ov=""; dep="afterok:$GEN"
      if [[ $v == *_prior ]]; then ov="--init_override results/unk_v3_zs${sp}/$m/zs_rich_inits.pt gm_full_ctx_py"; dep="afterok:$GEN:$INIT"; fi
      bf=""; [ $m = nllb-3.3B ] && bf=--bf16
      J=$(sbatch --parsable --dependency=$dep $G --mem=128G --time=$T -J snake_${v}${sp}_$m -o logs/snake_${v}${sp}_${m}_%j.out --wrap="$E0; \$P src/teacher_train_data.py $m $sp $n && \$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --data unk_train_pairs_k50_zs_${m}${sp}_synth${n}.jsonl --epochs 3 --eval_at 100000 --out unk_v3_synth${sp}/$m --tag_suffix _$v $ov")
      TR="$TR:$J"
    done
    PK="\$P src/prep_ref_judge.py $m $sp unk_v3_synth${sp} 'mean_cjk_synth20_prior' synth20_prior && \$P src/prep_ref_judge.py $m $sp unk_v3_synth${sp} 'mean_cjk_synth10_prior' synth10_prior && \$P src/prep_ref_judge.py $m $sp unk_v3_synth${sp} 'mean_cjk_synth20_mean' synth20_mean"
    for jm in Qwen/Qwen2.5-32B-Instruct google/gemma-2-27b-it; do
      sbatch --parsable --dependency=afterok$TR $G --mem=100G --time=0:40:00 -J snake_judge${sp}_$m -o logs/snake_judge${sp}_${m}_%j.out --wrap="$E0; $PK && JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $sp --tag _zsteach${sp}_$m --zs_variants mean gm_full_ctx_py full50 synth20_prior synth10_prior synth20_mean" >/dev/null
    done
    echo "$m$sp prior=$INIT trains=$TR"
  done
done
