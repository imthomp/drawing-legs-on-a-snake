#!/bin/bash
# LLM-teacher pilot (notes/prereg_llm_teacher.md): teacher generation -> prior rows -> 12 trainings -> package + judges.
# Placement per BYU_ORC_AGENTS.md: an A100 is a real requirement (32B teacher/judges need 80 GB; keeps training on the
# GPU type of the matched references). A100 nodes exist only in partitions gated by QOS (cs: qos cs; dw/dwmatrix: qos
# matrix; see /run/slurm/conf/partitions.conf), so a partition+QOS pair is required. We ask Slurm once (--test-only)
# which pair starts sooner and use it for the whole chain. Time limits: reference runs 1:50 (600M) / 2:20 (3.3B), +25%.
set -e
cd "$(dirname "$0")/../.."
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
A100_OPTIONS=("--partition=dw,dwmatrix --qos=matrix" "--partition=cs --qos=cs")
PLACE=""; BEST=""
for opt in "${A100_OPTIONS[@]}"; do
  t=$(sbatch --test-only $opt --nodes=1 -c 8 --gres=gpu:a100:1 --mem=100G --time=3:00:00 --wrap=true 2>&1 | grep -o 'start at [0-9T:-]*' | cut -d' ' -f3)
  if [ -n "$t" ] && { [ -z "$BEST" ] || [[ "$t" < "$BEST" ]]; }; then BEST=$t; PLACE=$opt; fi
done
[ -n "$PLACE" ] || { echo "no A100 placement available"; exit 1; }
echo "A100 placement: $PLACE (estimated start $BEST)"

submit_gpu() {  # mem walltime [sbatch args...]
  local mem=$1 walltime=$2
  shift 2
  sbatch --parsable --nodes=1 -c 8 --gres=gpu:a100:1 $PLACE --mem="$mem" --time="$walltime" "$@"
}

GEN=$(submit_gpu 100G 3:00:00 -J snake_teacher -o logs/snake_teacher_%j.out --wrap="$E0; \$P src/llm_teacher_data.py --n 20 --batch 8")
echo "teacher $GEN"
for m in nllb-600M nllb-3.3B; do
  if [ $m = nllb-3.3B ]; then a=--bf16; b=""; T=2:55:00; else a=""; b=--bf16; T=2:20:00; fi
  for sp in _s1 _s2; do
    R="src/zs_rich_priors.py --model $m --suffix $sp --only none --save_inits gm_full_ctx_py"
    INIT=$(submit_gpu 96G 0:40:00 -J snake_prior${sp}_$m -o logs/snake_prior${sp}_${m}_%j.out --wrap="$E0; \$P $R $a || \$P $R $b")
    TR=""
    for v in synth20_prior synth10_prior synth20_mean; do
      n=${v#synth}; n=${n%%_*}
      ov=""; dep="afterok:$GEN"
      if [[ $v == *_prior ]]; then ov="--init_override results/unk_v3_zs${sp}/$m/zs_rich_inits.pt gm_full_ctx_py"; dep="afterok:$GEN:$INIT"; fi
      bf=""; [ $m = nllb-3.3B ] && bf=--bf16
      J=$(submit_gpu 128G "$T" --dependency=$dep -J snake_${v}${sp}_$m -o logs/snake_${v}${sp}_${m}_%j.out --wrap="$E0; \$P src/teacher_train_data.py $m $sp $n && \$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --data unk_train_pairs_k50_zs_${m}${sp}_synth${n}.jsonl --epochs 3 --eval_at 100000 --out unk_v3_synth${sp}/$m --tag_suffix _$v $ov")
      TR="$TR:$J"
    done
    PK_CMD="\$P src/prep_ref_judge.py $m $sp unk_v3_synth${sp} 'mean_cjk_synth20_prior' synth20_prior && \$P src/prep_ref_judge.py $m $sp unk_v3_synth${sp} 'mean_cjk_synth10_prior' synth10_prior && \$P src/prep_ref_judge.py $m $sp unk_v3_synth${sp} 'mean_cjk_synth20_mean' synth20_mean"
    PK_JOB=$(sbatch --parsable --dependency=afterok$TR --nodes=1 -c 1 --mem=8G --time=0:15:00 \
      -J snake_pack${sp}_$m -o logs/snake_pack${sp}_${m}_%j.out --wrap="$E0; $PK_CMD")
    for jm in Qwen/Qwen2.5-32B-Instruct google/gemma-2-27b-it; do
      submit_gpu 100G 0:40:00 --dependency=afterok:$PK_JOB -J snake_judge${sp}_$m \
        -o logs/snake_judge${sp}_${m}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $sp --tag _zsteach${sp}_$m --zs_variants mean gm_full_ctx_py full50 synth20_prior synth10_prior synth20_mean" >/dev/null
    done
    echo "$m$sp prior=$INIT trains=$TR package=$PK_JOB"
  done
done
