#!/bin/bash
# Confirmation of the LLM-teacher result (notes/prereg_confirmation.md): fresh held-out splits s3/s4 x NLLB-600M/3.3B.
# Per cell: split + few50 data (CPU) -> zero-data fix (mean) and few50 reference trainings -> zs inits + swapped eval +
# recommended prior export -> teacher examples for new characters (one GPU job for all cells) -> synth10_prior (primary)
# and synth20_prior trainings -> packaging -> both judges. Placement: byurc picks the A100 partition/QOS before every GPU
# submission (Isaac: "byurc is ok", 2026-12-05; A100 partitions are QOS-gated). Time limits: reference runs + 25%.
set -e
cd "$(dirname "$0")/../.."
git -C ~/tools/byurc pull -q 2>/dev/null || true
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
BYURC=$HOME/tools/byurc/bin/byurc
submit_gpu() {  # mem walltime [sbatch args...]
  local mem=$1 walltime=$2 place; shift 2
  place=$("$BYURC" pick-partition --tier a100 --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --prefer safe --format sbatch 2>/dev/null | tail -1)
  case "$place" in --partition*) ;; *) echo "byurc gave no placement: $place" >&2; exit 1;; esac
  sbatch --parsable --nodes=1 -c 8 $place --mem="$mem" --time="$walltime" "$@"
}
submit_cpu() {  # mem walltime [sbatch args...]  (no partition: BYU_ORC_AGENTS.md)
  local mem=$1 walltime=$2; shift 2
  sbatch --parsable --nodes=1 -c 2 --mem="$mem" --time="$walltime" "$@"
}
declare -A SPLIT POST ZS FEW
SPLITS=""
for m in nllb-600M nllb-3.3B; do
  for seed in 3 4; do sp=_s$seed
    SPLIT[$m$sp]=$(submit_cpu 16G 0:30:00 -J DL_split${sp}_$m -o logs/DL_split${sp}_${m}_%j.out --wrap="$E0; \$P src/heldout_chars.py $m --seed $seed && \$P src/fewshot_data.py $m 0 50 $sp")
    SPLITS="$SPLITS:${SPLIT[$m$sp]}"
  done
done
TEACH=$(submit_gpu 100G 1:30:00 --dependency=afterok$SPLITS -J DL_teacher_conf -o logs/DL_teacher_conf_%j.out --wrap="$E0; \$P src/llm_teacher_data.py --n 20 --batch 8 --splits _s1 _s2 _s3 _s4")
echo "splits $SPLITS teacher $TEACH"
for m in nllb-600M nllb-3.3B; do
  if [ $m = nllb-3.3B ]; then bf=--bf16; a=--bf16; b=""; T=2:55:00; else bf=""; a=""; b=--bf16; T=2:20:00; fi
  for sp in _s3 _s4; do
    S=${SPLIT[$m$sp]}
    Z=$(submit_gpu 128G $T --dependency=afterok:$S -J DL_zs${sp}_$m -o logs/DL_zs${sp}_${m}_%j.out --wrap="$E0; \$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --data unk_train_pairs_k50_zs_${m}${sp}.jsonl --epochs 3 --eval_at 100000 --out unk_v3_zs${sp}/$m")
    F=$(submit_gpu 128G $T --dependency=afterok:$S -J DL_few50${sp}_$m -o logs/DL_few50${sp}_${m}_%j.out --wrap="$E0; \$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --data unk_train_pairs_k50_zs_${m}${sp}_few50.jsonl --epochs 3 --eval_at 100000 --out unk_v3_few${sp}/$m --tag_suffix _few50")
    R="src/zs_rich_priors.py --model $m --suffix $sp --only gm_full_ctx_py --save_inits gm_full_ctx_py"
    PO=$(submit_gpu 96G 1:30:00 --dependency=afterok:$Z -J DL_post${sp}_$m -o logs/DL_post${sp}_${m}_%j.out --wrap="$E0; \$P src/zero_shot_inits.py --model $m --suffix $sp && \$P src/eval_swapped.py --model $m $bf --suffix $sp && (\$P $R $a || \$P $R $b)")
    TR=""
    for n in 10 20; do
      v=synth${n}_prior
      J=$(submit_gpu 128G $T --dependency=afterok:$TEACH:$PO -J DL_${v}${sp}_$m -o logs/DL_${v}${sp}_${m}_%j.out --wrap="$E0; \$P src/teacher_train_data.py $m $sp $n && \$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --data unk_train_pairs_k50_zs_${m}${sp}_synth${n}.jsonl --epochs 3 --eval_at 100000 --out unk_v3_synth${sp}/$m --tag_suffix _$v --init_override results/unk_v3_zs${sp}/$m/zs_rich_inits.pt gm_full_ctx_py")
      TR="$TR:$J"
    done
    PK=$(submit_cpu 8G 0:15:00 --dependency=afterok$TR:$F -J DL_pack${sp}_$m -o logs/DL_pack${sp}_${m}_%j.out --wrap="$E0; \$P src/prep_ref_judge.py $m $sp && \$P src/prep_ref_judge.py $m $sp unk_v3_synth${sp} 'mean_cjk_synth10_prior' synth10_prior && \$P src/prep_ref_judge.py $m $sp unk_v3_synth${sp} 'mean_cjk_synth20_prior' synth20_prior")
    for jm in Qwen/Qwen2.5-32B-Instruct google/gemma-2-27b-it; do
      submit_gpu 100G 0:40:00 --dependency=afterok:$PK -J DL_judge${sp}_$m -o logs/DL_judge${sp}_${m}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $sp --tag _zsteach${sp}_$m --zs_variants mean gm_full_ctx_py full50 synth10_prior synth20_prior" >/dev/null
    done
    echo "$m$sp zs=$Z few50=$F post=$PO synth=$TR pack=$PK"
  done
done
