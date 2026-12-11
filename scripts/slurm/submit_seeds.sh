#!/bin/bash
# s: training-seed replicates (notes/prereg_seeds.md). Seeds 1, 2 for the confirmation cells (zero-data, few50,
# synth10_prior, synth20_prior) and the pilot cells (zero-data, few50, synth10_mean, def10_mean); post-processing,
# packaging, both judges. Seed runs use split suffix <sp>r<seed> (data symlinked to <sp>) and --untagged_seed.
# Placement (Isaac: "whatever qos/partition starts them asap"): the soonest of the A100 and H100 tiers per byurc,
# never standby (preempted standby jobs are cancelled and kill their dependents). Time limits: measured A100 runs + 25%.
# Usage: bash scripts/slurm/submit_seeds.sh [links|all]
set -e
cd "$(dirname "$0")/../.."
WHAT=${1:-all}
git -C ~/tools/byurc pull -q 2>/dev/null || true
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
BYURC=$HOME/tools/byurc/bin/byurc
gpu() {  # mem walltime [sbatch args...]; soonest non-standby A100/H100 placement
  local mem=$1 walltime=$2 best="" bt="9999" t s place; shift 2
  for t in ${TIERS:-h100 a100}; do  # TIERS=a100 pins the GPU type (bf16 greedy output differs across A100/H100)
    s=$("$BYURC" pick-partition --tier $t --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --format detail 2>/dev/null \
        | awk 'NR>1 && $3!="standby" {print $4; exit}')
    if [ -n "$s" ] && [[ "$s" < "$bt" ]]; then bt=$s; best=$t; fi
  done
  [ -n "$best" ] || { echo "byurc gave no placement" >&2; exit 1; }
  place=$("$BYURC" pick-partition --tier $best --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --format sbatch 2>/dev/null | tail -1)
  case "$place" in --partition*) ;; *) echo "byurc gave no placement: $place" >&2; exit 1;; esac
  case "$place" in *standby*) place=$("$BYURC" pick-partition --tier $best --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --prefer safe --format sbatch 2>/dev/null | tail -1);; esac
  case "$place" in *standby*|"") echo "refusing standby placement: $place" >&2; exit 1;; esac
  sbatch --parsable --nodes=1 -c 8 $place --mem="$mem" --time="$walltime" "$@"
}
cpu() { local mem=$1 t=$2; shift 2; sbatch --parsable --nodes=1 -c 2 --mem=$mem --time=$t "$@"; }
JUDGES="Qwen/Qwen2.5-32B-Instruct google/gemma-2-27b-it"

links() {  # data for suffix <sp>r<r> = symlinks to the <sp> files (identical data and held-out characters)
  for m in nllb-600M nllb-3.3B; do
    for sp in _s1 _s2 _s3 _s4; do
      case $sp in _s1|_s2) arms="few50 synth10 def10";; *) arms="few50 synth10 synth20";; esac
      for r in 1 2; do
        ln -sfn zs_heldout_chars_${m}${sp}.json data/zs_heldout_chars_${m}${sp}r$r.json
        ln -sfn unk_train_pairs_k50_zs_${m}${sp}.jsonl data/unk_train_pairs_k50_zs_${m}${sp}r$r.jsonl
        for a in $arms; do ln -sfn unk_train_pairs_k50_zs_${m}${sp}_$a.jsonl data/unk_train_pairs_k50_zs_${m}${sp}r${r}_$a.jsonl; done
      done
    done
  done
  echo links done
}
links
[ "$WHAT" = links ] && exit 0
if [ "$WHAT" = redo ]; then  # bash submit_seeds.sh redo MODEL SUFFIX [TIER]: rerun the prior step and everything after it
  # TIER (a100|h100) pins the prior step to the GPU type that wrote zs_preds_mean.json: its reproduction check compares
  # bf16 greedy outputs, which differ across GPU types (42/64 on H100 vs an A100 reference, s1r2 3.3B, 2026-12-10)
  m=$2; S=$3; sp=${S%r*}; r=${S##*r}; PT=${4:-}
  if [ $m = nllb-3.3B ]; then bf=--bf16; a=--bf16; b=""; T=2:40:00; else bf=""; a=""; b=--bf16; T=2:10:00; fi
  TRAIN="\$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --epochs 3 --eval_at 100000 --seed $r --untagged_seed"
  R="src/zs_rich_priors.py --model $m --suffix $S --only gm_full_ctx_py --save_inits gm_full_ctx_py"
  PO=$(TIERS=${PT:-h100 a100} gpu 96G 1:50:00 -J DL_seed_prior${S}_$m -o logs/DL_seed_prior${S}_${m}_%j.out --wrap="$E0; (\$P $R $a || \$P $R $b)")
  if [ $sp = _s3 ] || [ $sp = _s4 ]; then
    A1=$(gpu 128G $T --dependency=afterok:$PO -J DL_seed_synth10_prior${S}_$m -o logs/DL_seed_synth10_prior${S}_${m}_%j.out --wrap="$E0; $TRAIN --data unk_train_pairs_k50_zs_${m}${S}_synth10.jsonl --out unk_v3_synth${S}/$m --tag_suffix _synth10_prior --init_override results/unk_v3_zs${S}/$m/zs_rich_inits.pt gm_full_ctx_py")
    A2=$(gpu 128G $T --dependency=afterok:$PO -J DL_seed_synth20_prior${S}_$m -o logs/DL_seed_synth20_prior${S}_${m}_%j.out --wrap="$E0; $TRAIN --data unk_train_pairs_k50_zs_${m}${S}_synth20.jsonl --out unk_v3_synth${S}/$m --tag_suffix _synth20_prior --init_override results/unk_v3_zs${S}/$m/zs_rich_inits.pt gm_full_ctx_py")
    PK=$(cpu 8G 0:15:00 --dependency=afterok:$A1:$A2 -J DL_seed_pack${S}_$m -o logs/DL_seed_pack${S}_${m}_%j.out --wrap="$E0; \$P src/prep_ref_judge.py $m $S && \$P src/prep_ref_judge.py $m $S unk_v3_synth${S} mean_cjk_synth10_prior synth10_prior && \$P src/prep_ref_judge.py $m $S unk_v3_synth${S} mean_cjk_synth20_prior synth20_prior")
    V="mean gm_full_ctx_py full50 synth10_prior synth20_prior"; TAG=_zsteach${S}_$m
  else
    PK=$(cpu 8G 0:15:00 --dependency=afterok:$PO -J DL_seed_pack${S}_$m -o logs/DL_seed_pack${S}_${m}_%j.out --wrap="$E0; \$P src/prep_ref_judge.py $m $S && \$P src/prep_ref_judge.py $m $S unk_v3_info${S} mean_cjk_synth10_mean synth10_mean && \$P src/prep_ref_judge.py $m $S unk_v3_info${S} mean_cjk_def10_mean def10_mean")
    V="mean gm_full_ctx_py full50 synth10_mean def10_mean"; TAG=_zsinfo${S}_$m
  fi
  for jm in $JUDGES; do
    gpu 100G 0:40:00 --dependency=afterok:$PK -J DL_seed_judge${S}_$m -o logs/DL_seed_judge${S}_${m}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $S --tag $TAG --zs_variants $V" >/dev/null
  done
  echo "redo $m$S prior=$PO pack=$PK"; exit 0
fi

for m in nllb-600M nllb-3.3B; do
  if [ $m = nllb-3.3B ]; then bf=--bf16; a=--bf16; b=""; T=2:40:00; TF=2:55:00; TP=1:15:00; else bf=""; a=""; b=--bf16; T=2:10:00; TF=2:20:00; TP=0:40:00; fi
  for sp in _s1 _s2 _s3 _s4; do
    for r in 1 2; do
      S=${sp}r$r
      TRAIN="\$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --epochs 3 --eval_at 100000 --seed $r --untagged_seed"
      Z=$(gpu 128G $T -J DL_seed_zs${S}_$m -o logs/DL_seed_zs${S}_${m}_%j.out --wrap="$E0; $TRAIN --data unk_train_pairs_k50_zs_${m}${S}.jsonl --out unk_v3_zs${S}/$m")
      F=$(gpu 128G $TF -J DL_seed_few50${S}_$m -o logs/DL_seed_few50${S}_${m}_%j.out --wrap="$E0; $TRAIN --data unk_train_pairs_k50_zs_${m}${S}_few50.jsonl --out unk_v3_few${S}/$m --tag_suffix _few50")
      R="src/zs_rich_priors.py --model $m --suffix $S --only gm_full_ctx_py --save_inits gm_full_ctx_py"
      PO=$(gpu 96G $TP --dependency=afterok:$Z -J DL_seed_post${S}_$m -o logs/DL_seed_post${S}_${m}_%j.out --wrap="$E0; \$P src/zero_shot_inits.py --model $m --suffix $S && \$P src/eval_swapped.py --model $m $bf --suffix $S && (\$P $R $a || \$P $R $b)")
      if [ $sp = _s3 ] || [ $sp = _s4 ]; then
        A1=$(gpu 128G $T --dependency=afterok:$PO -J DL_seed_synth10_prior${S}_$m -o logs/DL_seed_synth10_prior${S}_${m}_%j.out --wrap="$E0; $TRAIN --data unk_train_pairs_k50_zs_${m}${S}_synth10.jsonl --out unk_v3_synth${S}/$m --tag_suffix _synth10_prior --init_override results/unk_v3_zs${S}/$m/zs_rich_inits.pt gm_full_ctx_py")
        A2=$(gpu 128G $T --dependency=afterok:$PO -J DL_seed_synth20_prior${S}_$m -o logs/DL_seed_synth20_prior${S}_${m}_%j.out --wrap="$E0; $TRAIN --data unk_train_pairs_k50_zs_${m}${S}_synth20.jsonl --out unk_v3_synth${S}/$m --tag_suffix _synth20_prior --init_override results/unk_v3_zs${S}/$m/zs_rich_inits.pt gm_full_ctx_py")
        PK=$(cpu 8G 0:15:00 --dependency=afterok:$A1:$A2:$F:$PO -J DL_seed_pack${S}_$m -o logs/DL_seed_pack${S}_${m}_%j.out --wrap="$E0; \$P src/prep_ref_judge.py $m $S && \$P src/prep_ref_judge.py $m $S unk_v3_synth${S} mean_cjk_synth10_prior synth10_prior && \$P src/prep_ref_judge.py $m $S unk_v3_synth${S} mean_cjk_synth20_prior synth20_prior")
        V="mean gm_full_ctx_py full50 synth10_prior synth20_prior"; TAG=_zsteach${S}_$m
      else
        A1=$(gpu 128G $T -J DL_seed_synth10_mean${S}_$m -o logs/DL_seed_synth10_mean${S}_${m}_%j.out --wrap="$E0; $TRAIN --data unk_train_pairs_k50_zs_${m}${S}_synth10.jsonl --out unk_v3_info${S}/$m --tag_suffix _synth10_mean")
        A2=$(gpu 128G $T -J DL_seed_def10_mean${S}_$m -o logs/DL_seed_def10_mean${S}_${m}_%j.out --wrap="$E0; $TRAIN --data unk_train_pairs_k50_zs_${m}${S}_def10.jsonl --out unk_v3_info${S}/$m --tag_suffix _def10_mean")
        PK=$(cpu 8G 0:15:00 --dependency=afterok:$A1:$A2:$F:$PO -J DL_seed_pack${S}_$m -o logs/DL_seed_pack${S}_${m}_%j.out --wrap="$E0; \$P src/prep_ref_judge.py $m $S && \$P src/prep_ref_judge.py $m $S unk_v3_info${S} mean_cjk_synth10_mean synth10_mean && \$P src/prep_ref_judge.py $m $S unk_v3_info${S} mean_cjk_def10_mean def10_mean")
        V="mean gm_full_ctx_py full50 synth10_mean def10_mean"; TAG=_zsinfo${S}_$m
      fi
      for jm in $JUDGES; do
        gpu 100G 0:40:00 --dependency=afterok:$PK -J DL_seed_judge${S}_$m -o logs/DL_seed_judge${S}_${m}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $S --tag $TAG --zs_variants $V" >/dev/null
      done
      echo "$m$S zs=$Z few50=$F post=$PO arms=$A1,$A2 pack=$PK"
    done
  done
done
