#!/bin/bash
# Follow-up a2 (notes/prereg_followup_experiments.md): definitional sentences without pinyin. Same placement rules as
# scripts/slurm/submit_followup.sh (byurc --prefer safe, A100 tier, never standby).
set -e
cd "$(dirname "$0")/../.."
git -C ~/tools/byurc pull -q 2>/dev/null || true
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
gpu() {  # mem walltime [sbatch args...]
  local mem=$1 walltime=$2 place; shift 2
  place=$("$HOME/tools/byurc/bin/byurc" pick-partition --tier a100 --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --prefer safe --format sbatch 2>/dev/null | tail -1)
  case "$place" in --partition*) ;; *) echo "byurc gave no placement: $place" >&2; exit 1;; esac
  case "$place" in *standby*) echo "refusing standby placement: $place" >&2; exit 1;; esac
  sbatch --parsable --nodes=1 -c 8 $place --mem="$mem" --time="$walltime" "$@"
}
cpu() { local mem=$1 t=$2; shift 2; sbatch --parsable --nodes=1 -c 2 --mem=$mem --time=$t "$@"; }
GEN=$(gpu 100G 1:10:00 -J DL_teacher_defsentnp -o logs/DL_teacher_defsentnp_%j.out --wrap="$E0; \$P src/llm_teacher_data.py --n 20 --splits _s1 _s2 --mode defsent_np --prefix llm_teacher_defsentnp")
echo "teacher $GEN"
for m in nllb-600M nllb-3.3B; do
  if [ $m = nllb-3.3B ]; then bf=--bf16; T=2:45:00; else bf=""; T=2:10:00; fi
  for sp in _s1 _s2; do
    A=$(gpu 128G $T --dependency=afterok:$GEN -J DL_defsentnp10_mean${sp}_$m -o logs/DL_defsentnp10_mean${sp}_${m}_%j.out --wrap="$E0; \$P src/teacher_train_data.py $m $sp 10 llm_teacher_defsentnp_pairs.jsonl defsentnp && \$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --epochs 3 --eval_at 100000 --data unk_train_pairs_k50_zs_${m}${sp}_defsentnp10.jsonl --out unk_v3_info${sp}/$m --tag_suffix _defsentnp10_mean")
    PK=$(cpu 8G 0:15:00 --dependency=afterok:$A -J DL_packdefsentnp${sp}_$m -o logs/DL_packdefsentnp${sp}_${m}_%j.out --wrap="$E0; \$P src/prep_ref_judge.py $m $sp unk_v3_info${sp} mean_cjk_defsentnp10_mean defsentnp10_mean")
    for jm in Qwen/Qwen2.5-32B-Instruct google/gemma-2-27b-it; do
      gpu 100G 0:30:00 --dependency=afterok:$PK -J DL_judgefollow2${sp}_$m -o logs/DL_judgefollow2${sp}_${m}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $sp --tag _zsfollow2${sp}_$m --zs_variants mean gm_full_ctx_py full50 synth10_mean def10_mean defsent10_mean defsentnp10_mean" >/dev/null
    done
    echo "$m$sp train=$A pack=$PK"
  done
done
