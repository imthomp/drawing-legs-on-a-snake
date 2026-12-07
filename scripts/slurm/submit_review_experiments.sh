#!/bin/bash
# Reviewer experiments (notes/prereg_review_experiments.md). Placement: byurc --prefer safe (no standby: preempted jobs
# are cancelled here and kill their dependents). A100 required.
#   A: into-Chinese zs on _s1/_s2 with every initialization swapped in; synth + few50 on _s2 (writing replication)
#   B: reading, _s1/_s2: synth10_mean, nodict10_mean, def10_mean (mean start, 10 pairs), packaged and judged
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
SWAPS="radical pred_struct pred_glyph pinyin gloss gloss_mapped gm_full_ctx_py"
# B inputs: LLM examples without the dictionary (one generation job) and definition pairs (CPU)
NODICT=$(gpu 100G 2:30:00 -J DL_teacher_nodict -o logs/DL_teacher_nodict_%j.out --wrap="$E0; \$P src/llm_teacher_data.py --n 20 --batch 8 --splits _s1 _s2 --no_dict --prefix llm_teacher_nodict")
DEF=$(cpu 8G 0:20:00 -J DL_defpairs -o logs/DL_defpairs_%j.out --wrap="$E0; \$P src/definition_pairs.py --n 10 --splits _s1 _s2")
echo "nodict teacher $NODICT, definition pairs $DEF"
for m in nllb-600M nllb-3.3B; do
  if [ $m = nllb-3.3B ]; then bf=--bf16; T=2:55:00; TZ=3:30:00; else bf=""; T=2:20:00; TZ=2:45:00; fi
  R="\$P src/train_into_zh.py --model $m $bf"
  for sp in _s1 _s2; do
    # A: writing test with every initialization swapped in (zs), + replication arms on _s2
    gpu 128G $TZ -J DL_intozh_swaps${sp}_$m -o logs/DL_intozh_swaps${sp}_${m}_%j.out --wrap="$E0; $R --mode zs --heldout_split $sp --data unk_train_pairs_k50_zs_${m}${sp}.jsonl --swap_variants $SWAPS" >/dev/null
    if [ $sp = _s2 ]; then
      gpu 128G $T -J DL_intozh_synth${sp}_$m -o logs/DL_intozh_synth${sp}_${m}_%j.out --wrap="$E0; $R --mode synth --heldout_split $sp --data unk_train_pairs_k50_zs_${m}${sp}_synth20.jsonl --init_override results/unk_v3_zs${sp}/$m/zs_rich_inits.pt gm_full_ctx_py" >/dev/null
      gpu 128G $T -J DL_intozh_few50${sp}_$m -o logs/DL_intozh_few50${sp}_${m}_%j.out --wrap="$E0; $R --mode few50 --heldout_split $sp --data unk_train_pairs_k50_zs_${m}${sp}_few50.jsonl" >/dev/null
    fi
    # B: three arms, mean start, 10 pairs
    TR=""
    for arm in "synth llm_teacher_pairs.jsonl" "nodict llm_teacher_nodict_pairs.jsonl" "def definition_pairs.jsonl"; do
      set -- $arm; name=$1; pf=$2
      case $name in synth) dep="";; nodict) dep="--dependency=afterok:$NODICT";; def) dep="--dependency=afterok:$DEF";; esac
      J=$(gpu 128G $T $dep -J DL_${name}10_mean${sp}_$m -o logs/DL_${name}10_mean${sp}_${m}_%j.out --wrap="$E0; \$P src/teacher_train_data.py $m $sp 10 $pf $name && \$P src/train_unk_embeddings.py --model $m --init mean_cjk $bf --data unk_train_pairs_k50_zs_${m}${sp}_${name}10.jsonl --epochs 3 --eval_at 100000 --out unk_v3_info${sp}/$m --tag_suffix _${name}10_mean")
      TR="$TR:$J"
    done
    PK=$(cpu 8G 0:15:00 --dependency=afterok$TR -J DL_packinfo${sp}_$m -o logs/DL_packinfo${sp}_${m}_%j.out --wrap="$E0; for n in synth nodict def; do \$P src/prep_ref_judge.py $m $sp unk_v3_info${sp} \"mean_cjk_\${n}10_mean\" \${n}10_mean || exit 1; done")
    for jm in Qwen/Qwen2.5-32B-Instruct google/gemma-2-27b-it; do
      gpu 100G 0:40:00 --dependency=afterok:$PK -J DL_judgeinfo${sp}_$m -o logs/DL_judgeinfo${sp}_${m}_%j.out --wrap="$E0; JUDGE_MODEL=$jm \$P src/llm_word_judge.py --only_zs --model $m --suffix $sp --tag _zsinfo${sp}_$m --zs_variants mean gm_full_ctx_py full50 synth10_mean nodict10_mean def10_mean" >/dev/null
    done
    echo "$m$sp info trainings=$TR pack=$PK"
  done
done
