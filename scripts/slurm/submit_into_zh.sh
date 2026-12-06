#!/bin/bash
# Into-Chinese (en->zh) experiment (design: notes/prereg_cantonese.md "Into-Chinese"; src/train_into_zh.py).
# Per NLLB size: untouched baseline; full (every mined pair, reversed); and on held-out split 2 (_s1): zs (mean, then
# the prior swapped in), synth (20 LLM pairs, prior start), few50 (every real pair of the held-out characters).
# Placement: byurc picks the soonest A100. CAUTION: standby jobs here are cancelled on preemption (not requeued); prefer safe QOS.
set -e
cd "$(dirname "$0")/../.."
git -C ~/tools/byurc pull -q 2>/dev/null || true
E0='module purge; module load python/3.12 cuda/12.8.1-jesavxf cudnn/8.9.7.29-12-3s4v3zq; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd '"$PWD"'; P=.venv/bin/python'
submit_gpu() {  # mem walltime [sbatch args...]
  local mem=$1 walltime=$2 place; shift 2
  place=$("$HOME/tools/byurc/bin/byurc" pick-partition --tier a100 --eta --walltime "$walltime" --mem "$mem" --cpus 8 --queue-anyway --prefer safe --format sbatch 2>/dev/null | tail -1)
  case "$place" in --partition*) ;; *) echo "byurc gave no placement: $place" >&2; exit 1;; esac
  sbatch --parsable --nodes=1 -c 8 $place --mem="$mem" --time="$walltime" "$@"
}
for m in nllb-600M nllb-3.3B; do
  if [ $m = nllb-3.3B ]; then bf=--bf16; T=3:15:00; else bf=""; T=2:30:00; fi
  R="\$P src/train_into_zh.py --model $m $bf"
  ids=""
  ids="$ids $(submit_gpu 64G 0:40:00 -J DL_intozh_untouched_$m -o logs/DL_intozh_untouched_${m}_%j.out --wrap="$E0; $R --mode untouched")"
  ids="$ids $(submit_gpu 128G $T -J DL_intozh_full_$m -o logs/DL_intozh_full_${m}_%j.out --wrap="$E0; $R --mode full --data unk_train_pairs_k50.jsonl")"
  ids="$ids $(submit_gpu 128G $T -J DL_intozh_zs_$m -o logs/DL_intozh_zs_${m}_%j.out --wrap="$E0; $R --mode zs --heldout_split _s1 --data unk_train_pairs_k50_zs_${m}_s1.jsonl")"
  ids="$ids $(submit_gpu 128G $T -J DL_intozh_synth_$m -o logs/DL_intozh_synth_${m}_%j.out --wrap="$E0; $R --mode synth --heldout_split _s1 --data unk_train_pairs_k50_zs_${m}_s1_synth20.jsonl --init_override results/unk_v3_zs_s1/$m/zs_rich_inits.pt gm_full_ctx_py")"
  ids="$ids $(submit_gpu 128G $T -J DL_intozh_few50_$m -o logs/DL_intozh_few50_${m}_%j.out --wrap="$E0; $R --mode few50 --heldout_split _s1 --data unk_train_pairs_k50_zs_${m}_s1_few50.jsonl")"
  echo "$m:$ids"
done
