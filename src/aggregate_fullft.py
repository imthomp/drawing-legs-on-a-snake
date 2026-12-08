"""
aggregate_fullft.py — Merge per-seed CSVs from full fine-tuning experiment.

Usage:
    python src/aggregate_fullft.py
"""
import glob
import os
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

csvs = sorted(glob.glob(os.path.join(PROJECT_DIR, 'results/legacy/fullft_results_FINAL_s*.csv')))
if not csvs:
    print("No results/legacy/fullft_results_FINAL_s*.csv files found.")
    raise SystemExit(1)

print(f"Merging {len(csvs)} seed files:")
for f in csvs:
    print(f"  {os.path.basename(f)}")

df = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)

# Summary: mean and std across seeds
summary = (
    df.groupby(['model', 'representation', 'train_size'])
    .agg(
        bleu_mean=('bleu',   'mean'), bleu_std=('bleu',   'std'),
        chrf_mean=('chrf',   'mean'), chrf_std=('chrf',   'std'),
        comet_mean=('comet', 'mean'), comet_std=('comet', 'std'),
        n_seeds=('seed', 'count'),
    )
    .reset_index()
)

out_all  = os.path.join(PROJECT_DIR, 'results/legacy/fullft_results_ALL.csv')
out_summ = os.path.join(PROJECT_DIR, 'results/legacy/fullft_results_summary.csv')
df.to_csv(out_all, index=False)
summary.to_csv(out_summ, index=False)
print(f"\nAll results:  {out_all}")
print(f"Summary:      {out_summ}")
print("\nSummary preview:")
print(summary.to_string(index=False))
