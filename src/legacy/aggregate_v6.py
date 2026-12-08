"""
aggregate_v6.py — Aggregate v6 constructive intervention results.

Key question: do gloss_train, domain_sp, or selective_oov improve on baseline?

Usage:
    python src/legacy/aggregate_v6.py
"""
import glob
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

REP_ORDER  = ['baseline', 'gloss_train', 'domain_sp', 'selective_oov']
REP_LABELS = {
    'baseline':      'Baseline (raw chars)',
    'gloss_train':   'Gloss augmentation (train+eval)',
    'domain_sp':     'Domain SentencePiece (vocab=2k)',
    'selective_oov': 'Selective OOV decomposition',
}


def main():
    files = sorted(glob.glob(str(PROJECT_DIR / 'results/legacy/v6_results_FINAL_s*.csv')))
    if not files:
        print("No results/legacy/v6_results_FINAL_s*.csv found — job may not be done yet.")
        sys.exit(1)

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df['comet'] = pd.to_numeric(df['comet'], errors='coerce')
    n_seeds = df['seed'].nunique()
    print(f"Loaded {len(files)} seed files ({n_seeds} seeds) → {len(df)} rows\n")
    df.to_csv(PROJECT_DIR / 'results/legacy/v6_results_ALL.csv', index=False)

    summ = (
        df.groupby(['model', 'representation', 'train_size'])
        .agg(
            n_seeds=('seed', 'nunique'),
            bleu_mean=('bleu', 'mean'), bleu_sd=('bleu', 'std'),
            chrf_mean=('chrf', 'mean'), chrf_sd=('chrf', 'std'),
            comet_mean=('comet', 'mean'), comet_sd=('comet', 'std'),
        )
        .round(4)
    )
    summ.to_csv(PROJECT_DIR / 'results/legacy/v6_results_summary.csv')
    print(summ.to_string())

    # Mean over all train sizes (headline comparison)
    print('\n' + '=' * 80)
    print('CONSTRUCTIVE INTERVENTIONS — mean COMET over all train sizes')
    print('=' * 80)
    overall = df.groupby(['model', 'representation']).agg(
        bleu=('bleu', 'mean'), chrf=('chrf', 'mean'), comet=('comet', 'mean')
    ).round(4)

    for model in ['nllb-600M', 'opus-mt']:
        print(f'\n  {model}')
        print(f"  {'Representation':40s}  {'BLEU':>7}  {'chrF':>7}  {'COMET':>7}")
        print('  ' + '-' * 60)
        for rep in REP_ORDER:
            try:
                row   = overall.loc[(model, rep)]
                label = REP_LABELS.get(rep, rep)
                print(f"  {label:40s}  {row['bleu']:>7.2f}  {row['chrf']:>7.2f}  {row['comet']:>7.4f}")
            except KeyError:
                pass

    # Delta vs baseline
    print('\n' + '=' * 80)
    print('DELTA vs. BASELINE (positive = improvement)')
    print('=' * 80)
    for model in ['nllb-600M', 'opus-mt']:
        print(f'\n  {model}')
        try:
            base = overall.loc[(model, 'baseline')]
        except KeyError:
            continue
        for rep in ['gloss_train', 'domain_sp', 'selective_oov']:
            try:
                row   = overall.loc[(model, rep)]
                label = REP_LABELS.get(rep, rep)
                sign_comet = '+' if row['comet'] >= base['comet'] else ''  # noqa: F841
                print(f"  {label:40s}  "
                      f"ΔBLEU={row['bleu']-base['bleu']:+.2f}  "
                      f"ΔchrF={row['chrf']-base['chrf']:+.2f}  "
                      f"ΔCOMET={row['comet']-base['comet']:+.4f}")
            except KeyError:
                pass

    print("\n✓ Saved results/legacy/v6_results_ALL.csv and results/legacy/v6_results_summary.csv")


if __name__ == '__main__':
    main()
