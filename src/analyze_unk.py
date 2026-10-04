"""
analyze_unk.py — Paired bootstrap statistics for all unknown-character experiments and Zh→Ja v2.

Outputs:
  results/unk_stats.csv   — each condition vs its <unk> baseline (+ selected init-vs-init contrasts)
  results/zhja_v2_stats.csv — Zh→Ja NLLB reps vs baseline (seed-averaged, per train size)
Missing result files are skipped (re-run when pending jobs finish).
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
B = 10_000


def boot(d, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    p = 2 * min((m >= 0).mean(), (m <= 0).mean())
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), max(min(p, 1.0), 1 / B)


def load(path):
    return np.array(json.load(open(path))['comet_scores']) if Path(path).exists() else None


def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(run, 1.0)
    return adj


def unk_rows():
    rows = []
    R = ROOT / 'results'

    def add(exp, model, cond, ref, ev, x, u):
        if x is None or u is None:
            return
        d, lo, hi, p = boot(x - u)
        rows.append(dict(experiment=exp, model=model, condition=cond, reference=ref, eval=ev, n=len(x),
                         comet=float(x.mean()), ref_comet=float(u.mean()), delta=d, lo=lo, hi=hi, p=p))

    # zero-shot inits (affected sentences only)
    for m in ['nllb-600M', 'opus-mt']:
        for split in ['newstest', 'unseen']:
            f = R / 'unk_init' / f'{m}_unk_{split}.json'
            if not f.exists():
                continue
            mask = np.array(json.load(open(f))['affected'])
            u = load(f)[mask]
            for s in ['mean_cjk', 'components', 'comp_nbrs', 'phonetic', 'variant', 'comp_phon']:
                x = load(R / 'unk_init' / f'{m}_{s}_{split}.json')
                add('zeroshot_init', m, s, 'unk', f'{split}_affected', None if x is None else x[mask], u)
    # trained embeddings (final step of each run) vs untrained <unk>
    for exp, d_, m, base_dir in [('trained_k10', 'unk_train', 'nllb-600M', 'unk_train'),
                                 ('trained_k50', 'unk_train_k50', 'nllb-600M', 'unk_train'),
                                 ('trained_k50', 'unk_train_opus', 'opus-mt', 'unk_train_opus')]:
        for ev in ['newstest_affected', 'unseen_affected', 'newstest_all']:
            u = load(R / base_dir / f'unk_{ev}_step0.json')
            for cond in ['random', 'mean_cjk', 'comp_nbrs', 'comp_phon', 'lora_unk', 'lora_mean_cjk']:
                fs = sorted(glob.glob(str(R / d_ / f'{cond}_{ev}_step*.json')),
                            key=lambda f: int(re.search(r'step(\d+)', f).group(1)))
                if fs:
                    add(exp, m, cond, 'unk', ev, load(fs[-1]), u)
                    if cond in ('comp_nbrs', 'comp_phon', 'lora_mean_cjk', 'mean_cjk'):
                        refs = {'lora_mean_cjk': ['lora_unk', 'mean_cjk'], 'mean_cjk': ['lora_unk']}.get(cond, ['random', 'mean_cjk'])
                        for ref in refs:
                            gs = sorted(glob.glob(str(R / d_ / f'{ref}_{ev}_step*.json')),
                                        key=lambda f: int(re.search(r'step(\d+)', f).group(1)))
                            if gs:
                                add(exp, m, cond, ref, ev, load(fs[-1]), load(gs[-1]))
    df = pd.DataFrame(rows)
    df.to_csv(R / 'unk_stats.csv', index=False)
    return df


def zhja_rows():
    R = defaultdict(list)
    for f in glob.glob(str(ROOT / 'results' / 'predictions_zhja_v2' / '*.json')):
        k = re.sub(r'_s\d+_preds\.json$', '', Path(f).name)
        R[k].append(np.array(json.load(open(f))['comet_scores']))
    rows = []
    for n in [50, 250, 500]:
        b = R.get(f'nllb-600M_baseline_{n}')
        if not b:
            continue
        bm = np.mean(b, 0)
        for rep in ['morphemes', 'sentencepiece', 'radicals']:
            x = R.get(f'nllb-600M_{rep}_{n}')
            if x:
                d, lo, hi, p = boot(np.mean(x, 0) - bm)
                rows.append(dict(model='nllb-600M', train_size=n, rep=rep, seeds=len(x), base_comet=float(bm.mean()),
                                 delta=d, lo=lo, hi=hi, p=p))
    df = pd.DataFrame(rows)
    if len(df):
        df['p_holm'] = holm(df['p'].values)
    df.to_csv(ROOT / 'results' / 'zhja_v2_stats.csv', index=False)
    return df


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    print(unk_rows().round(4).to_string(index=False))
    print(zhja_rows().round(4).to_string(index=False))
