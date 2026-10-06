"""
analyze_v8.py — Statistics for the corrected v8 grid (replaces run_pooled_bootstrap.py).

For every (split, model, train_size, rep) vs baseline at the same train_size:
  - COMET: per-sentence scores averaged over seeds, then paired bootstrap over sentences
    (B=10,000, two-sided percentile p; seeds are NOT treated as independent sentences).
  - Holm correction across all rep-vs-baseline comparisons (per metric).
  - Corpus BLEU / chrF / BP / hyp:ref length recomputed from saved predictions.
  - BLEU-artifact test: does corpus BLEU fall LESS than sentence BLEU (length compensation)?
Output: results/v8_stats.csv
"""
import glob
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import sacrebleu

B = 10_000
rng = np.random.default_rng(42)


def boot(d):
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    p = 2 * min((m >= 0).mean(), (m <= 0).mean())
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), max(min(p, 1.0), 1 / B)


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def main():
    runs = defaultdict(list)
    for f in glob.glob('results/predictions_v8/*_preds.json'):
        j = json.load(open(f))
        runs[(j['split'], j['model'], j['train_size'], j['rep'])].append(j)

    def agg(js):
        refs = js[0]['references']
        assert all(j['references'] == refs for j in js), 'reference misalignment'
        cb = [sacrebleu.corpus_bleu(j['predictions'], [refs]) for j in js]
        return dict(
            seeds=len(js),
            comet_sent=np.mean([j['comet_scores'] for j in js], axis=0),
            sbleu_sent=np.mean([j['sent_bleus'] for j in js], axis=0),
            comet=float(np.mean([np.mean(j['comet_scores']) for j in js])),
            comet_seed_sd=float(np.std([np.mean(j['comet_scores']) for j in js])),
            corpus_bleu=float(np.mean([c.score for c in cb])),
            sent_bleu=float(np.mean([np.mean(j['sent_bleus']) for j in js])),
            chrf=float(np.mean([sacrebleu.corpus_chrf(j['predictions'], [refs]).score for j in js])),
            bp=float(np.mean([c.bp for c in cb])),
            len_ratio=float(np.mean([c.sys_len / c.ref_len for c in cb])))

    A = {k: agg(v) for k, v in runs.items()}
    rows = []
    for (split, model, n, rep), a in sorted(A.items()):
        row = dict(split=split, model=model, train_size=n, rep=rep,
                   **{k: v for k, v in a.items() if not k.endswith('_sent')})
        base = A.get((split, model, n, 'baseline'))
        if rep != 'baseline' and base is not None:
            d = a['comet_sent'] - base['comet_sent']
            row['d_comet'] = float(d.mean())
            row['d_comet_lo'], row['d_comet_hi'], row['p_comet'] = boot(d)
            row['d_corpus_bleu'] = a['corpus_bleu'] - base['corpus_bleu']
            row['d_sent_bleu'] = a['sent_bleu'] - base['sent_bleu']
            # length-compensation signature: corpus BLEU falls less than sentence BLEU
            row['corpus_minus_sent_drop'] = row['d_corpus_bleu'] - row['d_sent_bleu']
            db = a['sbleu_sent'] - base['sbleu_sent']
            _, _, row['p_sent_bleu'] = boot(db)
        rows.append(row)
    df = pd.DataFrame(rows)
    # The 'unseen' (rare-character) set is dropped: corrupted rows, all in WMT19 train (notes/audit_2026-10-06.md B1).
    df = df[df.split == 'test'].reset_index(drop=True)
    m = df['p_comet'].notna()
    df.loc[m, 'p_comet_holm'] = holm(df.loc[m, 'p_comet'].values)
    df.loc[m, 'p_sent_bleu_holm'] = holm(df.loc[m, 'p_sent_bleu'].values)
    df.to_csv('results/v8_stats.csv', index=False)
    pd.set_option('display.width', 250)
    cols = ['split', 'model', 'train_size', 'rep', 'seeds', 'comet', 'd_comet', 'd_comet_lo', 'd_comet_hi',
            'p_comet_holm', 'corpus_bleu', 'd_corpus_bleu', 'd_sent_bleu', 'bp', 'len_ratio']
    print(df[[c for c in cols if c in df]].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
