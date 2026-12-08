"""chuvash_analysis.py — Pre-registered readings of the Chuvash-letters experiment (notes/prereg_chuvash.md), written
before any result. Per model: corpus chrF++ and mean COMET-22 of every arm; paired bootstrap over sentences (1,000
resamples, seed 0, the same draws for every arm) on corpus chrF++ from per-sentence statistics; recovered share
(arm - mean) / (full - mean); reported only if full - mean > 0 with CI excluding 0.
Readings (both models required): (1) parts_help: parts - mean > 0, CI excludes 0; (2) usage_helps: usage10_mean - mean
> 0, CI excludes 0; (3) combine: usage10_parts > max(parts, usage10_mean) (points).
Writes results/chuvash/analysis.json. Usage: PYTHONPATH=src python src/chuvash_analysis.py"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / 'results' / 'chuvash'
MODELS = ['nllb-600M', 'nllb-3.3B']
ARMS = ['unk', 'strip', 'mean', 'parts', 'usage10_mean', 'usage10_parts', 'real10_mean', 'full']
B = 1000


def boot_scores(stats, idx, chrf):
    """Corpus chrF++ for each resample of sentence indices (rows of idx), from per-sentence statistics."""
    return np.array([chrf._compute_score_from_stats(list(stats[i].sum(0))).score for i in idx])


def readings(res):
    ok = lambda m, k: res[m]['diff'][k]['point'] > 0 and res[m]['diff'][k]['ci'][0] > 0
    return {'parts_help': all(ok(m, 'parts-mean') for m in res), 'usage_helps': all(ok(m, 'usage10_mean-mean') for m in res),
            'combine': all(res[m]['chrf']['usage10_parts'] > max(res[m]['chrf']['parts'], res[m]['chrf']['usage10_mean']) for m in res)}


def main():
    from sacrebleu.metrics import CHRF
    from chuvash_fix import flores
    chrf = CHRF(word_order=2); refs = flores('eng_Latn')
    idx = np.random.default_rng(0).integers(0, len(refs), size=(B, len(refs)))
    res = {}
    for m in MODELS:
        R = {a: json.load(open(D / m / f'{a}.json', encoding='utf-8')) for a in ARMS}
        st = {a: np.array(chrf._extract_corpus_statistics(R[a]['predictions'], [refs])) for a in ARMS}
        bs = {a: boot_scores(st[a], idx, chrf) for a in ARMS}
        pt = {a: R[a]['chrf'] for a in ARMS}
        ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        diff = {f'{a}-mean': {'point': pt[a] - pt['mean'], 'ci': ci(bs[a] - bs['mean'])} for a in ARMS if a != 'mean'}
        gate = diff['full-mean']['point'] > 0 and diff['full-mean']['ci'][0] > 0
        share = {a: {'point': (pt[a] - pt['mean']) / (pt['full'] - pt['mean']), 'ci': ci((bs[a] - bs['mean']) / (bs['full'] - bs['mean']))}
                 for a in ARMS if a not in ('mean', 'full')} if gate else None
        res[m] = {'chrf': pt, 'comet': {a: R[a]['comet'] for a in ARMS}, 'diff': diff, 'fix_works': gate, 'share': share}
        print(m, {a: round(v, 2) for a, v in pt.items()}, 'fix works' if gate else 'FIX DOES NOT WORK', flush=True)
    out = {'models': res} | readings(res)
    json.dump(out, open(D / 'analysis.json', 'w'), indent=1)
    print({k: v for k, v in out.items() if k != 'models'})


if __name__ == '__main__':
    main()
