"""into_zh_analyze.py — Results of the into-Chinese experiment (src/train_into_zh.py; design in notes/prereg_cantonese.md).
Per model:
  all affected sentences (untouched, full): recall/precision of the characters NLLB cannot read (into_zh.char_scores) and chrF
  held-out sentences of splits _s1/_s2 (untouched, mean = zs, every swapped initialization, synth, few50): recall/precision of the held-out characters,
    chrF, the recovered share of held-out recall (variant - mean) / (few50 - mean), and a sentence-bootstrap 95% CI of
    each variant's recall difference from mean (ratio of sums, 2,000 resamples)
Writes results/into_zh_summary.json. Usage: PYTHONPATH=src python src/into_zh_analyze.py"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from into_zh import char_scores

ROOT = Path(__file__).resolve().parent.parent
MODELS = ['nllb-600M', 'nllb-3.3B']


def per_sentence_counts(hyps, refs, chars):
    """Arrays (matched, reference occurrences) per sentence, for ratio-of-sums bootstraps."""
    m, r = [], []
    for h, ref in zip(hyps, refs):
        rc = Counter(c for c in ref if c in chars); hc = Counter(c for c in h if c in chars)
        m.append(sum(min(n, hc[c]) for c, n in rc.items())); r.append(sum(rc.values()))
    return np.array(m, float), np.array(r, float)


def recall_diff_ci(hyp_a, hyp_b, refs, chars, B=2000, seed=0):
    """Recall(a) - recall(b) on the same sentences, with a sentence-bootstrap 95% CI."""
    ma, r = per_sentence_counts(hyp_a, refs, chars); mb, _ = per_sentence_counts(hyp_b, refs, chars)
    if r.sum() == 0:
        return None
    idx = np.random.default_rng(seed).integers(0, len(r), (B, len(r)))
    d = (ma[idx].sum(1) - mb[idx].sum(1)) / np.maximum(r[idx].sum(1), 1)
    return dict(diff=float((ma.sum() - mb.sum()) / r.sum()), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])


def subset(untouched, en):
    """Untouched predictions for the sentences in `en` (matched by English source, in `en` order)."""
    pos = {s: k for k, s in enumerate(untouched['en'])}
    return [untouched['predictions']['untouched'][pos[s]] for s in en]


def chrf(hyps, refs):
    from sacrebleu.metrics import CHRF
    return float(CHRF().corpus_score(hyps, [refs]).score)


def main():
    from transformers import AutoTokenizer

    import unk_embedding_init as U
    out = {}
    for m in MODELS:
        d = ROOT / 'results' / 'into_zh' / m
        load = lambda n: json.load(open(d / f'{n}.json', encoding='utf-8')) if (d / f'{n}.json').exists() else None
        tok = AutoTokenizer.from_pretrained(U.MODELS[m]['id'], **U.MODELS[m]['tok_kw'])
        unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
        res = {}
        un, full = load('untouched'), load('full')
        if un:
            res['all_affected'] = {'n': len(un['en']), 'untouched': char_scores(un['predictions']['untouched'], un['zh_ref'], unknown) | {'chrf': chrf(un['predictions']['untouched'], un['zh_ref'])}}
            if full:
                assert full['en'] == un['en']
                p = full['predictions']['full']
                res['all_affected']['full'] = char_scores(p, full['zh_ref'], unknown) | {'chrf': chrf(p, full['zh_ref'])}
        for sp in ['_s1', '_s2']:
            zs, syn, few = load(f'zs{sp}'), load(f'synth{sp}'), load(f'few50{sp}')
            if not (zs and un):
                continue
            H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
            refs, en = zs['zh_ref'], zs['en']
            cond = {'untouched': subset(un, en), 'mean': zs['predictions']['zs']}
            cond.update({k: v for k, v in zs['predictions'].items() if k != 'zs'})
            for name, f, key in [('synth', syn, 'synth'), ('few50', few, 'few50')]:
                if f:
                    assert f['en'] == en
                    cond[name] = f['predictions'][key]
            ho = {'n': len(en)}
            for k, p in cond.items():
                ho[k] = char_scores(p, refs, H) | {'chrf': chrf(p, refs)}
            if 'few50' in ho and ho['few50']['recall'] is not None:
                den = ho['few50']['recall'] - ho['mean']['recall']
                ho['recovered_share'] = {k: ((ho[k]['recall'] - ho['mean']['recall']) / den if den else None) for k in cond if k not in ('untouched', 'mean', 'few50')}
            ho['vs_mean'] = {k: recall_diff_ci(cond[k], cond['mean'], refs, H) for k in cond if k not in ('untouched', 'mean')}
            res[f'heldout{sp}'] = ho
        out[m] = res
        print(m, json.dumps(res, indent=1)[:2500], flush=True)
    json.dump(out, open(ROOT / 'results' / 'into_zh_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
