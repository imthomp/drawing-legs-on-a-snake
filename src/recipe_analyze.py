"""recipe_analyze.py — Pre-registered readings of h and i (notes/prereg_recipe_baseline.md), written before any output.
h: the recipe row (synth10_prior, trained English->Chinese) in writing; e's measures (writing_trained.scores/breaks);
   h1 holds if it breaks generation in 0 of 4 cells (NLLB-600M / 3.3B x files _s1/_s2).
i: LLM rewriting of the source; confirmation cells (NLLB-600M / 3.3B x _s3/_s4), judge items
   results/llm_word_judge_items_zsrewrite<sp>_<m><judge>.jsonl. Pooled recovered share of rewrite and synth10_prior
   (sum of gains over sum of full50 gains) and the pooled contrast synth10_prior - rewrite (judged-correct points, mean
   over cells), 95% CIs from one shared character draw (recovered_ci.joint_resamples, B = 4,000).
   i1: contrast CI above 0 under both judges; i2: below 0 under both; otherwise neither.
Writes results/recipe_baseline.json. Usage: PYTHONPATH=src python src/recipe_analyze.py"""
import json
from pathlib import Path

import numpy as np

from recovered_ci import B, JUDGES, ci, joint_resamples, load_cell
from writing_trained import breaks, scores

ROOT = Path(__file__).resolve().parent.parent
WCELLS = [(m, sp) for m in ['nllb-600M', 'nllb-3.3B'] for sp in ['_s1', '_s2']]
RCELLS = [(m, sp) for m in ['nllb-600M', 'nllb-3.3B'] for sp in ['_s3', '_s4']]
SYSTEMS = ['mean', 'gm_full_ctx_py', 'full50', 'synth10_prior', 'rewrite']


def writing():
    from sacrebleu.metrics import CHRF
    out = {}
    for m, sp in WCELLS:
        H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
        zs = json.load(open(ROOT / 'results' / 'into_zh' / m / f'zs{sp}.json', encoding='utf-8'))
        refs = zs['zh_ref']; base = CHRF().corpus_score(zs['predictions']['zs'], [refs]).score
        cell = {'mean_chrf': base}
        for arm, f, key in [('synth10_prior', f'synth10_prior{sp}.json', 'synth'), ('synth10_mean', f'synth10_mean{sp}.json', 'synth'),
                            ('synth20_prior', f'synth{sp}.json', 'synth'), ('few50', f'few50{sp}.json', 'few50')]:
            p = ROOT / 'results' / 'into_zh' / m / f
            if not p.exists():
                continue
            d = json.load(open(p, encoding='utf-8')); assert d['zh_ref'] == refs
            hyps = d['predictions'][key] if key in d['predictions'] else next(iter(d['predictions'].values()))
            rec, pre, em = scores(hyps, refs, H)
            c = CHRF().corpus_score(hyps, [refs]).score
            cell[arm] = {'recall': rec, 'precision': pre, 'emissions': em, 'chrf': c, 'chrf_drop': base - c, 'breaks': breaks(pre, base - c)}
        out[f'{m}{sp}'] = cell
    return out


def pooled(cells, rng):
    """Point estimates and joint-bootstrap CIs for shares and the synth10_prior - rewrite contrast. cells: [(ok, clusters)]."""
    pt = {s: [ok[s].mean() for ok, _ in cells] for s in SYSTEMS}
    full = sum(f - m for f, m in zip(pt['full50'], pt['mean']))
    sh = {v: sum(x - m for x, m in zip(pt[v], pt['mean'])) / full for v in ['rewrite', 'synth10_prior', 'gm_full_ctx_py']}
    rs = joint_resamples(cells, SYSTEMS, B, rng)
    fb = sum(r['full50'] - r['mean'] for r in rs)
    out = {f'share_{v}': {'point': float(sh[v]), 'ci': ci(sum(r[v] - r['mean'] for r in rs) / fb)} for v in sh}
    d_pt = float(np.mean([a - b for a, b in zip(pt['synth10_prior'], pt['rewrite'])]))
    out['synth10_prior-rewrite'] = {'point': d_pt, 'ci': ci(sum(r['synth10_prior'] - r['rewrite'] for r in rs) / len(cells))}
    out['rates'] = {s: [float(x) for x in pt[s]] for s in SYSTEMS}
    return out


def reading():
    return {j: pooled([load_cell(ROOT / 'results' / f'llm_word_judge_items_zsrewrite{sp}_{m}{jt}.jsonl') for m, sp in RCELLS],
                      np.random.default_rng(0)) for j, jt in JUDGES.items()}


def readings(W, R):
    cis = [R[j]['synth10_prior-rewrite']['ci'] for j in R]
    return {'h1_recipe_safe_to_generate': all(not W[c]['synth10_prior']['breaks'] for c in W) and len(W) == 4,
            'i1_recipe_beats_rewrite': all(lo > 0 for lo, _ in cis),
            'i2_rewrite_beats_recipe': all(hi < 0 for _, hi in cis)}


def main():
    W, R = writing(), reading()
    st = {f'{m}{sp}': {k: v for k, v in json.load(open(ROOT / 'results' / 'rewrite' / f'{m}{sp}.json', encoding='utf-8')).items()
                       if k in ('fallback', 'changed')} | {'n': len(json.load(open(ROOT / 'results' / 'rewrite' / f'{m}{sp}.json'))['original'])}
          for m, sp in RCELLS}
    out = {'writing': W, 'reading': R, 'rewrite_stats': st} | readings(W, R)
    json.dump(out, open(ROOT / 'results' / 'recipe_baseline.json', 'w'), indent=1, default=lambda o: o.item())
    for c, v in W.items():
        print(c, {a: (round(x['recall'], 3), x['precision'] and round(x['precision'], 3), round(x['chrf_drop'], 2), x['breaks']) for a, x in v.items() if a != 'mean_chrf'})
    for j, r in R.items():
        print(j, {k: (round(v['point'], 3), [round(x, 3) for x in v['ci']]) for k, v in r.items() if k != 'rates'})
    print(st)
    print({k: out[k] for k in ('h1_recipe_safe_to_generate', 'i1_recipe_beats_rewrite', 'i2_rewrite_beats_recipe')})


if __name__ == '__main__':
    main()
