"""usage_eval.py — Human evaluation of the zero-data reading result (plan: human_eval/usage_eval/ANALYSIS_PLAN.md).

Unit: one (cell, sentence) item from the information-matching experiment (NLLB-600M / NLLB-3.3B x pilot splits _s1/_s2).
Five systems per item: mean, gm_full_ctx_py (dictionary prior), def10_mean, synth10_mean (usage), full50 (every real pair).
Sampling is stratified: D = items where either judge's verdict differs between the five systems, A = all verdicts equal.
Each stratum is sampled without replacement and weighted by N_stratum / n_stratum. Identical output strings within an item
are shown once and their label is copied to every system that produced them.

  make  : PYTHONPATH=src python src/usage_eval.py make [--n_d 160 --n_a 40 --seed S]
          -> human_eval/usage_eval/items.csv (for annotators), key.csv (gitignored), sample.json
  dryrun: PYTHONPATH=src python src/usage_eval.py dryrun   (analysis with each judge's labels standing in for humans)
  score : PYTHONPATH=src python src/usage_eval.py score human_eval/usage_eval/annotator_*.csv -> results/usage_eval.json"""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'human_eval' / 'usage_eval'
SYSTEMS = ['mean', 'gm_full_ctx_py', 'def10_mean', 'synth10_mean', 'full50']
CELLS = [(m, sp) for m in ['nllb-600M', 'nllb-3.3B'] for sp in ['_s1', '_s2']]
JUDGES = {'qwen': '', 'gemma': '_gemma-2-27b-it'}
B = 4000


def load_cells(root=ROOT):
    """{(cell, idx): {'src', 'ref', 'hyp': {sys: str}, 'judge': {judge: {sys: 0/1}}, 'char'}}."""
    items = {}
    for m, sp in CELLS:
        cell = f'{m}{sp}'
        for j, jt in JUDGES.items():
            for line in open(root / 'results' / f'llm_word_judge_items_zsinfo{sp}_{m}{jt}.jsonl', encoding='utf-8'):
                d = json.loads(line)
                if d['system'] not in SYSTEMS:
                    continue
                it = items.setdefault((cell, d['idx']), {'src': d['src'], 'ref': d['ref'], 'hyp': {}, 'judge': defaultdict(dict),
                                                          'char': (re.findall(r'【(.)', d['src']) or ['?'])[0]})
                it['hyp'][d['system']] = d['hyp']
                it['judge'][j][d['system']] = int(d['p_yes'] > .5)
    return items


def stratum(it):
    return 'D' if any(len(set(it['judge'][j].values())) > 1 for j in JUDGES) else 'A'


def sample(items, n_d, n_a, seed):
    """Stratified sample of item keys and per-stratum weights N/n."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for k in sorted(items):
        by[stratum(items[k])].append(k)
    picked, weights = [], {}
    for s, n in [('D', n_d), ('A', n_a)]:
        chosen = rng.sample(by[s], min(n, len(by[s])))
        picked += chosen
        weights[s] = len(by[s]) / len(chosen)
    return picked, weights, {s: len(v) for s, v in by.items()}


def recovered(labels, weights, strata, cells, systems=('gm_full_ctx_py', 'def10_mean', 'synth10_mean')):
    """Weighted pooled recovered share per system: sum of weighted gains over mean / weighted full50 gain.
    labels: {key: {sys: value in [0, 1]}}; strata/cells: {key: stratum / cell}."""
    w = {k: weights[strata[k]] for k in labels}
    full = sum(w[k] * (labels[k]['full50'] - labels[k]['mean']) for k in labels)
    return {s: (sum(w[k] * (labels[k][s] - labels[k]['mean']) for k in labels) / full if full else float('nan')) for s in systems}


def cluster_ci(labels, weights, strata, chars, stat, rng, n=B):
    """Percentile CI of stat(resampled labels) resampling characters (the clustering unit) with replacement."""
    groups = defaultdict(list)
    for k in labels:
        groups[chars[k]].append(k)
    keys = list(groups)
    vals = []
    for _ in range(n):
        draw = [groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))]
        lab, st = {}, {}
        for t, g in enumerate(draw):
            for k in g:
                lab[(t, k)] = labels[k]; st[(t, k)] = strata[k]
        v = stat(lab, st)
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def analyze(labels, weights, strata, chars, seed=0):
    """Pre-registered quantities (ANALYSIS_PLAN.md): shares, usage - definition and usage - prior with clustered CIs."""
    rng = np.random.default_rng(seed)
    sh = recovered(labels, weights, strata, None)
    out = {'shares': sh}
    for name, a, b in [('usage_minus_definition', 'synth10_mean', 'def10_mean'), ('usage_minus_prior', 'synth10_mean', 'gm_full_ctx_py')]:
        f = lambda lab, st, a=a, b=b: (lambda r: r[a] - r[b])(recovered(lab, weights, st, None))
        out[name] = {'point': sh[a] - sh[b], 'ci': cluster_ci(labels, weights, strata, chars, f, rng)}
    out['ordering_holds'] = out['usage_minus_definition']['ci'][0] > 0 and sh['synth10_mean'] > sh['gm_full_ctx_py']
    return out


def make(a):
    items = load_cells()
    picked, weights, sizes = sample(items, a.n_d, a.n_a, a.seed)
    rng = random.Random(a.seed + 1)
    rng.shuffle(picked)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, key = [], []
    for n, k in enumerate(picked, 1):
        it = items[k]
        uniq = sorted(set(it['hyp'].values()))
        rng.shuffle(uniq)
        for t, h in enumerate(uniq, 1):
            rows.append({'item': n, 'output': t, 'source': it['src'], 'reference': it['ref'], 'translation': h, 'correct': ''})
            key.append({'item': n, 'output': t, 'cell': k[0], 'idx': k[1], 'stratum': stratum(it),
                        'systems': '|'.join(s for s in SYSTEMS if it['hyp'][s] == h)})
    for f, data in [('items.csv', rows), ('key.csv', key)]:
        with open(OUT / f, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    json.dump({'seed': a.seed, 'n_d': a.n_d, 'n_a': a.n_a, 'weights': weights, 'stratum_sizes': sizes, 'items': len(picked),
               'labels_per_annotator': len(rows)}, open(OUT / 'sample.json', 'w'), indent=1)
    print(f'{len(picked)} items, {len(rows)} outputs to label; strata {sizes}; weights {weights}')


def keyed(items, picked):
    return ({k: items[k]['char'] for k in picked}, {k: stratum(items[k]) for k in picked})


def dryrun(a):
    """The pre-registered analysis run on the sample with each judge's labels in place of human labels."""
    items = load_cells()
    meta = json.load(open(OUT / 'sample.json'))
    key = list(csv.DictReader(open(OUT / 'key.csv', encoding='utf-8')))
    picked = sorted({(r['cell'], int(r['idx'])) for r in key})
    chars, strata = keyed(items, picked)
    res = {}
    for j in JUDGES:
        labels = {k: dict(items[k]['judge'][j]) for k in picked}
        res[j] = analyze(labels, meta['weights'], strata, chars)
        print(j, json.dumps(res[j]), flush=True)
    json.dump(res, open(OUT / 'dryrun.json', 'w'), indent=1)


def score(a):
    """Human labels: mean of the annotators' yes(1)/no(0) per output, copied to every system that produced it."""
    items = load_cells()
    meta = json.load(open(OUT / 'sample.json'))
    key = {(r['item'], r['output']): r for r in csv.DictReader(open(OUT / 'key.csv', encoding='utf-8'))}
    votes = defaultdict(list)
    for f in a.files:
        for r in csv.DictReader(open(f, encoding='utf-8')):
            v = r['correct'].strip().lower()
            if v not in ('yes', 'no'):
                sys.exit(f'{f}: item {r["item"]} output {r["output"]}: label must be yes or no')
            votes[(r['item'], r['output'])].append(v == 'yes')
    labels = defaultdict(dict)
    for ko, vs in votes.items():
        k = key[ko]
        for s in k['systems'].split('|'):
            labels[(k['cell'], int(k['idx']))][s] = sum(vs) / len(vs)
    picked = sorted(labels)
    chars, strata = keyed(items, picked)
    res = {'human': analyze(dict(labels), meta['weights'], strata, chars), 'annotators': len(a.files)}
    for j in JUDGES:  # system-dependent judge error: mean (judge - human) per system, weighted
        w = {k: meta['weights'][strata[k]] for k in picked}
        res[f'{j}_error'] = {s: sum(w[k] * (items[k]['judge'][j][s] - labels[k][s]) for k in picked) / sum(w.values()) for s in SYSTEMS}
    json.dump(res, open(ROOT / 'results' / 'usage_eval.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make'); m.add_argument('--n_d', type=int, default=160); m.add_argument('--n_a', type=int, default=40); m.add_argument('--seed', type=int, required=True)
    sub.add_parser('dryrun')
    s = sub.add_parser('score'); s.add_argument('files', nargs='+')
    a = ap.parse_args()
    {'make': make, 'dryrun': dryrun, 'score': score}[a.cmd](a)
