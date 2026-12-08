"""coverage_matched.py — Robustness check for the information-matching experiment (notes/prereg_review_experiments.md,
addendum; descriptive, not pre-registered). The three arms (synth10_mean, nodict10_mean, def10_mean) cover different
held-out characters. Pooled recovered shares and the pre-stated contrasts are recomputed (1) on all judged sentences and
(2) on the sentences whose marked held-out characters all have >= 1 training pair (rank < 10) in every arm, with
character-clustered 95% CIs (src/recovered_ci.joint_resamples; one character draw shared by all cells, 4,000 resamples, seed 0).
Writes results/coverage_matched.json. Usage: PYTHONPATH=src python src/coverage_matched.py"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from recovered_ci import B, JUDGES, ci, joint_resamples

ROOT = Path(__file__).resolve().parent.parent
MODELS, SPLITS = ['nllb-600M', 'nllb-3.3B'], ['_s1', '_s2']
SOURCES = {'synth': 'llm_teacher_pairs.jsonl', 'nodict': 'llm_teacher_nodict_pairs.jsonl', 'def': 'definition_pairs.jsonl'}
VARIANTS = ['gm_full_ctx_py', 'synth10_mean', 'nodict10_mean', 'def10_mean']
CONTRASTS = [('synth10_mean', 'nodict10_mean'), ('def10_mean', 'synth10_mean'), ('def10_mean', 'gm_full_ctx_py')]


def covered_chars(rows_by_arm, n=10):
    """Characters with at least one pair of rank < n in every arm."""
    sets = [{r['char'] for r in rows if r['rank'] < n} for rows in rows_by_arm.values()]
    return set.intersection(*sets)


def marked(src):
    """The held-out characters marked 【x】 in a judged source sentence."""
    return re.findall(r'【(.)】', src)


def load_items(path):
    """({system: 0/1 array}, first marked character per sentence, all marked characters per sentence), by idx."""
    by = defaultdict(dict)
    for line in open(path, encoding='utf-8'):
        it = json.loads(line)
        by[it['idx']][it['system']] = float(it['p_yes'] > .5)
        by[it['idx']]['_m'] = marked(it['src'])
    idx = sorted(by)
    systems = [s for s in by[idx[0]] if s != '_m']
    return ({s: np.array([by[i][s] for i in idx]) for s in systems},
            [(by[i]['_m'] or ['?'])[0] for i in idx], [by[i]['_m'] for i in idx])


def pooled(cells, rng):
    """Point estimates and clustered CIs of pooled shares and contrasts over the given cells [(ok, clusters)]."""
    g_pt, f_pt = defaultdict(float), 0.0
    g_bs, f_bs = defaultdict(lambda: np.zeros(B)), np.zeros(B)
    systems = ['mean', 'full50', *VARIANTS]
    for (ok, cl), r in zip(cells, joint_resamples(cells, systems, B, rng)):
        f_pt += ok['full50'].mean() - ok['mean'].mean(); f_bs = f_bs + r['full50'] - r['mean']
        for v in VARIANTS:
            g_pt[v] += ok[v].mean() - ok['mean'].mean(); g_bs[v] = g_bs[v] + r[v] - r['mean']
    sh = {v: dict(point=g_pt[v] / f_pt, ci=ci(g_bs[v] / f_bs)) for v in VARIANTS}
    con = {f'{a}-{b}': dict(point=(g_pt[a] - g_pt[b]) / f_pt, ci=ci((g_bs[a] - g_bs[b]) / f_bs)) for a, b in CONTRASTS}
    return {'shares': sh, 'contrasts': con}


def main():
    rows = {a: [json.loads(line) for line in open(ROOT / 'data' / f, encoding='utf-8')] for a, f in SOURCES.items()}
    cov = covered_chars(rows)
    out = {}
    for j, jt in JUDGES.items():
        full_cells, matched_cells, counts = [], [], {}
        for m in MODELS:
            for sp in SPLITS:
                ok, cl, mk = load_items(ROOT / 'results' / f'llm_word_judge_items_zsinfo{sp}_{m}{jt}.jsonl')
                keep = np.array([bool(x) and all(c in cov for c in x) for x in mk])
                full_cells.append((ok, cl))
                matched_cells.append(({s: a[keep] for s, a in ok.items()}, [c for c, k in zip(cl, keep) if k]))
                counts[f'{m}{sp}'] = dict(sentences=len(keep), matched=int(keep.sum()))
        out[j] = {'all': pooled(full_cells, np.random.default_rng(0)),
                  'matched': pooled(matched_cells, np.random.default_rng(0)), 'counts': counts}
        print(j, json.dumps({k: out[j][k] for k in ('all', 'matched')}, indent=1), flush=True)
    out['covered_chars'] = len(cov)
    json.dump(out, open(ROOT / 'results' / 'coverage_matched.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
