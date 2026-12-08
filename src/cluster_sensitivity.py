"""cluster_sensitivity.py — Sensitivity of the clustered CIs to the clustering unit (panel item; descriptive). The paper
assigns each judged sentence to its first marked held-out character. Sentences with several held-out characters then
tie characters together, so here every sentence is assigned to its connected component instead: characters that ever
share a sentence are merged (union-find), and components are resampled with replacement. Recomputes, both ways, the
pooled recovered-share CIs of the teacher runs (src/recovered_ci.py: pilot, confirmation, all 8 cells) and the
information-matching contrasts (src/coverage_matched.py, all sentences). Same resampling (one shared draw per cell,
4,000 resamples, seed 0). Writes results/cluster_sensitivity.json. Usage: PYTHONPATH=src python src/cluster_sensitivity.py"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import coverage_matched as CM
from recovered_ci import B, JUDGES, cell_resamples, ci

ROOT = Path(__file__).resolve().parent.parent
MODELS = ['nllb-600M', 'nllb-3.3B']
RUNS = {'pilot': ['_s1', '_s2'], 'confirmation': ['_s3', '_s4'], 'all8': ['_s1', '_s2', '_s3', '_s4']}


def components(marked_lists):
    """Cluster label per sentence: the union-find root of its marked characters ('?' if none)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for mk in marked_lists:
        for c in mk[1:]:
            ra, rb = find(mk[0]), find(c)
            if ra != rb:
                parent[rb] = ra
    return [find(mk[0]) if mk else '?' for mk in marked_lists]


def pooled_ci(cells, variants, contrasts, rng):
    """Pooled share CIs per variant and contrast CIs over cells [(ok, cluster labels)]."""
    g, f = defaultdict(lambda: np.zeros(B)), np.zeros(B)
    systems = ['mean', 'full50', *variants]
    for ok, cl in cells:
        r = cell_resamples(ok, cl, systems, B, rng)
        f = f + r['full50'] - r['mean']
        for v in variants:
            g[v] = g[v] + r[v] - r['mean']
    out = {v: ci(g[v] / f) for v in variants}
    out |= {f'{a}-{b}': ci((g[a] - g[b]) / f) for a, b in contrasts}
    return out


def summary(labels):
    c = Counter(labels)
    return {'clusters': len(c), 'largest': max(c.values())}


def main():
    out = {}
    for j, jt in JUDGES.items():
        for run, splits in RUNS.items():
            first, comp, sizes = [], [], {}
            for m in MODELS:
                for sp in splits:
                    ok, cl, mk = CM.load_items(ROOT / 'results' / f'llm_word_judge_items_zsteach{sp}_{m}{jt}.jsonl')
                    cc = components(mk)
                    first.append((ok, cl)); comp.append((ok, cc))
                    sizes[f'{m}{sp}'] = {'first': summary(cl), 'component': summary(cc), 'sentences': len(mk), 'multi': sum(len(x) > 1 for x in mk)}
            variants = sorted(set.intersection(*[set(ok) for ok, _ in first]) - {'mean', 'full50'})
            out[f'teacher|{run}|{j}'] = {'first': pooled_ci(first, variants, [], np.random.default_rng(0)),
                                         'component': pooled_ci(comp, variants, [], np.random.default_rng(0)), 'sizes': sizes}
        first, comp, sizes = [], [], {}
        for m in MODELS:
            for sp in ['_s1', '_s2']:
                ok, cl, mk = CM.load_items(ROOT / 'results' / f'llm_word_judge_items_zsinfo{sp}_{m}{jt}.jsonl')
                cc = components(mk)
                first.append((ok, cl)); comp.append((ok, cc))
                sizes[f'{m}{sp}'] = {'first': summary(cl), 'component': summary(cc), 'sentences': len(mk), 'multi': sum(len(x) > 1 for x in mk)}
        out[f'info|pilot|{j}'] = {'first': pooled_ci(first, CM.VARIANTS, CM.CONTRASTS, np.random.default_rng(0)),
                                  'component': pooled_ci(comp, CM.VARIANTS, CM.CONTRASTS, np.random.default_rng(0)), 'sizes': sizes}
    for k, v in out.items():
        print(k, {s: (np.round(v['first'][s], 3).tolist(), np.round(v['component'][s], 3).tolist()) for s in v['first']}, flush=True)
    json.dump(out, open(ROOT / 'results' / 'cluster_sensitivity.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
