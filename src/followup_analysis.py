"""followup_analysis.py — Pre-registered readings of follow-up experiments a-c (notes/prereg_followup_experiments.md).
Inputs: results/llm_word_judge_items_zsfollow<sp>_<model><judge>.jsonl (one judge run per cell over every compared arm).
  - audit: re-judged arms must reproduce their stored verdicts (zsinfo / zsteach judge files) exactly
  - pooled recovered shares (sum of gains / sum of full50 gains over the 4 pilot cells), character-clustered 95% CIs
  - a: synth10 vs defsent10 (and defsent10 vs def10);  b: gsynth10 vs def10 (and vs synth10);
    c: synthlate10_prior vs synth10_prior with the g/2 rule, g = synth10_prior - synth20_prior
  - descriptive: the same contrasts on sentences whose marked characters have pairs in every compared arm
Writes results/followup_abc.json. Usage: PYTHONPATH=src python src/followup_analysis.py"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import coverage_matched as CM
from cluster_sensitivity import pooled_ci
from recovered_ci import JUDGES

ROOT = Path(__file__).resolve().parent.parent
MODELS, SPLITS = ['nllb-600M', 'nllb-3.3B'], ['_s1', '_s2']
VARIANTS = ['gm_full_ctx_py', 'synth10_mean', 'def10_mean', 'defsent10_mean', 'gsynth10_mean', 'synth10_prior',
            'synth20_prior', 'synthlate10_prior']
CONTRASTS = [('synth10_mean', 'defsent10_mean'), ('defsent10_mean', 'def10_mean'), ('gsynth10_mean', 'def10_mean'),
             ('gsynth10_mean', 'synth10_mean'), ('synth10_prior', 'synthlate10_prior'), ('synth10_prior', 'synth20_prior')]
STORED = {'zsinfo': ['mean', 'gm_full_ctx_py', 'full50', 'synth10_mean', 'def10_mean'], 'zsteach': ['synth10_prior', 'synth20_prior']}
# arm -> (pairs file, first rank, n) for the coverage-matched subset
SOURCES = {'synth10_mean': ('llm_teacher_pairs.jsonl', 0, 10), 'def10_mean': ('definition_pairs.jsonl', 0, 10),
           'defsent10_mean': ('llm_teacher_defsent_pairs.jsonl', 0, 10), 'gsynth10_mean': ('llm_teacher_gemma_pairs.jsonl', 0, 10),
           'synthlate10_prior': ('llm_teacher_pairs.jsonl', 10, 10)}


def items(path):
    by = defaultdict(dict)
    for line in open(path, encoding='utf-8'):
        it = json.loads(line)
        by[it['system']][it['idx']] = it['p_yes']
    return by


def points(cells, variants):
    g, f = defaultdict(float), 0.0
    for ok, _ in cells:
        f += ok['full50'].mean() - ok['mean'].mean()
        for v in variants:
            g[v] += ok[v].mean() - ok['mean'].mean()
    return {v: g[v] / f for v in variants}


def covered(arms):
    sets = []
    for a in arms:
        f, lo, n = SOURCES[a]
        sets.append({r['char'] for r in map(json.loads, open(ROOT / 'data' / f, encoding='utf-8')) if lo <= r['rank'] < lo + n})
    return set.intersection(*sets)


def main():
    out, audit = {'judges': {}}, []
    cov = {'a': covered(['synth10_mean', 'defsent10_mean', 'def10_mean']), 'b': covered(['gsynth10_mean', 'def10_mean', 'synth10_mean']),
           'c': covered(['synth10_mean', 'synthlate10_prior'])}
    for j, jt in JUDGES.items():
        cells, matched = [], defaultdict(list)
        for m in MODELS:
            for sp in SPLITS:
                p = ROOT / 'results' / f'llm_word_judge_items_zsfollow{sp}_{m}{jt}.jsonl'
                new = items(p)
                for tag, systems in STORED.items():
                    old = items(ROOT / 'results' / f'llm_word_judge_items_{tag}{sp}_{m}{jt}.jsonl')
                    for s in systems:
                        same = all((new[s][i] > .5) == (old[s][i] > .5) for i in old[s]) and set(new[s]) == set(old[s])
                        dp = max(abs(new[s][i] - old[s][i]) for i in old[s])
                        audit.append(dict(cell=f'{m}{sp}', judge=j, system=s, verdicts_equal=same, max_abs_dp=dp))
                ok, cl, mk = CM.load_items(p)
                cells.append((ok, cl))
                for k, cs in cov.items():
                    keep = np.array([bool(x) and all(c in cs for c in x) for x in mk])
                    matched[k].append(({s: a[keep] for s, a in ok.items()}, [c for c, kk in zip(cl, keep) if kk]))
        res = {'point': points(cells, VARIANTS), 'ci': pooled_ci(cells, VARIANTS, CONTRASTS, np.random.default_rng(0))}
        res['point'] |= {f'{a}-{b}': res['point'][a] - res['point'][b] for a, b in CONTRASTS}
        res['matched'] = {k: {'point': (pt := points(c, VARIANTS)) | {f'{a}-{b}': pt[a] - pt[b] for a, b in CONTRASTS},
                              'ci': pooled_ci(c, VARIANTS, CONTRASTS, np.random.default_rng(0)),
                              'sentences': sum(len(x[1]) for x in c)} for k, c in matched.items()}
        res['sentences'] = sum(len(c[1]) for c in cells)
        P = res['point']
        g = P['synth10_prior-synth20_prior']
        res['c_rule'] = {'g': g, 'drop_late': P['synth10_prior-synthlate10_prior'],
                         'later_examples_worse': P['synth10_prior-synthlate10_prior'] >= g / 2}
        out['judges'][j] = res
    J = out['judges']
    out['a_usage_beats_defsent_both'] = all(J[j]['point']['synth10_mean-defsent10_mean'] > 0 for j in J)
    out['a_defsent_at_least_usage_both'] = all(J[j]['point']['synth10_mean-defsent10_mean'] <= 0 for j in J)
    out['b_second_teacher_beats_def_both'] = all(J[j]['point']['gsynth10_mean-def10_mean'] > 0 for j in J)
    cr = [J[j]['c_rule']['later_examples_worse'] for j in J]
    out['c_reading'] = 'later examples worse' if all(cr) else ('quantity' if not any(cr) else 'mixed')
    out['coverage_chars'] = {k: len(v) for k, v in cov.items()}
    out['audit'] = {'rows': audit, 'all_verdicts_equal': all(r['verdicts_equal'] for r in audit)}
    json.dump(out, open(ROOT / 'results' / 'followup_abc.json', 'w'), indent=1, default=lambda o: o.item())
    for j in J:
        print(j, {k: round(v, 3) for k, v in J[j]['point'].items()})
    print({k: v for k, v in out.items() if k not in ('judges', 'audit')}, 'audit ok:', out['audit']['all_verdicts_equal'])


if __name__ == '__main__':
    main()
