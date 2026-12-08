"""followup_a2.py — Pre-registered reading of follow-up a2 (notes/prereg_followup_experiments.md, section a2):
definitional sentences without pinyin. Inputs: results/llm_word_judge_items_zsfollow2<sp>_<model><judge>.jsonl.
Audit: re-judged arms reproduce their stored verdicts (zsinfo, zsfollow). Pooled shares and contrasts with
character-clustered CIs as in src/followup_analysis.py; reading: synth10_mean > defsentnp10_mean under both judges.
Writes results/followup_a2.json. Usage: PYTHONPATH=src python src/followup_a2.py"""
import json
from pathlib import Path

import numpy as np

import coverage_matched as CM
from cluster_sensitivity import pooled_ci
from followup_analysis import items, points
from recovered_ci import JUDGES

ROOT = Path(__file__).resolve().parent.parent
MODELS, SPLITS = ['nllb-600M', 'nllb-3.3B'], ['_s1', '_s2']
VARIANTS = ['gm_full_ctx_py', 'synth10_mean', 'def10_mean', 'defsent10_mean', 'defsentnp10_mean']
CONTRASTS = [('synth10_mean', 'defsentnp10_mean'), ('defsentnp10_mean', 'def10_mean'), ('defsentnp10_mean', 'defsent10_mean')]
STORED = {'zsinfo': ['mean', 'gm_full_ctx_py', 'full50', 'synth10_mean', 'def10_mean'], 'zsfollow': ['defsent10_mean']}


def main():
    out, audit = {'judges': {}}, []
    for j, jt in JUDGES.items():
        cells = []
        for m in MODELS:
            for sp in SPLITS:
                p = ROOT / 'results' / f'llm_word_judge_items_zsfollow2{sp}_{m}{jt}.jsonl'
                new = items(p)
                for tag, systems in STORED.items():
                    old = items(ROOT / 'results' / f'llm_word_judge_items_{tag}{sp}_{m}{jt}.jsonl')
                    for s in systems:
                        audit.append(set(new[s]) == set(old[s]) and all((new[s][i] > .5) == (old[s][i] > .5) for i in old[s]))
                ok, cl, _ = CM.load_items(p)
                cells.append((ok, cl))
        pt = points(cells, VARIANTS)
        pt |= {f'{a}-{b}': pt[a] - pt[b] for a, b in CONTRASTS}
        out['judges'][j] = {'point': pt, 'ci': pooled_ci(cells, VARIANTS, CONTRASTS, np.random.default_rng(0))}
    J = out['judges']
    out['usage_beats_defsentnp_both'] = all(J[j]['point']['synth10_mean-defsentnp10_mean'] > 0 for j in J)
    out['defsentnp_at_least_usage_both'] = all(J[j]['point']['synth10_mean-defsentnp10_mean'] <= 0 for j in J)
    out['audit_all_verdicts_equal'] = all(audit)
    json.dump(out, open(ROOT / 'results' / 'followup_a2.json', 'w'), indent=1, default=lambda o: o.item())
    for j in J:
        print(j, {k: round(v, 3) for k, v in J[j]['point'].items()})
    print({k: v for k, v in out.items() if k != 'judges'})


if __name__ == '__main__':
    main()
