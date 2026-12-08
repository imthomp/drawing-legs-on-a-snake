"""focus_analysis.py — Pre-registered reading of follow-up f (notes/prereg_followup_experiments.md, section f): the
FOCUS-style monolingual prior. Inputs: results/llm_word_judge_items_zsfocus<sp>_<model><judge>.jsonl (written before
any result). Audit: re-judged arms reproduce their stored verdicts (zsinfo). Pooled shares and contrasts with the joint
character-clustered bootstrap (src/cluster_sensitivity.pooled_ci). Readings, per judge, both judges required:
  (1) focus_helps: focus_bert > 0 with CI excluding 0;
  (2) usage_beats_focus: synth10_mean - focus_bert > 0 with CI excluding 0.
Writes results/followup_focus.json. Usage: PYTHONPATH=src python src/focus_analysis.py"""
import json
from pathlib import Path

import numpy as np

import coverage_matched as CM
from cluster_sensitivity import pooled_ci
from followup_analysis import items, points
from recovered_ci import JUDGES

ROOT = Path(__file__).resolve().parent.parent
MODELS, SPLITS = ['nllb-600M', 'nllb-3.3B'], ['_s1', '_s2']
VARIANTS = ['focus_bert', 'gm_full_ctx_py', 'synth10_mean', 'def10_mean']
CONTRASTS = [('synth10_mean', 'focus_bert'), ('gm_full_ctx_py', 'focus_bert'), ('focus_bert', 'def10_mean')]
STORED = {'zsinfo': ['mean', 'gm_full_ctx_py', 'full50', 'synth10_mean', 'def10_mean']}


def readings(J):
    """The two pre-stated readings from per-judge points and CIs."""
    pos = lambda j, k: J[j]['point'][k] > 0 and J[j]['ci'][k][0] > 0
    return {'focus_helps': all(pos(j, 'focus_bert') for j in J),
            'usage_beats_focus': all(pos(j, 'synth10_mean-focus_bert') for j in J)}


def main():
    out, audit = {'judges': {}}, []
    for j, jt in JUDGES.items():
        cells = []
        for m in MODELS:
            for sp in SPLITS:
                p = ROOT / 'results' / f'llm_word_judge_items_zsfocus{sp}_{m}{jt}.jsonl'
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
    out |= readings(out['judges'])
    out['audit_all_verdicts_equal'] = all(audit)
    out['coverage'] = {f'{m}{sp}': json.load(open(ROOT / 'results' / f'unk_v3_zs{sp}' / m / 'focus_prior.json'))['coverage']
                       for m in MODELS for sp in SPLITS}
    json.dump(out, open(ROOT / 'results' / 'followup_focus.json', 'w'), indent=1, default=lambda o: o.item())
    for j in out['judges']:
        print(j, {k: round(v, 3) for k, v in out['judges'][j]['point'].items()})
    print({k: v for k, v in out.items() if k != 'judges'})


if __name__ == '__main__':
    main()
