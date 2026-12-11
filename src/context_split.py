"""context_split.py — Descriptive (added 2026-12-10 after an outside review asked whether examples teach the character or
only the contexts they show; not pre-registered). Confirmation cells (NLLB-600M / 3.3B x _s3/_s4), training seeds 0-2,
both judges, the seed-aware estimator and intervals of seeds_analyze.py.

Sentences with exactly one distinct marked character are split by whether the "word" around the character in the
source, any CJK bigram containing it, also occurs in any of that character's ten LLM examples (the synth10 training
file: every line containing a held-out character is one of its examples, since the zero-data set has none):
  seen = the test sentence reuses a bigram from the examples; new = no bigram of the test sentence occurs in them.
Second split (panel 4, W1): characters never held out in the pilot splits (_s1/_s2) vs reused ones.
Per subset: recovered share of the dictionary prior and of ten examples, and their difference.
Pilot cells (_s1/_s2, mean start): the same seen/new split for ten examples against ten definition pairs, the matched
comparison of the information experiment.

Writes results/context_split.json. Usage: PYTHONPATH=src python src/context_split.py"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from recovered_ci import JUDGES
from seeds_analyze import MODELS, SETS, cells_for, summarize

ROOT = Path(__file__).resolve().parent.parent
MARK = re.compile('【(.)】')


def is_cjk(ch):
    return '一' <= ch <= '鿿'


def examples(m, sp):
    """{held-out character: [Chinese side of each of its examples]}."""
    H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
    ex = defaultdict(list)
    for line in (ROOT / 'data' / f'unk_train_pairs_k50_zs_{m}{sp}_synth10.jsonl').read_text(encoding='utf-8').splitlines():
        zh = json.loads(line)['zh']
        for c in set(zh) & H:
            ex[c].append(zh)
    return ex


def bigrams(src, c):
    s = src.replace('【', '').replace('】', '')
    return {s[i:i + 2] for i in range(len(s) - 1) if c in s[i:i + 2] and all(is_cjk(x) for x in s[i:i + 2])}


def label(src, ex, pilot):
    """(context label, character label) for one judged source, or None if it has != 1 distinct marked character."""
    marked = set(MARK.findall(src))
    if len(marked) != 1:
        return None
    c = marked.pop()
    seen = any(g in e for g in bigrams(src, c) for e in ex.get(c, []))
    return ('seen' if seen else 'new'), ('reused' if c in pilot else 'fresh')


def sources(m, sp, tag='_zsteach'):
    path = ROOT / 'results' / f'llm_word_judge_items{tag}{sp}_{m}.jsonl'
    by = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        it = json.loads(line)
        by.setdefault(it['idx'], it['src'])
    return [by[i] for i in sorted(by)]


def subset(cell, mask):
    return {'ok': [{s: v[mask] for s, v in ok.items()} for ok in cell['ok']],
            'clusters': [k for k, keep in zip(cell['clusters'], mask) if keep]}


def main():
    sps, _, systems = SETS['confirmation']
    labels = []
    for m in MODELS:
        pilot = set().union(*[json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{p}.json'))['heldout_chars'] for p in ['_s1', '_s2']])
        for sp in sps:
            ex = examples(m, sp)
            labels.append([label(s, ex, pilot) for s in sources(m, sp)])
    out = {'counts': {}, 'judges': {}}
    for name, pick in [('seen', lambda lab: lab[0] == 'seen'), ('new', lambda lab: lab[0] == 'new'),
                       ('fresh', lambda lab: lab[1] == 'fresh'), ('fresh_new', lambda lab: lab == ('new', 'fresh'))]:
        out['counts'][name] = sum(sum(1 for lab in L if lab and pick(lab)) for L in labels)
    out['counts']['single_char'] = sum(sum(1 for lab in L if lab) for L in labels)
    for j, jt in JUDGES.items():
        cells = cells_for('confirmation', jt)
        assert len(cells) == len(labels)
        R = {}
        for name, pick in [('seen', lambda lab: lab[0] == 'seen'), ('new', lambda lab: lab[0] == 'new'),
                           ('fresh', lambda lab: lab[1] == 'fresh'), ('fresh_new', lambda lab: lab == ('new', 'fresh'))]:
            sub = [subset(c, np.array([bool(lab and pick(lab)) for lab in L])) for c, L in zip(cells, labels)]
            R[name] = summarize(sub, systems, ['gm_full_ctx_py', 'synth10_prior'], [('synth10_prior', 'gm_full_ctx_py')],
                                np.random.default_rng(0))
        out['judges'][j] = R
    psps, ptag, psys = SETS['pilot']
    plabels = []
    for m in MODELS:
        for sp in psps:
            ex = examples(m, sp)
            plabels.append([label(s_, ex, set()) for s_ in sources(m, sp, ptag)])
    out['counts']['pilot'] = {k: sum(sum(1 for lab in L if lab and lab[0] == k) for L in plabels) for k in ['seen', 'new']}
    for j, jt in JUDGES.items():
        cells = cells_for('pilot', jt)
        for name in ['seen', 'new']:
            sub = [subset(c, np.array([bool(lab and lab[0] == name) for lab in L])) for c, L in zip(cells, plabels)]
            out['judges'][j][f'pilot_{name}'] = summarize(sub, psys, ['gm_full_ctx_py', 'synth10_mean', 'def10_mean'],
                                                         [('synth10_mean', 'def10_mean')], np.random.default_rng(0))
    (ROOT / 'results' / 'context_split.json').write_text(json.dumps(out, indent=1))
    print(out['counts'])
    for j, R in out['judges'].items():
        for name, v in R.items():
            print(j, name, {k: (round(x['point'], 3), [round(y, 3) for y in x['ci']]) for k, x in v.items() if isinstance(x, dict) and 'ci' in x})


if __name__ == '__main__':
    main()
