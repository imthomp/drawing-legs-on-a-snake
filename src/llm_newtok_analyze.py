"""llm_newtok_analyze.py — Pre-registered readings of follow-up experiment d (notes/prereg_followup_experiments.md).
Reading: results/llm_word_judge_items_newtok<sp>_<llm><judge>.jsonl -> pooled recovered share (arm - mean) /
(real50 - mean) over the 4 cells, character-clustered 95% CIs; validity gate: real50 - mean (mean over cells of the
judged-correct rate difference) positive with a CI excluding 0 under both judges; reading (1): synth10 > def10 under
both judges. Writing: results/llm_newtok/<llm>/<split>/write_<arm>.json -> recall / precision of the new tokens against
the held-out characters of the reference (clipped counts per sentence), emissions, chrF (new tokens mapped back),
characters written through the model's own tokens; "breaks generation" = new-token precision < 10% or chrF more than
1 point below mean; reading (2): gloss breaks in >= 3 of 4 cells and synth10 breaks in none.
Writes results/llm_newtok.json. Usage: PYTHONPATH=src python src/llm_newtok_analyze.py"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

import coverage_matched as CM
from cluster_sensitivity import pooled_ci
from recovered_ci import B, JUDGES, cell_resamples, ci

ROOT = Path(__file__).resolve().parent.parent
LLMS, SPLITS = ['qwen2.5-1.5b', 'qwen2.5-7b'], ['_s1', '_s2']
ARMS = ['native', 'mean', 'gloss', 'def10', 'synth10', 'gloss_synth10', 'real50']
VARIANTS = ['native', 'gloss', 'def10', 'synth10', 'gloss_synth10']
CONTRASTS = [('synth10', 'def10'), ('gloss_synth10', 'synth10'), ('def10', 'gloss')]


def writing_metrics(w, H):
    """Recall / precision of the new tokens, emissions, own-token emissions of held-out characters."""
    match = ref_n = emit = native = 0
    for ref, pred, em in zip(w['ref_zh'], w['predictions'], w['new_token_emissions']):
        rc, ec = Counter(c for c in ref if c in H), Counter(em)
        match += sum(min(v, ec[k]) for k, v in rc.items()); ref_n += sum(rc.values()); emit += len(em)
        native += sum(1 for c in pred if c in H) - len(em)
    return {'recall': match / ref_n, 'precision': match / emit if emit else None, 'emissions': emit, 'own_token_emissions': native}


def main():
    """Pre-registered readings on the 4 Qwen cells; the Llama-3.1-8B cells (added with the bug-fix rerun, descriptive)
    are analysed the same way and pooled with them under 'all6'."""
    global LLMS
    res = {}
    for name, llms in [('qwen', ['qwen2.5-1.5b', 'qwen2.5-7b']), ('all6', ['qwen2.5-1.5b', 'qwen2.5-7b', 'llama3.1-8b'])]:
        LLMS = llms
        res[name] = run()
    out = res['qwen'] | {'all6': {k: res['all6'][k] for k in ('reading', 'writing', 'validity_gate', 'reading_transfers', 'breaks_in_cells')}}
    json.dump(out, open(ROOT / 'results' / 'llm_newtok.json', 'w'), indent=1, default=lambda o: o.item())
    print('all6', {j: {k: round(v, 3) for k, v in res['all6']['reading'][j]['point'].items()} for j in JUDGES}, res['all6']['breaks_in_cells'])


def run():
    from sacrebleu.metrics import CHRF
    out = {'reading': {}, 'writing': {}}
    for j, jt in JUDGES.items():
        cells = []
        diff = np.zeros(B); diff_pt = []
        rng = np.random.default_rng(0)
        for llm in LLMS:
            for sp in SPLITS:
                ok, cl, _ = CM.load_items(ROOT / 'results' / f'llm_word_judge_items_newtok{sp}_{llm}{jt}.jsonl')
                ok['full50'] = ok.pop('real50')
                cells.append((ok, cl))
                r = cell_resamples(ok, cl, ['mean', 'full50'], B, rng)
                diff = diff + (r['full50'] - r['mean']) / (len(LLMS) * len(SPLITS))  # noqa: F821; diff_pt.append(ok['full50'].mean() - ok['mean'].mean())
        g, f = {}, sum(ok['full50'].mean() - ok['mean'].mean() for ok, _ in cells)
        for v in VARIANTS:
            g[v] = sum(ok[v].mean() - ok['mean'].mean() for ok, _ in cells) / f
        g |= {f'{a}-{b}': g[a] - g[b] for a, b in CONTRASTS}
        gate_ci = ci(diff)
        out['reading'][j] = {'point': g, 'ci': pooled_ci(cells, VARIANTS, CONTRASTS, np.random.default_rng(0)),
                             'real50_minus_mean': {'point': float(np.mean(diff_pt)), 'ci': gate_ci, 'cells': diff_pt},
                             'rates': {f'{llm}{sp}': {s: float(cells[k][0][s].mean()) for s in cells[k][0]}
                                       for k, (llm, sp) in enumerate((x, y) for x in LLMS for y in SPLITS)}}
    R = out['reading']
    out['validity_gate'] = all(R[j]['real50_minus_mean']['point'] > 0 and R[j]['real50_minus_mean']['ci'][0] > 0 for j in R)
    out['reading_transfers'] = out['validity_gate'] and all(R[j]['point']['synth10-def10'] > 0 for j in R)
    broken = Counter()
    for llm in LLMS:
        for sp in SPLITS:
            d = ROOT / 'results' / 'llm_newtok' / llm / sp.lstrip('_')
            H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_nllb-600M{sp}.json'))['heldout_chars'])
            W = {a: json.load(open(d / f'write_{a}.json', encoding='utf-8')) for a in ARMS}
            chrf = {a: CHRF().corpus_score(W[a]['predictions'], [W[a]['ref_zh']]).score for a in ARMS}
            cell = {}
            for a in ARMS:
                m = writing_metrics(W[a], H) | {'chrf': chrf[a]}
                m['breaks'] = a not in ('native', 'mean') and ((m['precision'] is not None and m['precision'] < 0.10) or chrf['mean'] - chrf[a] > 1)
                broken[a] += m['breaks']
                cell[a] = m
            out['writing'][f'{llm}{sp}'] = cell
    out['breaks_in_cells'] = dict(broken)
    out['generation_check_transfers'] = broken['gloss'] >= 3 and broken['synth10'] == 0
    for j in R:
        print(j, {k: round(v, 3) for k, v in R[j]['point'].items()}, 'gate', R[j]['real50_minus_mean'])
    for c, v in out['writing'].items():
        print(c, {a: (round(m['recall'], 3), m['precision'] and round(m['precision'], 3), m['emissions'], round(m['chrf'], 1)) for a, m in v.items()})
    print({k: out[k] for k in ('validity_gate', 'reading_transfers', 'breaks_in_cells', 'generation_check_transfers')})
    return out


if __name__ == '__main__':
    main()
