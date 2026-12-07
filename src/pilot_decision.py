"""pilot_decision.py — The pre-registered decision for the LLM-teacher pilot (notes/prereg_llm_teacher.md, commit
d7ab33e). Per cell (NLLB-600M/3.3B x splits 2-3) and judge: judged-correct rates of mean, the prior (gm_full_ctx_py),
every real pair (full50) and the synthetic variants; recovered share (variant - mean) / (full50 - mean); pooled share =
sum of gains / sum of full-training gains over the four cells.
GO: synth20_prior pooled share >= 0.80 (Qwen judge) and >= 0.70 (Gemma judge), and synth20_prior > prior in all four
cells under the Qwen judge. PARTIAL: pooled share 0.60-0.80, or beats the prior in 2-3 cells. NO: pooled share < 0.60, or
not above the prior alone pooled. Writes results/pilot_decision.json.
Usage: python src/pilot_decision.py [--splits _s1 _s2] [--primary synth20_prior] [--out pilot_decision.json] [--allow-incomplete]
(confirmation: --splits _s3 _s4 --primary synth10_prior --out confirmation_decision.json)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ['nllb-600M', 'nllb-3.3B']
JUDGES = {'qwen': '', 'gemma': '_gemma-2-27b-it'}
VARIANTS = ['synth20_prior', 'synth10_prior', 'synth20_mean', 'gm_full_ctx_py']


def read_rates(path):
    """{system: judged-correct share on all held-out sentences} from an llm_word_judge CSV."""
    import csv
    return {r['system']: float(r['correct']) for r in csv.DictReader(open(path)) if r['subset'] == 'all' and '-' not in r['system']}


def decide(rates, primary='synth20_prior'):
    """rates[judge][cell] = {system: share}. Returns per-cell shares, pooled shares and the verdict for `primary`."""
    out = {'cells': {}, 'pooled': {}}
    for j, cells in rates.items():
        for cell, r in cells.items():
            den = r['full50'] - r['mean']
            vs = [v for v in VARIANTS if v in r]
            out['cells'][f'{j}|{cell}'] = {v: (r[v] - r['mean']) / den for v in vs} | {'full50_gain': den, **{f'rate_{k}': x for k, x in r.items()}}
        den = sum(r['full50'] - r['mean'] for r in cells.values())
        vs = [v for v in VARIANTS if all(v in r for r in cells.values())]
        out['pooled'][j] = {v: sum(r[v] - r['mean'] for r in cells.values()) / den for v in vs}
    q = rates['qwen']
    beats = sum(r[primary] > r['gm_full_ctx_py'] for r in q.values())
    pq, pg = out['pooled']['qwen'][primary], out['pooled']['gemma'][primary]
    above_prior = pq > out['pooled']['qwen']['gm_full_ctx_py']
    if pq >= 0.80 and pg >= 0.70 and beats == len(q):
        v = 'GO'
    elif pq < 0.60 or not above_prior:
        v = 'NO'
    else:
        v = 'PARTIAL'
    out.update(verdict=v, primary=primary, beats_prior_cells_qwen=beats, n_cells=len(q))
    return out


def format_cell(c):
    """Rounded recovered shares of the variants present in a cell (runs need not include every variant)."""
    return {v: round(c[v], 2) for v in VARIANTS if v in c}


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--splits', nargs='+', default=['_s1', '_s2'])
    ap.add_argument('--primary', default='synth20_prior'); ap.add_argument('--out', default='pilot_decision.json')
    ap.add_argument('--allow-incomplete', action='store_true'); a = ap.parse_args()
    cells_ = [(m, s) for m in MODELS for s in a.splits]
    rates = {j: {} for j in JUDGES}
    for j, jt in JUDGES.items():
        for m, s in cells_:
            p = ROOT / 'results' / f'llm_word_judge_zsteach{s}_{m}{jt}.csv'
            if p.exists():
                rates[j][f'{m}{s}'] = read_rates(p)
    complete = all(len(c) == len(cells_) for c in rates.values())
    if not complete and not a.allow_incomplete:
        sys.exit('not all cells are judged yet (use --allow-incomplete for a preview)')
    out = decide(rates, a.primary) | {'complete': complete, 'splits': a.splits}
    if complete:
        json.dump(out, open(ROOT / 'results' / a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'cells'}, indent=1))
    for k, c in out['cells'].items():
        print(k, format_cell(c), 'full50 gain', round(c['full50_gain'], 3))


if __name__ == '__main__':
    main()
