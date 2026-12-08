"""llm_newtok_calib_analyze.py — Pre-registered readings of follow-up g (notes/prereg_llm_calibration.md), written
before any calibrated output exists. Six cells (Qwen2.5-1.5B / 7B, Llama-3.1-8B x files _s1/_s2).
Writing (src/llm_newtok_analyze.writing_metrics, unchanged): recall, precision, F1, emissions, chrF; "breaks generation"
= precision < 10% or chrF more than 1 point below the cell's stored mean arm (results/llm_newtok/.../write_mean.json).
Reading: results/llm_word_judge_items_newtokcal<sp>_<llm><judge>.jsonl, judged-correct rates; pooled difference
synth10_cal - synth10_raw over the 6 cells with one shared character draw (recovered_ci.joint_resamples, B resamples);
recovered shares (arm - mean) / (real50_raw - mean) of this run (descriptive).
Readings: (1) fixes_writing: synth10_cal breaks in at most 1 of 6 cells; (2) usage_written_best: synth10_cal F1 >
def10_cal F1 in at least 5 of 6 cells; (3) keeps_reading: pooled synth10_cal - synth10_raw CI lower bound > -0.03 under
both judges. Writes results/llm_newtok_calib.json. Usage: PYTHONPATH=src python src/llm_newtok_calib_analyze.py"""
import json
from pathlib import Path

import numpy as np

import coverage_matched as CM
from llm_newtok_analyze import writing_metrics
from recovered_ci import B, JUDGES, ci, joint_resamples

ROOT = Path(__file__).resolve().parent.parent
CELLS = [(llm, sp) for llm in ['qwen2.5-1.5b', 'qwen2.5-7b', 'llama3.1-8b'] for sp in ['_s1', '_s2']]
ARMS = [f'{a}_{v}' for a in ['def10', 'synth10', 'real50'] for v in ['raw', 'cal']]
MARGIN = 0.03


def f1(m):
    p, r = m['precision'] or 0.0, m['recall']
    return 2 * p * r / (p + r) if p + r else 0.0


def writing():
    from sacrebleu.metrics import CHRF
    out = {}
    for llm, sp in CELLS:
        d = ROOT / 'results' / 'llm_newtok' / llm / sp.lstrip('_')
        H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_nllb-600M{sp}.json'))['heldout_chars'])
        W = {a: json.load(open(d / f'write_{a}.json', encoding='utf-8')) for a in ['mean', *ARMS]}
        chrf = {a: CHRF().corpus_score(W[a]['predictions'], [W[a]['ref_zh']]).score for a in W}
        cell = {}
        for a in W:
            m = writing_metrics(W[a], H) | {'chrf': chrf[a]}
            m['f1'] = f1(m)
            m['breaks'] = a != 'mean' and ((m['precision'] is not None and m['precision'] < 0.10) or chrf['mean'] - chrf[a] > 1)
            cell[a] = m
        cell['bias'] = {a: v['bias'] for a, v in json.load(open(d / 'calib.json'))['arms'].items()}
        out[f'{llm}{sp}'] = cell
    return out


def reading():
    out = {}
    for j, jt in JUDGES.items():
        cells = [CM.load_items(ROOT / 'results' / f'llm_word_judge_items_newtokcal{sp}_{llm}{jt}.jsonl')[:2] for llm, sp in CELLS]
        rs = joint_resamples(cells, ['mean', *ARMS], B, np.random.default_rng(0))
        d_pt = np.mean([ok['synth10_cal'].mean() - ok['synth10_raw'].mean() for ok, _ in cells])
        d_bs = sum(r['synth10_cal'] - r['synth10_raw'] for r in rs) / len(cells)
        ref = sum(ok['real50_raw'].mean() - ok['mean'].mean() for ok, _ in cells)
        ref_bs = sum(r['real50_raw'] - r['mean'] for r in rs)
        share = {a: {'point': sum(ok[a].mean() - ok['mean'].mean() for ok, _ in cells) / ref,
                     'ci': ci(sum(r[a] - r['mean'] for r in rs) / ref_bs)} for a in ARMS if a != 'real50_raw'}
        out[j] = {'synth10_cal-synth10_raw': {'point': float(d_pt), 'ci': ci(d_bs)}, 'share': share,
                  'rates': {f'{llm}{sp}': {s: float(ok[s].mean()) for s in ok} for (ok, _), (llm, sp) in zip(cells, CELLS)}}
    return out


def readings(W, R):
    return {'fixes_writing': sum(W[c]['synth10_cal']['breaks'] for c in W) <= 1,
            'usage_written_best': sum(W[c]['synth10_cal']['f1'] > W[c]['def10_cal']['f1'] for c in W) >= 5,
            'keeps_reading': all(R[j]['synth10_cal-synth10_raw']['ci'][0] > -MARGIN for j in R)}


def main():
    W, R = writing(), reading()
    out = {'writing': W, 'reading': R, 'breaks_in_cells': {a: sum(W[c][a]['breaks'] for c in W) for a in ARMS}} | readings(W, R)
    json.dump(out, open(ROOT / 'results' / 'llm_newtok_calib.json', 'w'), indent=1, default=lambda o: o.item())
    for c, v in W.items():
        print(c, v['bias'], {a: (round(m['recall'], 3), m['precision'] and round(m['precision'], 3), round(m['chrf'], 1), m['breaks'])
                             for a, m in v.items() if a != 'bias'})
    for j in R:
        print(j, R[j]['synth10_cal-synth10_raw'], {a: round(s['point'], 3) for a, s in R[j]['share'].items()})
    print({k: out[k] for k in ('breaks_in_cells', 'fixes_writing', 'usage_written_best', 'keeps_reading')})


if __name__ == '__main__':
    main()
