"""llm_newtok_monocal.py — Pre-registered follow-up g2 (notes/prereg_llm_monocal.md): an output-logit bias for new LLM
rows fit on ordinary monolingual Chinese (data/mono_calib<split>.jsonl, from src/mono_calib_data.py) with free
generation. Per arm (def10, synth10), with the rows saved in g (no retraining):
  1. pseudo-source: the arm's rows read the Wikipedia sentences (held-out characters as new tokens) into English
  2. fit: write each pseudo-source back into Chinese with bias b on the new tokens, b in GRID; F1 of the new tokens
     against the held-out characters of the original sentence; b* = best F1, ties -> closest to 0
  3. test: reading and writing of the test sentences with b* -> results/llm_newtok/<llm>/<split>/{zs_preds,write}_<arm>_mono.json
Writes monocal.json (b*, curves, pseudo-sources) in the same directory.
Usage: PYTHONPATH=src python src/llm_newtok_monocal.py --llm qwen2.5-1.5b --split _s1 [--arms ...] [--limit N] [--calib_limit N]"""
import argparse
import json
from collections import Counter

from llm_newtok import READ, ROOT, WRITE, NewTok, emissions, replace
from llm_newtok_calib import ROWS

ARMS = ['def10', 'synth10']
GRID = [0.0, -1.0, -2.0, -4.0, -6.0, -8.0, -12.0, -16.0]
CALIB_MAX_NEW = 192


def f1_counts(refs, raws, H):
    """(tp, fp, fn, f1) of new-token emissions against the held-out characters of the references (clipped per
    sentence, as in llm_newtok_analyze.writing_metrics)."""
    tp = n_ref = n_em = 0
    for ref, raw in zip(refs, raws):
        rc, ec = Counter(c for c in ref if c in H), Counter(emissions(raw, H))
        tp += sum(min(v, ec[k]) for k, v in rc.items()); n_ref += sum(rc.values()); n_em += sum(ec.values())
    fp, fn = n_em - tp, n_ref - tp
    return tp, fp, fn, 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def choose(curve):
    """b* from {b: (tp, fp, fn, f1)}: the highest F1, ties going to the value closest to 0."""
    best = max(v[3] for v in curve.values())
    return max(b for b, v in curve.items() if v[3] == best)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', default='qwen2.5-1.5b'); ap.add_argument('--split', default='_s1')
    ap.add_argument('--arms', nargs='+', default=ARMS); ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--calib_limit', type=int, default=None)
    a = ap.parse_args()
    X = NewTok(a.llm, a.split, 0, a.limit)
    cal = [json.loads(line) for line in open(ROOT / 'data' / f'mono_calib{a.split}.jsonl', encoding='utf-8')][:a.calib_limit]
    zh = [r['zh'] for r in cal]
    out = {'calib_sentences': len(zh), 'calib_chars': len({r['char'] for r in cal}), 'arms': {}}
    path = X.out_dir / 'monocal.json'
    if path.exists() and set(a.arms) != set(ARMS):
        out['arms'] = json.load(open(path))['arms']
    for arm in a.arms:
        X.set_rows(torch.load(ROWS / a.llm / a.split.lstrip('_') / f'{arm}.pt'))
        src = X.generate([READ.format(x=replace(z, X.Hs)) for z in zh], 0.0, CALIB_MAX_NEW)
        curve = {}
        for b in GRID:
            raws = X.generate([WRITE.format(x=e) for e in src], b, CALIB_MAX_NEW)
            curve[b] = f1_counts(zh, raws, X.Hs)
            print(arm, b, curve[b], flush=True)
        b = choose(curve)
        out['arms'][arm] = {'bias': b, 'calib_f1_raw': curve[0.0][3], 'calib_f1_cal': curve[b][3],
                            'curve': {str(k): v for k, v in curve.items()}, 'pseudo_source': src}
        print(arm, 'b*', b, flush=True)
        X.evaluate(f'{arm}_mono', bias=b)
        json.dump(out, open(path, 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
