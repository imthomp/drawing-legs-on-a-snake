"""llm_newtok_calib.py — Pre-registered follow-up g (notes/prereg_llm_calibration.md): an output-logit bias for new LLM
rows, fit without parallel data. Per arm (def10, synth10, real50): retrain the rows exactly as in d (src/llm_newtok.py,
same data and seed), run the English->Chinese prompt teacher-forced over the teacher's held-out usage pairs (ranks 11-20;
no arm trains on them), choose the bias b* in {0, -0.25, ..., -20} that maximizes new-token F1 there (ties -> closest to
0), and generate reading and writing twice from the same rows: b = 0 (<arm>_raw) and b = b* (<arm>_cal).
Output: results/llm_newtok/<llm>/<split>/{zs_preds,write}_<arm>_{raw,cal}.json, calib.json; the trained rows go to
/nobackup/autodelete/usr/it238/drawing-legs/llm_newtok_rows/<llm>/<split>/<arm>.pt.
Usage: PYTHONPATH=src python src/llm_newtok_calib.py --llm qwen2.5-1.5b --split _s1 [--arms ...] [--limit N]"""
import argparse
import json
from pathlib import Path

import numpy as np

from llm_newtok import MAX_TRAIN_TOKENS, ROOT, TRAIN, NewTok, arm_pairs, examples, micro_batches, pad_batch

ARMS = ['def10', 'synth10', 'real50']
GRID = [-0.25 * k + 0.0 for k in range(81)]  # 0 .. -20
ROWS = Path('/nobackup/autodelete/usr/it238/drawing-legs/llm_newtok_rows')


def calib_pairs(H):
    """The teacher's usage pairs ranked 11-20 (rank 10-19) for the held-out characters."""
    rows = [json.loads(line) for line in open(ROOT / 'data' / 'llm_teacher_pairs.jsonl', encoding='utf-8')]
    return [(r['zh'], r['en']) for r in rows if r['char'] in H and 10 <= r['rank'] < 20]


def fit_bias(m, o, correct, n_ref, grid=GRID):
    """Teacher-forced F1 of new-token emission for every bias in grid. m / o: per answer position, the largest new-token
    logit and the largest other logit; correct: the arg-max new token is the reference token; n_ref: reference new-token
    positions. With bias b the new token is emitted iff m + b > o. Returns (b*, {b: (tp, fp, fn, f1)}); ties go to the
    value closest to 0."""
    m, o, correct = np.asarray(m), np.asarray(o), np.asarray(correct, bool)
    curve = {}
    for b in grid:
        emit = m + b > o
        tp = int((emit & correct).sum()); fp = int((emit & ~correct).sum()); fn = n_ref - tp
        curve[b] = (tp, fp, fn, 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    best = max(curve.values(), key=lambda v: v[3])[3]
    return max(b for b in grid if curve[b][3] == best), curve


def margins(X, pairs):
    """Teacher-forced pass of the English->Chinese examples: per answer position (m, o, correct), and n_ref."""
    import torch
    ex, _ = examples(X.tok, pairs, X.Hs)
    ex = ex[1::2]  # examples() yields (reading, writing) per pair; keep writing
    new = X.new_ids.cuda(); newset = set(X.new_ids.tolist())
    M, O, C, n_ref = [], [], [], 0
    for i in range(0, len(ex), 16):
        for mb in micro_batches(ex[i:i + 16], MAX_TRAIN_TOKENS):
            ids, att, _ = pad_batch(mb, X.tok.pad_token_id)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                logits = X.model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float()
            for k, (p, q) in enumerate(mb):
                z = logits[k, len(p) - 1:len(p) + len(q) - 1]  # the logits that predict the answer tokens
                zn = z[:, new]; mv, mi = zn.max(1)
                z[:, new] = float('-inf'); ov = z.max(1).values
                ref = torch.tensor(q, device=z.device)
                M += mv.tolist(); O += ov.tolist(); C += (new[mi] == ref).tolist()
                n_ref += sum(t in newset for t in q)
    return M, O, C, n_ref


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', default='qwen2.5-1.5b'); ap.add_argument('--split', default='_s1')
    ap.add_argument('--arms', nargs='+', default=ARMS); ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    X = NewTok(a.llm, a.split, 0, a.limit)
    cal = calib_pairs(X.Hs)
    out = {'calib_pairs': len(cal), 'calib_chars': len({c for z, _ in cal for c in z if c in X.Hs}), 'arms': {}}
    if (X.out_dir / 'calib.json').exists() and set(a.arms) != set(ARMS):
        out['arms'] = json.load(open(X.out_dir / 'calib.json'))['arms']
    rows_dir = ROWS / a.llm / a.split.lstrip('_'); rows_dir.mkdir(parents=True, exist_ok=True)
    for arm in a.arms:
        start, source = TRAIN[arm]
        X.set_rows(X.starts[start])
        pairs = arm_pairs(source, a.split, X.Hs)
        info = X.train(pairs) | {'pairs': len(pairs)}
        torch.save(X.get_rows(), rows_dir / f'{arm}.pt')
        M, O, C, n_ref = margins(X, cal)
        b, curve = fit_bias(M, O, C, n_ref)
        info |= {'bias': b, 'calib_positions': len(M), 'calib_ref_new': n_ref, 'calib_f1_raw': curve[0.0][3],
                 'calib_f1_cal': curve[b][3], 'curve': {str(k): v for k, v in curve.items()}}
        print(arm, {k: v for k, v in info.items() if k != 'curve'}, flush=True)
        X.evaluate(f'{arm}_raw')
        X.evaluate(f'{arm}_cal', bias=b)
        out['arms'][arm] = info
        json.dump(out, open(X.out_dir / 'calib.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
