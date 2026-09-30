"""
concept_erasure_v2.py — Corrected concept-erasure causal test (replaces concept_erasure{,_nllb}.py).

Fixes (audit 2026-09-29):
  - The probe / projection is fit SEPARATELY at every intervention point, on the same hidden
    state it is applied to (v1 fit on the final layer and applied everywhere).
  - Intervention points are encoder-internal: point k (0..n-1) = input to encoder layer k+1
    (forward pre-hook), point n = final encoder output. The shared encoder/decoder embedding
    module is never hooked (v1's embed_tokens hook also distorted every decoder input in opus-mt).
  - Hook alignment with output_hidden_states is asserted before any experiment runs.
  - Matched-rank random-subspace control at every point, plus held-out probe accuracy after
    each projection (radical erasure should reach ~majority baseline; random should not).
  - Evaluation on the held-out newstest sample used by finetune_experiment_v8; correct sacreBLEU.

Usage: PYTHONPATH=src python src/concept_erasure_v2.py --model opus-mt
"""
import argparse
import json
import os
import pathlib
from collections import Counter

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sacrebleu import corpus_bleu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = {
    'opus-mt':   dict(id='Helsinki-NLP/opus-mt-zh-en', tok_kw={}, gen_kw={}),
    'nllb-600M': dict(id='facebook/nllb-200-distilled-600M',
                      tok_kw=dict(src_lang='zho_Hans', tgt_lang='eng_Latn'), gen_kw='eng_Latn'),
}
N_CHARS, N_TEST = 3000, 500


def load_radical_map():
    rm = {}
    for line in open(ROOT / 'data' / 'kRSUnicode.txt'):
        p = line.strip().split('\t')
        if len(p) != 3 or p[1] != 'kRSUnicode':
            continue
        cp = int(p[0][2:], 16)
        if 0x4E00 <= cp <= 0x9FFF and chr(cp) not in rm:
            rm[chr(cp)] = int(p[2].split()[0].replace("'", '').split('.')[0])
    return rm


def load_probe_chars(rm):
    ds = load_dataset('wmt19', 'zh-en', split='train[:50000]')
    f = Counter(ch for ex in ds for ch in ex['translation']['zh'] if ch in rm)
    chars = [c for c, _ in f.most_common(N_CHARS)]
    return chars, np.array([rm[c] for c in chars])


def load_test():
    v = load_dataset('wmt19', 'zh-en', split='validation')
    df = pd.DataFrame([{'zh': e['translation']['zh'], 'en': e['translation']['en']} for e in v])
    return df.sample(n=N_TEST, random_state=42).reset_index(drop=True)  # same sample as v8


# ── Hook points ───────────────────────────────────────────────────────────────

def point_modules(model):
    """List of (name, module, kind): kind 'pre' = modify module input, 'post' = modify output."""
    enc = model.get_encoder()
    pts = [(f'in{k + 1}', layer, 'pre') for k, layer in enumerate(enc.layers)]
    final_ln = getattr(enc, 'layer_norm', None)
    pts.append(('final', final_ln if final_ln is not None else enc.layers[-1], 'post'))
    return pts


def register(module, kind, fn):
    """fn: hidden_states -> hidden_states."""
    if kind == 'pre':
        def pre(mod, args, kwargs):
            if args:
                return (fn(args[0]),) + tuple(args[1:]), kwargs
            kwargs['hidden_states'] = fn(kwargs['hidden_states'])
            return args, kwargs
        return module.register_forward_pre_hook(pre, with_kwargs=True)

    def post(mod, inp, out):
        if isinstance(out, tuple):
            return (fn(out[0]),) + tuple(out[1:])
        return fn(out)
    return module.register_forward_hook(post)


def check_alignment(model, tok, device):
    """Captured hook tensors must equal output_hidden_states[k] (the probe's training space)."""
    inp = tok(['我们今天去北京。'], return_tensors='pt').to(device)
    with torch.no_grad():
        hs = model.get_encoder()(**inp, output_hidden_states=True).hidden_states
    caught = {}
    handles = []
    for i, (name, mod, kind) in enumerate(point_modules(model)):
        def grab(h, name=name):
            caught[name] = h.detach().clone()
            return h
        handles.append(register(mod, kind, grab))
    with torch.no_grad():
        model.get_encoder()(**inp)
    for h in handles:
        h.remove()
    for i, (name, _, _) in enumerate(point_modules(model)):
        assert torch.allclose(caught[name], hs[i], atol=1e-4), f"hook {name} != hidden_states[{i}]"
    print(f"  ✓ {len(caught)} hook points aligned with hidden_states[0..{len(hs) - 1}]")


# ── Probe + projections ───────────────────────────────────────────────────────

def char_states(model, tok, chars, device):
    """Per-point states for isolated characters, mean-pooled over non-special tokens."""
    out = None
    for i in range(0, len(chars), 64):
        inp = tok(chars[i:i + 64], return_tensors='pt', padding=True,
                  return_special_tokens_mask=True).to(device)
        special = inp.pop('special_tokens_mask')
        with torch.no_grad():
            hs = model.get_encoder()(**inp, output_hidden_states=True).hidden_states
        m = (inp['attention_mask'] * (1 - special)).unsqueeze(-1).float()
        pooled = [((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy() for h in hs]
        out = pooled if out is None else [np.vstack([a, b]) for a, b in zip(out, pooled)]
    return out


def probe_acc(Xtr, ytr, Xte, yte):
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, ytr)
    return float((clf.predict(Xte) == yte).mean()), clf


def build_projections(X, y, seed):
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    Ztr, Zte, ytr, yte = train_test_split(Z, y, test_size=0.2, random_state=0)
    acc0, clf = probe_acc(Ztr, ytr, Zte, yte)
    W = clf.coef_
    r = np.linalg.matrix_rank(W)
    V = np.linalg.svd(W, full_matrices=False)[2][:r].T
    P_rad = np.eye(Z.shape[1]) - V @ V.T
    Q = np.linalg.qr(np.random.default_rng(seed).standard_normal((Z.shape[1], r)))[0]
    P_rnd = np.eye(Z.shape[1]) - Q @ Q.T
    # Control 2: row space of a probe fit to SHUFFLED labels (same procedure, same rank r) —
    # captures "directions a fitted probe aligns with" without radical information.
    ysh = np.random.default_rng(seed).permutation(ytr)
    Ws = LogisticRegression(max_iter=1000, C=1.0).fit(Ztr, ysh).coef_
    Vs = np.linalg.svd(Ws, full_matrices=False)[2][:r].T
    P_scr = np.eye(Z.shape[1]) - Vs @ Vs.T
    acc_rad = probe_acc(Ztr @ P_rad, ytr, Zte @ P_rad, yte)[0]
    acc_rnd = probe_acc(Ztr @ P_rnd, ytr, Zte @ P_rnd, yte)[0]
    acc_scr = probe_acc(Ztr @ P_scr, ytr, Zte @ P_scr, yte)[0]
    C = np.cov(Z, rowvar=False)
    var_removed = lambda P: float(1 - np.trace(P @ C @ P.T) / np.trace(C))
    return dict(mean=sc.mean_, scale=sc.scale_, P_rad=P_rad, P_rnd=P_rnd, P_scr=P_scr, rank=int(r),
                acc_before=acc0, acc_after_rad=acc_rad, acc_after_rnd=acc_rnd, acc_after_scr=acc_scr,
                var_rad=var_removed(P_rad), var_rnd=var_removed(P_rnd), var_scr=var_removed(P_scr))


def projector(proj, key, device):
    P = torch.tensor(proj[key], dtype=torch.float32, device=device)
    mu = torch.tensor(proj['mean'], dtype=torch.float32, device=device)
    sd = torch.tensor(proj['scale'], dtype=torch.float32, device=device)

    def fn(h):
        z = (h.float() - mu) / sd
        return ((z @ P.T) * sd + mu).to(h.dtype)
    return fn


# ── Translate / score ─────────────────────────────────────────────────────────

def translate(model, tok, srcs, cfg, hooks=()):
    kw = {'max_length': 128, 'num_beams': 1}
    if cfg['gen_kw']:
        kw['forced_bos_token_id'] = tok.convert_tokens_to_ids(cfg['gen_kw'])
    handles = [register(m, k, f) for m, k, f in hooks]
    out = []
    try:
        for i in range(0, len(srcs), 32):
            inp = tok(srcs[i:i + 32], return_tensors='pt', padding=True, truncation=True,
                      max_length=128).to(model.device)
            with torch.no_grad():
                out.extend(tok.batch_decode(model.generate(**inp, **kw), skip_special_tokens=True))
    finally:
        for h in handles:
            h.remove()
    return out


def main(model_key):
    from comet import download_model, load_from_checkpoint
    comet = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    device = 'cuda'
    cfg = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).to(device).eval()
    check_alignment(model, tok, device)

    rm = load_radical_map()
    chars, y = load_probe_chars(rm)
    maj = Counter(y).most_common(1)[0][1] / len(y)
    states = char_states(model, tok, chars, device)
    pts = point_modules(model)
    projs = {}
    for i, (name, _, _) in enumerate(pts):
        projs[name] = build_projections(states[i], y, seed=42 + i)
        p = projs[name]
        print(f"  {name:6s} rank={p['rank']} probe {p['acc_before']:.3f} → rad {p['acc_after_rad']:.3f} "
              f"rnd {p['acc_after_rnd']:.3f} scr {p['acc_after_scr']:.3f} (maj {maj:.3f}) | var removed "
              f"rad {p['var_rad']:.3f} rnd {p['var_rnd']:.3f} scr {p['var_scr']:.3f}", flush=True)

    test = load_test()
    srcs, refs = test['zh'].tolist(), test['en'].tolist()
    out_dir = ROOT / 'results' / 'concept_erasure_v2'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    def run(cond, point, hooks):
        preds = translate(model, tok, srcs, cfg, hooks)
        sc = comet.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
                           batch_size=64, gpus=1, progress_bar=False).scores
        pr = projs.get(point, {})
        key = {'radical': 'rad', 'random': 'rnd', 'scrambled': 'scr'}.get(cond)
        rows.append(dict(model=model_key, condition=cond, point=point, rank=pr.get('rank'),
                         probe_acc_before=pr.get('acc_before'),
                         probe_acc_after=pr.get(f'acc_after_{key}'), var_removed=pr.get(f'var_{key}'),
                         majority=maj, comet=float(np.mean(sc)), comet_std=float(np.std(sc)),
                         bleu=corpus_bleu(preds, [refs]).score))
        json.dump({'condition': cond, 'point': point, 'var_removed': pr.get(f'var_{key}'), 'predictions': preds, 'comet_scores': list(map(float, sc))},
                  open(out_dir / f'{model_key}_{cond}_{point}.json', 'w'), ensure_ascii=False)
        print(f"  {cond:8s} {point:6s} COMET={np.mean(sc):.4f} BLEU={rows[-1]['bleu']:.2f}", flush=True)
        pd.DataFrame(rows).to_csv(out_dir / f'{model_key}_results{SUFFIX}.csv', index=False)

    conds = [c for c in [('P_rad', 'radical'), ('P_rnd', 'random'), ('P_scr', 'scrambled')] if c[1] in CONDS]
    run('baseline', 'none', [])
    for name, mod, kind in pts:
        for key, cond in conds:
            run(cond, name, [(mod, kind, projector(projs[name], key, device))])
    for key, cond in conds:
        run(cond, 'all', [(m, k, projector(projs[n], key, device)) for n, m, k in pts])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(MODELS), required=True)
    ap.add_argument('--conds', nargs='*', default=['radical', 'random', 'scrambled'])
    ap.add_argument('--suffix', default='')
    a = ap.parse_args()
    CONDS, SUFFIX = a.conds, a.suffix
    main(a.model)
