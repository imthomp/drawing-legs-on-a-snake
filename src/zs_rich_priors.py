"""zs_rich_priors.py — Stronger meaning priors for characters with no training data (main-track push, method B).
Baseline is the mapped gloss: ridge from the mean STATIC subword embedding of the first CC-CEDICT gloss to the character
embedding, fit on known characters. Here the meaning source and the map are both upgraded:
  meaning source  first gloss | full entry (all non-name glosses joined) | LLM definition (data/llm_defs.json)
  encoding        static (mean of the model's input embeddings of the subwords) | contextual (mean of the model's own
                  ENCODER states for the English text, src_lang eng_Latn)
  map             ridge | MLP (one hidden layer, early stopping) | joint ridge over concatenated encodings
Combinations: weighted 2:1 with pinyin (as in the paper); variant stacking (copy a known variant's row where one exists,
else the prior). Every prior is rescaled to the mean known-CJK norm. Reports 5-fold CV R^2 of each map on known
characters. Held-out rows are swapped in the trained zero-data fix and the held-out sentences translated; predictions
go to results/unk_v3_zs/<model>/zs_preds_<prior>.json, stats to zs_rich_priors.json.
Usage: PYTHONPATH=src python src/zs_rich_priors.py --model nllb-600M [--bf16]  (precision must match the zs eval)"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import content_words as CW
import unk_embedding_init as U
from prior_math import combine_meaning_pinyin, rescale_row, stack_variant_rows

ROOT = Path(__file__).resolve().parent.parent
ONLY_STRUCT = False
ALPHAS = np.logspace(-1, 5, 13)


def mlp_fit_predict(X, Y, Xt, seed=0):
    """One-hidden-layer MLP (1024, GELU, dropout 0.1), AdamW, MSE on centered targets, early stopping on 10% held out.
    Returns predictions for Xt and the validation R^2."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6; ym = Y.mean(0)
    Xn, Xtn, Yc = (X - mu) / sd, (Xt - mu) / sd, Y - ym
    idx = rng.permutation(len(X)); nv = len(X) // 10; va, tr = idx[:nv], idx[nv:]
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 1024), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(1024, Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    Xt_, Yt_ = torch.tensor(Xn[tr], dtype=torch.float32), torch.tensor(Yc[tr], dtype=torch.float32)
    Xv_, Yv_ = torch.tensor(Xn[va], dtype=torch.float32), torch.tensor(Yc[va], dtype=torch.float32)
    best, state, bad = 1e9, None, 0
    for ep in range(300):
        net.train(); perm = torch.randperm(len(Xt_))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]; opt.zero_grad(); torch.nn.functional.mse_loss(net(Xt_[b]), Yt_[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = torch.nn.functional.mse_loss(net(Xv_), Yv_).item()
        if v < best - 1e-6: best, state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 15: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        pv = net(Xv_).numpy(); pt = net(torch.tensor(Xtn, dtype=torch.float32)).numpy()
    r2 = 1 - ((pv - Yc[va]) ** 2).sum() / ((Yc[va] - Yc[va].mean(0)) ** 2).sum()
    return pt + ym, float(r2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--bf16', action='store_true'); ap.add_argument('--suffix', default=''); ap.add_argument('--only', nargs='*', default=None); ap.add_argument('--save_inits', nargs='*', default=None, help='also save these priors (rows for the held-out chars) to zs_rich_inits.pt, for --init_override'); a = ap.parse_args()
    global ONLY_STRUCT; ONLY_STRUCT = bool(a.only)
    out = ROOT / 'results' / f'unk_v3_zs{a.suffix}' / a.model
    cfg = U.MODELS[a.model]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    E0 = model.get_input_embeddings().weight.detach().float().cpu()
    vocab = tok.get_vocab(); known = {c: i for c in U.cjk_range() if (i := U.char_token_id(tok, vocab, c)) is not None}
    Z = torch.load(out / 'zs_inits.pt'); H = Z['chars']
    ced = CW.load_cedict()
    defs = json.load(open(ROOT / 'data' / 'llm_defs.json')) if (ROOT / 'data' / 'llm_defs.json').exists() else {}
    fit = [c for c in known if ced.get(c)]
    texts = {'first': lambda c: ced[c][0] if ced.get(c) else None, 'full': lambda c: '; '.join(ced[c]) if ced.get(c) else None,
             'def': lambda c: defs.get(c)}
    etok = AutoTokenizer.from_pretrained(cfg['id'], src_lang='eng_Latn')

    def static(s):
        ids = [i for i in tok(s, add_special_tokens=False)['input_ids'] if i != tok.unk_token_id]
        return E0[ids].mean(0).numpy() if ids else None

    @torch.no_grad()
    def contextual(strs):
        res = []
        for i in range(0, len(strs), 64):
            b = etok(strs[i:i + 64], return_tensors='pt', padding=True, truncation=True, max_length=64).to('cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
                h = model.get_encoder()(input_ids=b['input_ids'], attention_mask=b['attention_mask']).last_hidden_state.float()
            m = b['attention_mask'].unsqueeze(-1).float(); m[:, 0] = 0  # drop the language tag
            res += list(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        return res

    feats, stats = {}, {}
    for src, fn in texts.items():
        if src == 'def' and not defs: continue
        allc = fit + H; txt = [fn(c) for c in allc]
        ok = [k for k, t in enumerate(txt) if t]
        st = {k: static(txt[k]) for k in ok}; ok = [k for k in ok if st[k] is not None]
        cx = dict(zip(ok, contextual([txt[k] for k in ok])))
        feats[f'{src}_static'] = {allc[k]: st[k] for k in ok}; feats[f'{src}_ctx'] = {allc[k]: cx[k] for k in ok}
    tnorm = E0[torch.tensor(list(known.values()))].norm(dim=1).mean().item()
    scale = lambda v: torch.tensor(rescale_row(v, tnorm), dtype=torch.float32)
    mean_init = Z['inits']['mean']
    I = {}

    def fit_map(name, fset, mapper='ridge'):
        fc = [c for c in fit if all(c in feats[f] for f in fset)]
        X = np.stack([np.concatenate([feats[f][c] for f in fset]) for c in fc]); Y = E0[[known[c] for c in fc]].numpy()
        ht = [k for k, c in enumerate(H) if all(c in feats[f] for f in fset)]
        Xt = np.stack([np.concatenate([feats[f][H[k]] for f in fset]) for k in ht]) if ht else np.zeros((0, X.shape[1]))
        if mapper == 'ridge':
            rr = RidgeCV(alphas=ALPHAS).fit(X, Y); P = rr.predict(Xt) if len(ht) else []
            r2 = float(np.mean(cross_val_score(RidgeCV(alphas=ALPHAS), X, Y, cv=KFold(5, shuffle=True, random_state=0), scoring='r2')))
        else:
            P, r2 = mlp_fit_predict(X, Y, Xt)
        rows = mean_init.clone()
        for j, k in enumerate(ht): rows[k] = scale(P[j])
        I[name] = rows; stats[name] = dict(features=fset, mapper=mapper, n_fit=len(fc), coverage=len(ht) / len(H), cv_r2=r2)
        print(name, stats[name], flush=True)

    # structure given the same upgrade as meaning: the dictionary glosses of the character's COMPONENTS, read by the encoder
    comps = U.load_ids()
    ctext = lambda c: '; '.join(ced[p][0] for p in comps.get(c, []) if ced.get(p)) or None
    allc = fit + H; ct = [ctext(c) for c in allc]; okc = [k for k, t in enumerate(ct) if t]
    cxc = dict(zip(okc, contextual([ct[k] for k in okc]))); feats['comp_ctx'] = {allc[k]: cxc[k] for k in okc}
    if ONLY_STRUCT:
        fit_map('comp_meaning_ctx', ['comp_ctx'])
    else:
        fit_map('comp_meaning_ctx', ['comp_ctx'])
    fit_map('gm_first_static', ['first_static'])  # = the paper's mapped gloss (recomputed)
    fit_map('gm_full_static', ['full_static'])
    fit_map('gm_first_ctx', ['first_ctx'])
    fit_map('gm_full_ctx', ['full_ctx'])
    fit_map('gm_full_ctx_mlp', ['full_ctx'], 'mlp')
    if defs:
        fit_map('gm_def_static', ['def_static']); fit_map('gm_def_ctx', ['def_ctx'])
        fit_map('gm_joint', ['full_static', 'full_ctx', 'def_ctx'])
    else:
        fit_map('gm_joint', ['full_static', 'full_ctx'])
    py = Z['inits']['pinyin']
    for b in ['gm_joint', 'gm_full_ctx']:
        I[f'{b}_py'] = torch.stack([scale(v.numpy()) for v in combine_meaning_pinyin(I[b], py)])
    # pre-registered (notes/prereg_trained_map.md): the same full-entry encoder map, fit on the TRAINED new rows of the
    # zero-data run (rows that moved from the mean init; held-out characters excluded) instead of known pretrained rows
    Rn = torch.load(out / 'mean_cjk_newrows.pt'); m0 = mean_init[0]; Hs_ = set(H)
    tr = {c: Rn['rows'][k].float() for k, c in enumerate(Rn['chars']) if c not in Hs_ and ced.get(c) and (Rn['rows'][k].float() - m0).norm() > 1e-3}
    tc = sorted(tr); Xtr = np.stack(contextual([texts['full'](c) for c in tc])); Ytr = torch.stack([tr[c] for c in tc]).numpy()
    rnorm = float(np.linalg.norm(Ytr, axis=1).mean()); rscale = lambda v: torch.tensor(rescale_row(v, rnorm), dtype=torch.float32)
    rr = RidgeCV(alphas=ALPHAS).fit(Xtr, Ytr)
    r2 = float(np.mean(cross_val_score(RidgeCV(alphas=ALPHAS), Xtr, Ytr, cv=KFold(5, shuffle=True, random_state=0), scoring='r2')))
    ht = [k for k, c in enumerate(H) if c in feats['full_ctx']]; P = rr.predict(np.stack([feats['full_ctx'][H[k]] for k in ht]))
    mrow = mean_init.clone(); hmask = torch.zeros(len(H), dtype=torch.bool)
    for j, k in enumerate(ht): mrow[k] = rscale(P[j]); hmask[k] = True
    comb = combine_meaning_pinyin(mrow, py); rows = mean_init.clone()
    for k in range(len(H)):
        if hmask[k]: rows[k] = rscale(comb[k].numpy())
    I['tr_full_ctx_py'] = rows
    stats['tr_full_ctx_py'] = dict(features=['full_ctx'], mapper='ridge', target='trained new rows', n_fit=len(tc), coverage=len(ht) / len(H), cv_r2=r2, target_norm=rnorm)
    print('tr_full_ctx_py', stats['tr_full_ctx_py'], flush=True)
    var = U.load_variants()
    vrow = {k: E0[known[v]] for k, c in enumerate(H) for v in [next((x for x in var.get(c, []) if x != c and x in known), None)] if v}
    for b in ['gm_joint_py']:
        rows = stack_variant_rows(I[b].numpy(), {k: r.numpy() for k, r in vrow.items()}, tnorm)
        I[f'{b}_var'] = torch.tensor(rows, dtype=torch.float32)
    stats['variant_coverage'] = len(vrow) / len(H)
    if a.save_inits:  # e.g. gm_full_ctx_py, so training can start held-out rows from the prior (train_unk_embeddings --init_override)
        torch.save({'chars': H, 'inits': {k: I[k] for k in a.save_inits}}, out / 'zs_rich_inits.pt')
        print('saved', a.save_inits, 'to', out / 'zs_rich_inits.pt', flush=True)
    prev = json.load(open(out / 'zs_rich_priors.json')) if (out / 'zs_rich_priors.json').exists() else {}
    json.dump(prev | stats, open(out / 'zs_rich_priors.json', 'w'), indent=1)
    R = torch.load(out / 'mean_cjk_newrows.pt'); start = R['start']
    model.resize_token_embeddings(start + len(R['chars'])); W = model.get_input_embeddings().weight
    with torch.no_grad(): W[start:] = R['rows'].to(W)
    newmap = dict(zip(R['chars'], range(start, start + len(R['chars'])))); hid = torch.tensor([newmap[c] for c in H], device=W.device); Hs = set(H)
    from heldout_chars import test_pool
    held = test_pool('simp'); df = held[[bool(Hs & set(z)) for z in held.zh]].reset_index(drop=True)
    ref = json.load(open(out / 'zs_preds_mean.json'))['predictions']
    with torch.no_grad(): W[hid] = mean_init.to(W)
    # reproduction check on whole batches of 32, as eval_swapped translated them (a ragged last batch changes padding,
    # which flips a few greedy outputs in bf16: 44/50 on a seed run, 2026-12-10); 90% must match
    NCHK = min(64, len(df))
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16): chk = U.translate(model, tok, list(df.zh[:NCHK]), cfg['bos'], newmap)
    nrep = sum(x == y for x, y in zip(chk, ref[:NCHK])); print('mean-init reproduction', nrep, '/', NCHK, flush=True)
    assert nrep >= 0.9 * NCHK, 'precision does not match the original zero-data evaluation'
    for v, rows in I.items():
        if a.only and v not in a.only: continue
        with torch.no_grad(): W[hid] = rows.to(W)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16): preds = U.translate(model, tok, list(df.zh), cfg['bos'], newmap)
        json.dump({'variant': v, 'predictions': preds}, open(out / f'zs_preds_{v}.json', 'w'), ensure_ascii=False); print(v, 'done', flush=True)


if __name__ == '__main__':
    main()
