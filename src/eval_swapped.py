"""eval_swapped.py — Evaluate zero-data initializations for held-out characters (zero_shot_inits.py).
Loads the model + the fix's trained rows (results/unk_v3_zs/<m>/mean_cjk_newrows.pt), and for each initialization
variant overwrites the rows of the held-out characters, translates the held-out test sentences that contain at least one
held-out char, and scores (i) name targets whose unknown character is held out, (ii) content-word targets on held-out
chars, (iii) COMET. Paired sentence-level bootstrap vs the 'mean' variant (SE-based p, Holm over the family).
Output: results/unk_v3_zs/<m>/zs_eval.csv, zs_preds_<variant>.json
Usage: PYTHONPATH=src python src/eval_swapped.py --model nllb-600M [--bf16]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import content_words as CW
import name_recovery as N
import unk_embedding_init as U
from analyze_v8 import holm

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--bf16', action='store_true'); ap.add_argument('--suffix', default='')
    a = ap.parse_args()
    out = ROOT / 'results' / f'unk_v3_zs{a.suffix}' / a.model
    cfg = U.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    R = torch.load(out / 'mean_cjk_newrows.pt'); Z = torch.load(out / 'zs_inits.pt')
    H = Z['chars']; Hs = set(H)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    start = R['start']; model.resize_token_embeddings(start + len(R['chars']))
    W = model.get_input_embeddings().weight
    with torch.no_grad():
        W[start:] = R['rows'].to(W)
    newmap = dict(zip(R['chars'], range(start, start + len(R['chars']))))
    hid = torch.tensor([newmap[c] for c in H], device=W.device)
    from heldout_chars import test_pool
    held = test_pool('hant' if 'hant' in a.suffix else 'simp')
    df = held[[bool(Hs & set(z)) for z in held.zh]].reset_index(drop=True)
    names = [N.targets(z, e, Hs) if v != 'yue' else set() for z, e, v in zip(df.zh, df.en, df.variety)]  # no pinyin names for Cantonese
    ced = CW.load_cedict('trad' if 'hant' in a.suffix else 'simp')
    citems = CW.content_items(list(df.zh), list(df.en), Hs, ced=ced)
    from comet import download_model, load_from_checkpoint
    comet = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    res = {}
    for v, rows in Z['inits'].items():
        with torch.no_grad():
            W[hid] = rows.to(W)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
            preds = U.translate(model, tok, list(df.zh), cfg['bos'], newmap)
        sc = np.array(comet.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(df.zh, preds, df.en)],
                                    batch_size=64, gpus=1, progress_bar=False).scores)
        nh = np.array([sum(bool(re.search(rf'\b{re.escape(w)}\b', preds[i])) for w in names[i]) for i in range(len(df))])
        ch = np.array([float(any(CW.gloss_re(g).search(preds[i]) for g in tg)) for i, _, _, tg in citems])
        res[v] = dict(preds=preds, comet=sc, names=nh, content=ch)
        json.dump({'variant': v, 'predictions': preds, 'variety': list(df.variety)}, open(out / f'zs_preds_{v}.json', 'w'), ensure_ascii=False)
        print(v, 'names', nh.sum(), 'content', ch.mean().round(3), 'comet', sc.mean().round(4), flush=True)
    ntot = np.array([len(t) for t in names]); sidx = np.array([i for i, *_ in citems]); us = np.unique(sidx)
    rng = np.random.default_rng(0); bi = rng.integers(0, len(df), (10_000, len(df))); bu = rng.integers(0, len(us), (10_000, len(us)))
    pos = {x: np.where(sidx == x)[0] for x in us}
    rows = []
    for v, r in res.items():
        rows.append(dict(variant=v, metric='names', n=int(ntot.sum()), value=float(r['names'].sum() / ntot.sum())))
        rows.append(dict(variant=v, metric='content', n=len(citems), value=float(r['content'].mean())))
        rows.append(dict(variant=v, metric='comet', n=len(df), value=float(r['comet'].mean())))
        if v == 'mean':
            continue
        d = r['names'] - res['mean']['names']; bm = d[bi].sum(1) / ntot[bi].sum(1); dd = d.sum() / ntot.sum()
        rows.append(dict(variant=f'{v}-mean', metric='names', value=float(dd), p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
        d = r['content'] - res['mean']['content']; per = np.array([d[pos[x]].sum() for x in us]); cnt = np.array([len(pos[x]) for x in us])
        bm = per[bu].sum(1) / cnt[bu].sum(1); dd = d.mean()
        rows.append(dict(variant=f'{v}-mean', metric='content', value=float(dd), p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
        d = r['comet'] - res['mean']['comet']; bm = d[bi].mean(1)
        rows.append(dict(variant=f'{v}-mean', metric='comet', value=float(d.mean()), p=float(2 * norm.sf(abs(d.mean()) / bm.std(ddof=1)))))
    o = pd.DataFrame(rows); t = o.p.notna(); o.loc[t, 'p_holm'] = holm(o.loc[t, 'p'].values)
    o.to_csv(out / 'zs_eval.csv', index=False)
    print(o.round(4).to_string(index=False))
    print('sentences', len(df), 'name targets', int(ntot.sum()), 'content items', len(citems))


if __name__ == '__main__':
    main()
