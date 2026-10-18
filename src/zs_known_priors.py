"""zs_known_priors.py — Fair-comparison control for the zero-data structure priors (neutral review, weakness 3): fit the
structure-feature ridge regressions on KNOWN characters' pretrained embeddings, exactly as the mapped-gloss prior is fit
(zero_shot_inits.py fits pred_* on the trained rows of other new characters instead). Features as in zero_shot_inits.py:
  struct  depth-1 IDS components + Kangxi radical (multi-hot)
  stroke  total strokes, residual strokes, Kangxi radical
  glyph   32x32 FandolSong rendering, PCA-64 (fit on known chars)
Also gloss_nbrs (FOCUS-style: softmax(sim/0.1)-weighted mean of the 10 known characters whose gloss embeddings are
closest to the held-out character's gloss embedding) and variant_copy: the pretrained row of a Unihan variant the model knows (traditional/simplified/semantic/z-variant),
else the mean. Each prior is rescaled to the mean known-CJK norm. Reports 5-fold cross-validated R^2 on known characters
(for the mapped gloss too, for comparison). Held-out rows are swapped in the trained zero-data fix; predictions go to
results/unk_v3_zs/<model>/zs_preds_<prior>.json; stats to zs_known_priors.json.
Usage: PYTHONPATH=src python src/zs_known_priors.py --model nllb-600M [--bf16]  (match the original zs eval precision)"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import content_words as CW
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
ONLY = None
FONT = re.search(r"^FONT = (.+)$", (ROOT / 'src' / 'zero_shot_inits.py').read_text(), re.M)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--bf16', action='store_true'); ap.add_argument('--only', nargs='*', default=None); a = ap.parse_args()
    global ONLY; ONLY = a.only
    out = ROOT / 'results' / 'unk_v3_zs' / a.model
    cfg = U.MODELS[a.model]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    E0 = model.get_input_embeddings().weight.detach().float().cpu()
    vocab = tok.get_vocab()
    known = {c: i for c in U.cjk_range() if (i := U.char_token_id(tok, vocab, c)) is not None}
    kc = list(known); Yk = E0[torch.tensor([known[c] for c in kc])].numpy(); mu = Yk.mean(0)
    tnorm = np.linalg.norm(Yk, axis=1).mean()
    scale = lambda v: torch.tensor(v * (tnorm / max(np.linalg.norm(v), 1e-6)), dtype=torch.float32)
    Z = torch.load(out / 'zs_inits.pt'); H = Z['chars']
    comps = U.load_ids(); rad, total, rs = {}, {}, {}
    for l in open(ROOT / 'data' / 'kRSUnicode.txt', encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) == 3 and p[1] == 'kRSUnicode':
            c = chr(int(p[0][2:], 16)); f = p[2].split()[0]; rad[c] = 'R' + f.split('.')[0].rstrip("'"); rs[c] = int(f.split('.')[1])
    for l in open(ROOT / 'data' / 'kTotalStrokes.txt', encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) == 3: total[chr(int(p[0][2:], 16))] = int(p[2].split()[0])
    allc = kc + H
    vocab_c = sorted({x for c in allc for x in set(comps.get(c, []))} | {rad[c] for c in allc if c in rad}); ci = {x: i for i, x in enumerate(vocab_c)}
    def f_struct(c):
        v = np.zeros(len(vocab_c))
        for x in set(comps.get(c, [])) | ({rad[c]} if c in rad else set()): v[ci[x]] = 1
        return v
    radcols = [ci[x] for x in vocab_c if x.startswith('R')]
    def f_stroke(c):
        v = np.zeros(71); v[min(total.get(c, 0), 39)] = 1; v[40 + min(rs.get(c, 0), 29)] = 1; v[70] = total.get(c, 0) / 30
        return np.concatenate([v, f_struct(c)[radcols]])
    font_path = eval(FONT.group(1)) if FONT else 'FandolSong-Regular.otf'
    font = ImageFont.truetype(font_path, 28)
    from fontTools.ttLib import TTFont
    cmap = TTFont(font_path).getBestCmap()
    def glyph(c):
        if ord(c) not in cmap: return np.zeros(1024, np.float32)
        im = Image.new('L', (32, 32), 0); ImageDraw.Draw(im).text((2, 0), c, fill=255, font=font)
        return np.asarray(im, dtype=np.float32).ravel() / 255.0
    G = np.stack([glyph(c) for c in allc]); Gp = PCA(64, random_state=0).fit(G[:len(kc)]).transform(G)
    F = {'struct': np.stack([f_struct(c) for c in allc]), 'stroke': np.stack([f_stroke(c) for c in allc]), 'glyph': Gp}
    ced = CW.load_cedict()
    def str_vec(s):
        ids = [i for i in tok(s, add_special_tokens=False)['input_ids'] if i != tok.unk_token_id]
        return E0[ids].mean(0).numpy() if ids else None
    gk = [(k, str_vec(ced[c][0])) for k, c in enumerate(kc) if ced.get(c)]; gk = [(k, x) for k, x in gk if x is not None]
    F_gloss_X = np.stack([x for _, x in gk]); F_gloss_Y = Yk[[k for k, _ in gk]]
    stats, I = {}, {}
    alphas = np.logspace(-1, 5, 13)
    for name, X in F.items():
        rr = RidgeCV(alphas=alphas).fit(X[:len(kc)], Yk - mu)
        stats[name] = dict(alpha=float(rr.alpha_), cv_r2=float(np.mean(cross_val_score(RidgeCV(alphas=alphas), X[:len(kc)], Yk - mu, cv=5, scoring='r2'))))
        I[f'{name}_known'] = torch.stack([scale(v) for v in rr.predict(X[len(kc):]) + mu])
    stats['gloss'] = dict(cv_r2=float(np.mean(cross_val_score(RidgeCV(alphas=alphas), F_gloss_X, F_gloss_Y - F_gloss_Y.mean(0), cv=5, scoring='r2'))))
    # FOCUS-style: similarity-weighted mean of known characters whose glosses are closest to the held-out character's gloss
    gkc = [kc[k] for k, _ in gk]; GK = torch.tensor(F_gloss_X); GKn = torch.nn.functional.normalize(GK, dim=1)
    gn = []
    for c in H:
        x = str_vec(ced[c][0]) if ced.get(c) else None
        if x is None: gn.append(scale(mu)); continue
        sim = GKn @ torch.nn.functional.normalize(torch.tensor(x), dim=0)
        top = sim.topk(10); w = torch.softmax(top.values / 0.1, 0)
        gn.append(scale((w[:, None] * E0[[known[gkc[i]] for i in top.indices.tolist()]]).sum(0).numpy()))
    I['gloss_nbrs'] = torch.stack(gn)
    var = U.load_variants(); mean = scale(mu); vc = []; cov = 0
    for c in H:
        k = [v for v in var.get(c, []) if v != c and v in known]
        vc.append(scale(E0[known[k[0]]].numpy()) if k else mean); cov += bool(k)
    I['variant_copy'] = torch.stack(vc); stats['variant_coverage'] = cov / len(H)
    print(json.dumps(stats), flush=True); json.dump(stats, open(out / 'zs_known_priors.json', 'w'), indent=1)
    R = torch.load(out / 'mean_cjk_newrows.pt'); start = R['start']
    model.resize_token_embeddings(start + len(R['chars'])); W = model.get_input_embeddings().weight
    with torch.no_grad(): W[start:] = R['rows'].to(W)
    newmap = dict(zip(R['chars'], range(start, start + len(R['chars'])))); hid = torch.tensor([newmap[c] for c in H], device=W.device); Hs = set(H)
    from heldout_chars import test_pool
    held = test_pool('simp'); df = held[[bool(Hs & set(z)) for z in held.zh]].reset_index(drop=True)
    ref = json.load(open(out / 'zs_preds_mean.json'))['predictions']
    with torch.no_grad(): W[hid] = Z['inits']['mean'].to(W)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16): chk = U.translate(model, tok, list(df.zh[:50]), cfg['bos'], newmap)
    nrep = sum(x == y for x, y in zip(chk, ref[:50])); print('mean-init reproduction', nrep, '/ 50', flush=True)
    assert nrep >= 45, 'precision does not match the original zero-data evaluation (use --bf16 iff the original run did)'
    for v, rows in I.items():
        if ONLY and v not in ONLY: continue
        with torch.no_grad(): W[hid] = rows.to(W)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16): preds = U.translate(model, tok, list(df.zh), cfg['bos'], newmap)
        json.dump({'variant': v, 'predictions': preds}, open(out / f'zs_preds_{v}.json', 'w'), ensure_ascii=False); print(v, 'done', flush=True)


if __name__ == '__main__':
    main()
