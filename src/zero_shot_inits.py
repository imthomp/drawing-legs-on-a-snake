"""zero_shot_inits.py — Zero-data initializations for held-out unknown characters (heldout_chars.py split).
Builds, for every held-out char, a row in the model's input-embedding space from:
  mean        — shared mean of known CJK embeddings (= what the trained fix leaves them at)
  pinyin      — model's embedding of the toneless pinyin string (mean over subwords)          [sound]
  radical     — IDF-weighted mean over known chars sharing a component (comp_nbrs)            [structure]
  gloss       — model's embedding of the first CC-CEDICT English gloss of the char (mean over subwords) [meaning]
  gloss_pinyin— average of unit gloss and unit pinyin vectors                                  [meaning+sound]
  pred_sound / pred_struct / pred_glyph / pred_all — ridge regression from features to embedding, fit on the TRAINED
               new rows of non-held-out chars (same procedure that produces the fix), applied to held-out chars:
               sound = toneless syllable + tone one-hot; struct = depth-1 IDS components + Kangxi radical (multi-hot);
               glyph = 32x32 FandolSong rendering, PCA-64 (chars missing from the font get zeros; coverage reported)
  shuffled_gloss / shuffled_pinyin — controls: another held-out char's vector (fixed-seed derangement)
Every vector is rescaled to the mean norm of known CJK embeddings (as in build_inits).
Output: results/unk_v3_zs/<model>/zs_inits.pt  {'chars': H, 'inits': {name: tensor[len(H), d]}, 'coverage': {...}}
Usage: PYTHONPATH=src python src/zero_shot_inits.py --model nllb-600M"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pypinyin import Style, pinyin
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import content_words as CW
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
FONT = '/vapps/rhel9/x86_64/texlive/2024/texmf-dist/fonts/opentype/public/fandol/FandolSong-Regular.otf'


def derange(n, seed=0):
    idx = list(range(n)); rng = random.Random(seed)
    while True:
        rng.shuffle(idx)
        if all(i != j for i, j in enumerate(idx)):
            return idx


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--suffix', default=''); a = ap.parse_args()
    out = ROOT / 'results' / f'unk_v3_zs{a.suffix}' / a.model
    R = torch.load(out / 'mean_cjk_newrows.pt')
    H = json.load(open(ROOT / 'data' / f'zs_heldout_chars_{a.model}{a.suffix}.json'))['heldout_chars']
    cfg = U.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    E = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).get_input_embeddings().weight.detach().float()
    vocab = tok.get_vocab()
    known = {c: i for c in U.cjk_range() if (i := U.char_token_id(tok, vocab, c)) is not None}
    target = E[torch.tensor(list(known.values()))].norm(dim=1).mean()
    scale = lambda v: v * (target / v.norm().clamp(min=1e-6))
    base = U.build_inits(E, tok, H)[0]
    pos = {c: i for i, c in enumerate(R['chars'])}
    mined = set(''.join(json.loads(l)['zh'] for l in open(ROOT / 'data' / f'unk_train_pairs_k50_zs_{a.model}{a.suffix}.jsonl', encoding='utf-8')))
    train_chars = [c for c in R['chars'] if c in mined and c not in set(H)]          # rows that were actually trained

    def str_vec(s):
        ids = [i for i in tok(s, add_special_tokens=False)['input_ids'] if i != tok.unk_token_id]
        return E[ids].mean(0) if ids else None

    ced = CW.load_cedict('trad' if 'hant' in a.suffix else 'simp')
    inits, cover = {}, {}
    inits['mean'] = torch.stack([scale(base['mean_cjk'][c]) for c in H])
    inits['pinyin'] = torch.stack([scale(base['pinyin_str'][c]) for c in H])
    inits['radical'] = torch.stack([scale(base['comp_nbrs'][c]) for c in H])
    g = [str_vec(ced[c][0]) if ced.get(c) else None for c in H]
    cover['gloss'] = sum(v is not None for v in g) / len(H)
    inits['gloss'] = torch.stack([scale(v) if v is not None else inits['mean'][k] for k, v in enumerate(g)])
    gp = torch.nn.functional.normalize(inits['gloss'], dim=1) + torch.nn.functional.normalize(inits['pinyin'], dim=1)
    inits['gloss_pinyin'] = torch.stack([scale(v) for v in gp])
    # ---- feature predictors (ridge, fit on trained rows of non-held-out chars) ----
    comps = U.load_ids()
    rad = {}
    for l in open(ROOT / 'data' / 'kRSUnicode.txt', encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) == 3 and p[1] == 'kRSUnicode':
            rad[chr(int(p[0][2:], 16))] = 'R' + p[2].split()[0].split('.')[0].rstrip("'")
    allc = train_chars + H
    sylls = sorted({re.sub(r'[^a-z]', '', pinyin(c, style=Style.NORMAL)[0][0]) for c in allc})
    tones = ['1', '2', '3', '4', '5']
    comp_vocab = sorted({x for c in allc for x in set(comps.get(c, []))} | {rad[c] for c in allc if c in rad})
    ci = {x: i for i, x in enumerate(comp_vocab)}; si = {x: i for i, x in enumerate(sylls)}

    def f_sound(c):
        v = np.zeros(len(sylls) + 5)
        py = pinyin(c, style=Style.TONE3)[0][0]
        v[si[re.sub(r'[^a-z]', '', py)]] = 1
        t = py[-1] if py[-1] in '1234' else '5'
        v[len(sylls) + tones.index(t)] = 1
        return v

    def f_struct(c):
        v = np.zeros(len(comp_vocab))
        for x in set(comps.get(c, [])) | ({rad[c]} if c in rad else set()):
            if x in ci:
                v[ci[x]] = 1
        return v

    font = ImageFont.truetype(FONT, 28)
    from fontTools.ttLib import TTFont
    cmap = TTFont(FONT).getBestCmap()

    def glyph(c):
        if ord(c) not in cmap:
            return None
        im = Image.new('L', (32, 32), 0); ImageDraw.Draw(im).text((2, 0), c, fill=255, font=font)
        return np.asarray(im, dtype=np.float32).ravel() / 255.0
    G = [glyph(c) for c in allc]
    cover['glyph_train'] = float(np.mean([x is not None for x in G[:len(train_chars)]]))
    cover['glyph_heldout'] = float(np.mean([x is not None for x in G[len(train_chars):]]))
    Gm = np.stack([x if x is not None else np.zeros(1024, np.float32) for x in G])
    pca = PCA(64, random_state=0).fit(Gm[:len(train_chars)])
    Gp = pca.transform(Gm); Gp[[x is None for x in G]] = 0
    # extra structure baselines: depth-2 components; stroke features (total strokes, residual strokes, radical)
    def comps2(c):
        d1 = set(comps.get(c, []))
        return d1 | {y for x in d1 for y in comps.get(x, [])}
    comp2_vocab = sorted({x for c in allc for x in comps2(c)}); c2i = {x: i for i, x in enumerate(comp2_vocab)}
    def f_struct2(c):
        v = np.zeros(len(comp2_vocab) + len(comp_vocab))
        for x in comps2(c):
            v[c2i[x]] = 1
        v[len(comp2_vocab):] = f_struct(c)
        return v
    total = {}
    for l in open(ROOT / 'data' / 'kTotalStrokes.txt', encoding='utf-8'):
        p_ = l.rstrip('\n').split('\t')
        if len(p_) == 3:
            total[chr(int(p_[0][2:], 16))] = int(p_[2].split()[0])
    rs = {}
    for l in open(ROOT / 'data' / 'kRSUnicode.txt', encoding='utf-8'):
        p_ = l.rstrip('\n').split('\t')
        if len(p_) == 3 and p_[1] == 'kRSUnicode':
            rr_, st_ = p_[2].split()[0].split('.')
            rs[chr(int(p_[0][2:], 16))] = int(st_)
    def f_stroke(c):
        v = np.zeros(40 + 30 + 1)
        v[min(total.get(c, 0), 39)] = 1; v[40 + min(rs.get(c, 0), 29)] = 1; v[70] = total.get(c, 0) / 30
        return np.concatenate([v, f_struct(c)[[ci[x] for x in comp_vocab if x.startswith('R')]]])
    F = {'sound': np.stack([f_sound(c) for c in allc]), 'struct': np.stack([f_struct(c) for c in allc]), 'glyph': Gp}
    F['struct2'] = np.stack([f_struct2(c) for c in allc]); F['stroke'] = np.stack([f_stroke(c) for c in allc])
    F['all'] = np.concatenate([F['sound'], F['struct'], F['glyph']], 1)
    Y = R['rows'][[pos[c] for c in train_chars]].numpy()
    mu = Y.mean(0)
    n = len(train_chars)
    fit_stats = {}
    for name, X in F.items():
        rr = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(X[:n], Y - mu)
        P = torch.tensor(rr.predict(X[n:]) + mu, dtype=torch.float32)
        inits[f'pred_{name}'] = torch.stack([scale(v) for v in P])
        fit_stats[name] = dict(alpha=float(rr.alpha_), r2_train=float(rr.score(X[:n], Y - mu)))
    # ---- mapped priors: learn a linear map from a prior vector (gloss / pinyin string embedding) to the CHARACTER
    # embedding, fitted on known chars that have both (WECHSEL/Procrustes-style alignment), then apply to held-out chars.
    kc = [c for c in known if ced.get(c)]
    Yk = E[torch.tensor([known[c] for c in kc])].numpy()
    for prior, fn in [('gloss', lambda c: str_vec(ced[c][0]) if ced.get(c) else None),
                      ('pinyin', lambda c: str_vec(pinyin(c, style=Style.NORMAL)[0][0]))]:
        Xk = [fn(c) for c in kc]; ok = [k for k, x in enumerate(Xk) if x is not None]
        Xk = np.stack([Xk[k].numpy() for k in ok]); Yk_ = Yk[ok]
        rr = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(Xk, Yk_)
        Xh = [fn(c) for c in H]
        P = [torch.tensor(rr.predict(x.numpy()[None])[0], dtype=torch.float32) if x is not None else None for x in Xh]
        inits[f'{prior}_mapped'] = torch.stack([scale(v) if v is not None else inits['mean'][k] for k, v in enumerate(P)])
        fit_stats[f'{prior}_mapped'] = dict(alpha=float(rr.alpha_), r2_train=float(rr.score(Xk, Yk_)), n_fit=len(ok))
    gm = torch.nn.functional.normalize(inits['gloss_mapped'], dim=1) + torch.nn.functional.normalize(inits['pinyin'], dim=1)
    inits['gloss_mapped_pinyin'] = torch.stack([scale(v) for v in gm])
    # weighted (2:1) and per-character choice: pinyin for chars whose CC-CEDICT entries are all names/surnames
    # (load_cedict drops those, so ced.get(c) is empty), mapped gloss otherwise; chars absent from CC-CEDICT -> pinyin
    gw = 2 * torch.nn.functional.normalize(inits['gloss_mapped'], dim=1) + torch.nn.functional.normalize(inits['pinyin'], dim=1)
    inits['gloss_mapped2_pinyin1'] = torch.stack([scale(v) for v in gw])
    inits['perchar'] = torch.stack([inits['gloss_mapped'][k] if ced.get(c) else inits['pinyin'][k] for k, c in enumerate(H)])
    cover['perchar_gloss_share'] = float(np.mean([bool(ced.get(c)) for c in H]))
    d = derange(len(H))
    inits['shuffled_gloss'] = inits['gloss'][d]
    inits['shuffled_pinyin'] = inits['pinyin'][d]
    inits['shuffled_gloss_mapped'] = inits['gloss_mapped'][d]
    torch.save({'chars': H, 'inits': inits, 'coverage': cover, 'fit': fit_stats, 'n_train_rows': n}, out / 'zs_inits.pt')
    print('held out', len(H), 'train rows', n, 'coverage', cover, 'fit', json.dumps(fit_stats))


if __name__ == '__main__':
    main()
