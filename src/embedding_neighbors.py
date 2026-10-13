"""embedding_neighbors.py — What does a learned row for an unknown character encode? (supporting analysis)
Frozen model, new embeddings only (results/unk_v3_rows/<model>/mean_cjk_newrows.pt). Design fixed before looking:
- Learned change only: delta = row − its initial vector (the shared, norm-rescaled mean_cjk init).
- Anisotropy: every dimension standardized with the mean/std of the model's existing embeddings, then cosine.
- Targets are mean-pooled over their subword tokens. Sound = toneless default pinyin; meaning = FIRST single-char
  CC-CEDICT gloss (non-name, stopwords dropped). Statistic: cos(delta, own target) − cos(delta, a shuffled other
  char's target) (fixed-seed derangement), mean with bootstrap 95% CI over characters.
- Categories: 'content' chars have a common-word gloss in CC-CEDICT; 'name' chars have only surname/proper entries.
- Shape: mean cos(delta, known chars with the same Kangxi radical) and (… sharing only a non-radical component) minus
  cos(delta, random known chars), each with bootstrap CI. Only rows that received training data are used.
Output: results/embedding_neighbors.csv (+ examples json). Usage: PYTHONPATH=src python src/embedding_neighbors.py --model M"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pypinyin import Style, pinyin
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import content_words as CW
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent


def derange(n, seed=0):
    idx = list(range(n)); rng = random.Random(seed)
    while True:
        rng.shuffle(idx)
        if all(i != j for i, j in enumerate(idx)):
            return idx


def boot(d, seed=0):
    d = np.asarray(d); bm = d[np.random.default_rng(seed).integers(0, len(d), (10_000, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


import time
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--rows'); a = ap.parse_args()
    R = torch.load(Path(a.rows) if a.rows else ROOT / 'results' / 'unk_v3_rows' / a.model / 'mean_cjk_newrows.pt')
    cfg = U.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    E = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).get_input_embeddings().weight.detach().float()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    log(f'loaded model, device {dev}')
    mu, sd = E.mean(0), E.std(0).clamp(min=1e-6)
    Z = lambda v: (v - mu) / sd
    init = U.build_inits(E, tok, R['chars'][:1])[0]['mean_cjk'][R['chars'][0]].float()      # shared starting vector
    log('init vector built')
    mined = '\n'.join(json.loads(l)['zh'] for l in open(ROOT / 'data' / 'unk_train_pairs_k50.jsonl', encoding='utf-8'))
    pos = {c: i for i, c in enumerate(R['chars'])}
    mined_set = set(mined)                                            # O(1) membership (was a 10 MB string scan per char)
    chars = [c for c in R['chars'] if c in mined_set]
    log('building D')
    D = torch.nn.functional.normalize(Z(R['rows'][[pos[c] for c in chars]] - init + mu), dim=1)  # standardized learned change
    En = torch.nn.functional.normalize(Z(E), dim=1).to(dev); D = D.to(dev)
    log(f'{len(chars)} trained chars; similarity tensors on {dev}')

    def target_vec(s):
        ids = [i for i in tok(s, add_special_tokens=False)['input_ids'] if i != tok.unk_token_id]
        return torch.nn.functional.normalize(Z(E[ids].mean(0)), dim=0).to(dev) if ids else None

    ced = CW.load_cedict()
    cat = {c: ('content' if ced.get(c) else 'name') for c in chars}
    out = []
    for probe in ['sound', 'meaning']:
        T = {c: target_vec(pinyin(c, style=Style.NORMAL)[0][0]) if probe == 'sound' else (target_vec(ced[c][0]) if ced.get(c) else None) for c in chars}
        for group in ['all', 'name', 'content']:
            cs = [c for c in chars if T[c] is not None and (group == 'all' or cat[c] == group)]
            if len(cs) < 20:
                continue
            Dg = D[[chars.index(c) for c in cs]]; Tg = torch.stack([T[c] for c in cs])
            own = (Dg * Tg).sum(1).cpu().numpy(); perm = derange(len(cs)); shuf = (Dg * Tg[perm]).sum(1).cpu().numpy()
            m, lo, hi = boot(own - shuf)
            out.append(dict(model=a.model, probe=probe, group=group, n=len(cs), own=float(own.mean()), shuffled=float(shuf.mean()),
                            diff=m, ci_lo=lo, ci_hi=hi))
    log('sound/meaning probes done')
    # shape: semantic-radical mates vs non-radical-component mates vs random known chars
    rad = {}
    for l in open(ROOT / 'data' / 'kRSUnicode.txt', encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) == 3 and p[1] == 'kRSUnicode':
            rad[chr(int(p[0][2:], 16))] = p[2].split()[0].split('.')[0].rstrip("'")
    vocab = tok.get_vocab()
    known = {c: i for c in U.cjk_range() if (i := U.char_token_id(tok, vocab, c)) is not None}
    comps = U.load_ids()
    by_rad, by_comp = defaultdict(list), defaultdict(list)
    for c, i in known.items():
        if c in rad:
            by_rad[rad[c]].append(c)
        for p in set(comps.get(c, [])):
            by_comp[p].append(c)
    kid = list(known); rng = np.random.default_rng(0)
    res = defaultdict(list)
    for k, c in enumerate(chars):
        if k % 500 == 0:
            log(f'shape {k}/{len(chars)}')
        sem = set(by_rad.get(rad.get(c), [])) - {c}
        oth = {x for p in set(comps.get(c, [])) for x in by_comp.get(p, [])} - sem - {c}
        rnd = [kid[j] for j in rng.choice(len(kid), size=50, replace=False)]
        cos = lambda xs: (En[[known[x] for x in xs]] @ D[k]).mean().item()
        r = cos(rnd)
        if sem:
            res['semantic_radical'].append(cos(sorted(sem)[:200]) - r)
        if oth:
            res['other_component_only'].append(cos(sorted(oth)[:200]) - r)
    for g, v in res.items():
        m, lo, hi = boot(v)
        out.append(dict(model=a.model, probe='shape', group=g, n=len(v), diff=m, ci_lo=lo, ci_hi=hi))
    ex = {}
    for c in ['赣', '魏', '钰', '篷', '雹', '蚁', '啸', '皂']:
        if c in chars:
            ex[c] = tok.convert_ids_to_tokens((En @ D[chars.index(c)]).topk(8).indices.tolist())
    p = ROOT / 'results' / 'embedding_neighbors.csv'
    prev = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=['model'])
    pd.concat([prev[prev.model != a.model], pd.DataFrame(out)]).to_csv(p, index=False)
    json.dump(ex, open(ROOT / 'results' / f'embedding_neighbors_examples_{a.model}.json', 'w'), ensure_ascii=False, indent=1)
    print(pd.DataFrame(out).round(4).to_string(index=False)); print(json.dumps(ex, ensure_ascii=False))


if __name__ == '__main__':
    main()
