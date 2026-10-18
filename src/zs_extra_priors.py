"""zs_extra_priors.py — Linguistically targeted structure priors for the zero-data held-out characters (reviewer request):
Most characters are phono-semantic compounds: one component (the semantic radical) cues meaning, another (the phonetic
component) cues sound. The IDF "radical" prior mixes both. Here they are separated:
  phon_series  mean of known characters that contain the character's phonetic component (its phonetic series, e.g.
               for 鹏: 朋 棚 崩 ...), i.e. sound read off the structure
  phon_comp    the model's embedding of the phonetic component itself, when it is a known character (鹏 -> 朋)
  sem_radical  mean of known characters with the same Kangxi radical (Unihan kRSUnicode), i.e. meaning class only
Phonetic component: among the character's depth-1 IDS components (data/ids.txt), the one whose pinyin reading (toneless,
any heteronym) equals the character's, else the one with the same final (rime), else the same initial (onset); none -> the prior falls back to the
mean (coverage reported). Every vector is rescaled to the mean norm of known CJK embeddings, as in zero_shot_inits.py.
The held-out rows are swapped in the trained zero-data fix and the held-out-character sentences translated; outputs go to
results/unk_v3_zs/<model>/zs_preds_<prior>.json for llm_word_judge.py, coverage to zs_extra_priors.json.
Usage: PYTHONPATH=src python src/zs_extra_priors.py --model nllb-600M [--bf16]"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from pypinyin import Style, pinyin
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
INITIALS = ('zh', 'ch', 'sh', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x', 'r', 'z', 'c', 's', 'y', 'w')


def readings(c): return {re.sub(r'[^a-z]', '', r.replace('ü', 'v')) for r in pinyin(c, style=Style.NORMAL, heteronym=True)[0]} - {''}
def final(s):
    for i in INITIALS:
        if s.startswith(i) and len(s) > len(i): return s[len(i):]
    return s


def phonetic_component(c, comps):
    parts = [p for p in comps.get(c, []) if '㐀' <= p <= '鿿']
    rc = readings(c)
    exact = [p for p in parts if readings(p) & rc]
    if exact: return exact[0], 'exact'
    rime = [p for p in parts if {final(x) for x in readings(p)} & {final(x) for x in rc}]
    if rime: return rime[0], 'rime'
    onset = lambda x: x[:len(x) - len(final(x))]
    ons = [p for p in parts if {onset(x) for x in readings(p)} & {onset(x) for x in rc} - {''}]
    return (ons[0], 'onset') if ons else (None, None)


def kangxi():
    R = {}
    for l in open(ROOT / 'data' / 'kRSUnicode.txt', encoding='utf-8'):
        if l.startswith('#') or 'kRSUnicode' not in l: continue
        cp, _, v = l.rstrip('\n').split('\t')
        R[chr(int(cp[2:], 16))] = int(re.match(r'(\d+)', v.split()[0]).group(1))
    return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--bf16', action='store_true'); a = ap.parse_args()
    out = ROOT / 'results' / 'unk_v3_zs' / a.model
    cfg = U.MODELS[a.model]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    E0 = model.get_input_embeddings().weight.detach().float().cpu()
    vocab = tok.get_vocab()
    known = {c: i for c in U.cjk_range() if (i := U.char_token_id(tok, vocab, c)) is not None}
    tnorm = E0[torch.tensor(list(known.values()))].norm(dim=1).mean()
    scale = lambda v: v * (tnorm / v.norm().clamp(min=1e-6))
    mean = scale(E0[torch.tensor(list(known.values()))].mean(0))
    comps, kx = U.load_ids(), kangxi()
    series = defaultdict(list); byrad = defaultdict(list)
    for d in known:
        for p in set(comps.get(d, [])): series[p].append(d)
        if d in kx: byrad[kx[d]].append(d)
    Z = torch.load(out / 'zs_inits.pt'); H = Z['chars']
    I = {'phon_series': [], 'phon_comp': [], 'sem_radical': []}; cov = defaultdict(int); kinds = defaultdict(int)
    for c in H:
        p, kind = phonetic_component(c, comps); kinds[kind] += 1
        mem = [d for d in series.get(p, []) if d != c] if p else []
        I['phon_series'].append(scale(E0[[known[d] for d in mem]].mean(0)) if mem else mean); cov['phon_series'] += bool(mem)
        I['phon_comp'].append(scale(E0[known[p]]) if p in known else mean); cov['phon_comp'] += p in known
        rm = [d for d in byrad.get(kx.get(c), []) if d != c]
        I['sem_radical'].append(scale(E0[[known[d] for d in rm]].mean(0)) if rm else mean); cov['sem_radical'] += bool(rm)
    json.dump(dict(n=len(H), coverage={k: v / len(H) for k, v in cov.items()}, phonetic_match={str(k): v for k, v in kinds.items()}),
              open(out / 'zs_extra_priors.json', 'w'), indent=1)
    print('coverage', {k: round(v / len(H), 3) for k, v in cov.items()}, dict(kinds), flush=True)
    R = torch.load(out / 'mean_cjk_newrows.pt'); start = R['start']
    model.resize_token_embeddings(start + len(R['chars'])); W = model.get_input_embeddings().weight
    with torch.no_grad(): W[start:] = R['rows'].to(W)
    newmap = dict(zip(R['chars'], range(start, start + len(R['chars']))))
    hid = torch.tensor([newmap[c] for c in H], device=W.device); Hs = set(H)
    from heldout_chars import test_pool
    held = test_pool('simp'); df = held[[bool(Hs & set(z)) for z in held.zh]].reset_index(drop=True)
    ref = json.load(open(out / 'zs_preds_mean.json'))['predictions']; assert len(ref) == len(df)
    for v, rows in I.items():
        with torch.no_grad(): W[hid] = torch.stack(rows).to(W)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
            preds = U.translate(model, tok, list(df.zh), cfg['bos'], newmap)
        json.dump({'variant': v, 'predictions': preds}, open(out / f'zs_preds_{v}.json', 'w'), ensure_ascii=False)
        print(v, 'done', flush=True)
    with torch.no_grad(): W[hid] = Z['inits']['mean'].to(W)  # sanity: mean init reproduces the stored predictions
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
        chk = U.translate(model, tok, list(df.zh[:50]), cfg['bos'], newmap)
    print('mean-init reproduction on 50 sentences:', sum(x == y for x, y in zip(chk, ref[:50])), '/ 50', flush=True)


if __name__ == '__main__':
    main()
