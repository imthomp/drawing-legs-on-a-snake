"""forget_pilot.py — Paper B pilot: does a dictionary prior (mapped gloss + reading) generalize beyond Chinese-on-NLLB?

Protocol ("forgetting"): choose a set F of characters the model KNOWS, and make it forget them by replacing each one, in
every source sentence (training and test), with a distinct placeholder: a rare CJK Extension-A character that the model
maps to <unk> and that never occurs in the data. The existing vocabulary-extension code path then gives each placeholder
a new embedding row (exactly as for genuinely unknown characters). A random 30% of F (H) has every training pair
removed; the rest (F minus H) is trained with up to K mined pairs (frozen model, new rows only, mean init). At test time
the rows of H are swapped for each initialization and the test sentences containing an H character are translated.
Because the characters were known, the model's ORIGINAL embedding of each one is available as an oracle.

Settings: zh-nllb (NLLB-600M; validates the protocol against the real-OOV results), zh-madlad (MADLAD-400 3B; other model
family), ja-nllb (Japanese FLORES+ on NLLB-600M; KANJIDIC2 meanings and readings).
Initializations for H (all rescaled to the mean norm of known CJK rows, as in zero_shot_inits.py):
  mean | oracle (original row, unscaled) | reading (model's embedding of the romanized reading) | gloss_mapped (ridge
  from the model's embedding of the first dictionary gloss to the char embedding, fit on known chars outside F) |
  gloss_mapped_reading (equal sum of unit vectors) | weighted (2:1) | radical (IDF-weighted mean of known chars outside F
  sharing a component) | shuffled_gloss_mapped (derangement control). ja-nllb adds reading_kun / weighted_kun.

Subcommands (PYTHONPATH=src):
  prepare SETTING   corpus pass (counts + reservoir), choose F/H, write data/forget/<setting>/{meta.json,train.jsonl,test.jsonl}
  train SETTING     train new rows (frozen model) on train.jsonl; save rows
  eval SETTING      build inits for H, translate the H-sentences with each, write preds_<init>.json
  judge SETTING     Qwen2.5-32B word judge (llm_word_judge.py prompt; JUDGE_MODEL env for a second judge) on every init
"""
import argparse
import gzip
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
SET = {'zh-nllb': dict(model='nllb-600M', lang='zh'), 'zh-madlad': dict(model='madlad-3b', lang='zh'), 'zh-m2m': dict(model='m2m100-1.2B', lang='zh'),
       'ja-nllb': dict(model='nllb-600M', lang='ja')}
N_FORGET, HELD_SHARE, K, MIN_FREQ, TOP_EXCLUDE = 600, 0.3, 50, 5, 500
MAX_ZH, MAX_EN = 150, 400
BS, MICRO, LR, MAX_LEN, EPOCHS = 16, 8, 5e-4, 128, 3


def is_cjk(c): return 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF


# ───────────── dictionaries ─────────────
KANA = {}
_base = ('a i u e o ka ki ku ke ko sa shi su se so ta chi tsu te to na ni nu ne no ha hi fu he ho ma mi mu me mo '
         'ya yu yo ra ri ru re ro wa wo n ga gi gu ge go za ji zu ze zo da ji zu de do ba bi bu be bo pa pi pu pe po').split()
_hira = 'あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ'
for h, r in zip(_hira, _base):
    KANA[h] = r; KANA[chr(ord(h) + 0x60)] = r  # katakana block is hiragana + 0x60
_small = {'ゃ': 'ya', 'ゅ': 'yu', 'ょ': 'yo'}


def romaji(s):
    """Hepburn-style romanization of a kana reading (enough for kanji readings)."""
    s = ''.join(chr(ord(c) - 0x60) if 'ァ' <= c <= 'ヶ' else c for c in s)  # katakana -> hiragana
    out, i, gem = [], 0, False
    while i < len(s):
        c = s[i]
        if c == 'っ': gem = True; i += 1; continue
        if c == 'ー' and out: out.append(out[-1][-1]); i += 1; continue
        r = KANA.get(c)
        if r is None: i += 1; continue
        if i + 1 < len(s) and s[i + 1] in _small:
            y = _small[s[i + 1]]
            r = (r[:-1] + y[1:]) if r in ('shi', 'chi', 'ji') else r[:-1] + y; i += 1
        if gem: r = r[0] + r; gem = False
        out.append(r); i += 1
    return ''.join(out)


def load_kanjidic():
    """char -> dict(gloss=first English meaning, on=romaji of first on'yomi, kun=romaji of first kun'yomi stem)."""
    import xml.etree.ElementTree as ET
    D = {}
    with gzip.open(ROOT / 'data' / 'ja' / 'dl' / 'kanjidic2.xml.gz') as f:
        for _, el in ET.iterparse(f):
            if el.tag != 'character': continue
            c = el.findtext('literal')
            rm = el.find('reading_meaning')
            if rm is not None:
                grp = rm.find('rmgroup')
                if grp is not None:
                    mean = [m.text for m in grp.findall('meaning') if not m.attrib and m.text]
                    on = [r.text for r in grp.findall('reading') if r.get('r_type') == 'ja_on']
                    kun = [r.text for r in grp.findall('reading') if r.get('r_type') == 'ja_kun']
                    kun = [re.split(r'[.]', k.strip('-'))[0] for k in kun]
                    D[c] = dict(gloss=mean[0] if mean else None, full='; '.join(mean) if mean else None, on=romaji(on[0]) if on else None, kun=romaji(kun[0]) if kun else None)
            el.clear()
    return D


def dict_entries(lang):
    """char -> (gloss, reading[, reading_kun])"""
    if lang == 'zh':
        import content_words as CW
        from pypinyin import Style, pinyin
        ced = CW.load_cedict()
        return {c: dict(gloss=ced[c][0] if ced.get(c) else None, full='; '.join(ced[c]) if ced.get(c) else None, reading=pinyin(c, style=Style.NORMAL)[0][0]) for c in U.cjk_range()}
    kd = load_kanjidic()
    return {c: dict(gloss=v['gloss'], full=v['full'], reading=v['on'] or v['kun'], reading_kun=v['kun'] or v['on']) for c, v in kd.items()}


# ───────────── data ─────────────
def test_pairs(lang):
    if lang == 'zh':
        df = U.load_heldout(); return list(zip(df.zh, df.en))
    from datasets import load_dataset
    out = []
    for sp in ['dev', 'devtest']:
        out += list(zip(load_dataset('openlanguagedata/flores_plus', 'jpn_Jpan', split=sp)['text'],
                        load_dataset('openlanguagedata/flores_plus', 'eng_Latn', split=sp)['text']))
    return out


def corpus(lang):
    from datasets import load_dataset
    if lang == 'zh':
        d = load_dataset('wmt19', 'zh-en', split='train')
        for b in d.iter(batch_size=50_000):
            for tr in b['translation']: yield tr['zh'], tr['en']
    else:
        for tr in load_dataset('Helsinki-NLP/opus-100', 'en-ja', split='train')['translation']: yield tr['ja'], tr['en']


def out_dir(s): p = ROOT / 'data' / 'forget' / s; p.mkdir(parents=True, exist_ok=True); return p


def prepare(setting):
    lang = SET[setting]['lang']
    models = ['nllb-600M', 'madlad-3b'] if lang == 'zh' else ['nllb-600M']  # zh: one forget set for both models
    from transformers import AutoTokenizer
    toks = {m: AutoTokenizer.from_pretrained(U.MODELS[m]['id'], **U.MODELS[m]['tok_kw']) for m in models}
    known = lambda c: all(t.unk_token_id not in t(c, add_special_tokens=False)['input_ids'] and
                          U.char_token_id(t, U._vocab(t), c) is not None for t in toks.values())
    T = test_pairs(lang); tz = {z.strip() for z, _ in T}
    test_chars = {c for z, _ in T for c in z if is_cjk(c)}
    ent = dict_entries(lang)
    cand_pool = [c for c in sorted(test_chars) if known(c) and ent.get(c, {}).get('gloss') and ent[c].get('reading')]
    print(f'{setting}: {len(T)} test sentences, {len(test_chars)} CJK types, {len(cand_pool)} known with gloss+reading', flush=True)
    # corpus pass: counts and reservoirs for candidate chars
    cs = set(cand_pool); rng = random.Random(42)
    freq, res, kept, idx = Counter(), defaultdict(list), [], 0  # noqa: F841
    pairs = []
    for zh, en in corpus(lang):
        if zh.strip() in tz or len(zh) > MAX_ZH or len(en) > MAX_EN or not en.strip():
            idx += 1; continue
        hit = sorted(set(zh) & cs)
        if hit:
            j = len(pairs); pairs.append((zh, en))
            for ch in hit:
                freq[ch] += 1; r = res[ch]
                if len(r) < K: r.append(j)
                else:
                    t = rng.randrange(freq[ch])
                    if t < K: r[t] = j
        idx += 1
        if idx % 2_000_000 == 0: print(f'  {idx:,} scanned', flush=True)
        if len(pairs) > 6_000_000:  # memory guard: keep only reservoir members
            live = sorted({k for r in res.values() for k in r}); remap = {k: n for n, k in enumerate(live)}
            pairs = [pairs[k] for k in live]; res = defaultdict(list, {c: [remap[k] for k in r] for c, r in res.items()})
    rank = [c for c, _ in freq.most_common()]
    top = set(rank[:TOP_EXCLUDE])
    elig = sorted(c for c in cand_pool if freq[c] >= MIN_FREQ and c not in top)
    F = random.Random(0).sample(elig, min(N_FORGET, len(elig)))
    H = sorted(random.Random(1).sample(F, int(round(HELD_SHARE * len(F)))))
    Fs, Hs = set(F), set(H)  # noqa: F841
    # placeholders: Ext-A chars unknown to every model, absent from test sentences and the corpus sample
    seen = test_chars | {c for z, _ in pairs for c in z}
    unk_all = lambda c: all(t.unk_token_id in t(c, add_special_tokens=False)['input_ids'] for t in toks.values())
    ph = [chr(cp) for cp in range(0x3400, 0x4DC0) if chr(cp) not in seen and unk_all(chr(cp))][:len(F)]
    assert len(ph) == len(F)
    sub = dict(zip(sorted(F), ph))
    tr_idx = sorted({k for c in F if c not in Hs for k in res[c]})
    train = [(z, e) for z, e in (pairs[k] for k in tr_idx) if not (set(z) & Hs)]
    S = lambda z: ''.join(sub.get(c, c) for c in z)
    with open(out_dir(setting) / 'train.jsonl', 'w', encoding='utf-8') as f:
        for z, e in train: f.write(json.dumps({'zh': S(z), 'en': e, 'zh_orig': z}, ensure_ascii=False) + '\n')
    test = [(z, e) for z, e in T if set(z) & Hs]
    with open(out_dir(setting) / 'test.jsonl', 'w', encoding='utf-8') as f:
        for z, e in test: f.write(json.dumps({'zh': S(z), 'en': e, 'zh_orig': z}, ensure_ascii=False) + '\n')
    meta = dict(setting=setting, lang=lang, F=sorted(F), H=H, sub=sub, freq={c: freq[c] for c in F}, n_eligible=len(elig),
                n_train=len(train), n_test=len(test), entries={c: ent[c] for c in F})
    json.dump(meta, open(out_dir(setting) / 'meta.json', 'w'), ensure_ascii=False, indent=1)
    print(f'{setting}: eligible {len(elig)}, |F| {len(F)}, |H| {len(H)}, train pairs {len(train)}, test sentences with H {len(test)}', flush=True)
    for m in models[1:]:  # zh-madlad shares the zh forget set
        if lang == 'zh':
            for fn in ['meta.json', 'train.jsonl', 'test.jsonl']:
                (out_dir('zh-madlad') / fn).write_bytes((out_dir(setting) / fn).read_bytes())


# ───────────── model helpers ─────────────
def load(setting):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    cfg = U.MODELS[SET[setting]['model']]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda()
    meta = json.load(open(out_dir(setting) / 'meta.json'))
    return cfg, tok, model, meta


def extend(model, n):
    E0 = model.get_input_embeddings().weight.detach().clone().cpu(); start = E0.shape[0]
    model.resize_token_embeddings(start + n)
    W = model.get_input_embeddings().weight
    model.lm_head.register_forward_hook(lambda mod, inp, out: out.index_fill(-1, torch.arange(start, out.shape[-1], device=out.device), -1e4))
    return E0, start, W


def known_rows(tok, E0, exclude):
    vocab = U._vocab(tok)
    kn = {c: i for c in U.cjk_range() if c not in exclude and (i := U.char_token_id(tok, vocab, c)) is not None}
    return kn, E0[torch.tensor(list(kn.values()))]


def train(setting):
    cfg, tok, model, meta = load(setting)
    F, sub = meta['F'], meta['sub']
    ph = [sub[c] for c in F]
    E0, start, W = extend(model, len(ph))
    newmap = dict(zip(ph, range(start, start + len(ph))))
    kn, KE = known_rows(tok, E0, set(F))
    mean = KE.mean(0); mean = mean / mean.norm() * KE.norm(dim=1).mean()
    with torch.no_grad(): W[start:] = mean.to(W)
    rowmask = torch.zeros(W.shape[0], 1, device=W.device); rowmask[start:] = 1
    for p in model.parameters(): p.requires_grad_(False)
    W.requires_grad_(True); W.register_hook(lambda g: g * rowmask)
    opt = torch.optim.Adam([W], lr=LR)
    pairs = [json.loads(l) for l in open(out_dir(setting) / 'train.jsonl', encoding='utf-8')]
    random.Random(0).shuffle(pairs)
    steps = math.ceil(EPOCHS * len(pairs) / BS); bf16 = SET[setting]['model'] in ('madlad-3b', 'm2m100-1.2B')
    print(f'{setting}: {len(pairs)} pairs, {steps} steps', flush=True)
    model.train()
    for step in range(1, steps + 1):
        b = pairs[((step - 1) * BS) % len(pairs):][:BS]; opt.zero_grad(set_to_none=True)
        for k in range(0, len(b), MICRO):
            mb = b[k:k + MICRO]
            src = [U.encode(tok, x['zh'], newmap)[:MAX_LEN] for x in mb]
            lab = [tok(text_target=x['en'], max_length=MAX_LEN, truncation=True)['input_ids'] for x in mb]
            L_, T_ = max(map(len, src)), max(map(len, lab))
            ids = torch.full((len(mb), L_), tok.pad_token_id); att = torch.zeros((len(mb), L_), dtype=torch.long); y = torch.full((len(mb), T_), -100)
            for j, (s, l) in enumerate(zip(src, lab)):
                ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; y[j, :len(l)] = torch.tensor(l)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=y.cuda()).loss
            (loss * len(mb) / len(b)).backward()
        opt.step()
        if step % 100 == 0: print(f'  step {step} loss {loss.item():.3f}', flush=True)
    assert torch.equal(W[:start].detach().cpu(), E0), 'pre-existing rows changed'
    torch.save({'F': F, 'rows': W[start:].detach().float().cpu(), 'start': start}, out_dir(setting) / 'rows.pt')


def str_vec(tok, E0, s):
    ids = [i for i in tok(s, add_special_tokens=False)['input_ids'] if i != tok.unk_token_id]
    return E0[ids].mean(0) if ids else None


@torch.no_grad()
def encode_ctx(setting, model, texts):
    """Mean of the model's own encoder states for English texts (the contextual dictionary encoding)."""
    from transformers import AutoTokenizer
    m = SET[setting]['model']; cfg = U.MODELS[m]
    kw = dict(src_lang='eng_Latn') if m.startswith('nllb') else dict(src_lang='en') if m.startswith('m2m') else {}
    et = AutoTokenizer.from_pretrained(cfg['id'], **kw); out = []
    for i in range(0, len(texts), 64):
        b = et(texts[i:i + 64], return_tensors='pt', padding=True, truncation=True, max_length=64).to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=m in ('madlad-3b', 'm2m100-1.2B')):
            h = model.get_encoder()(input_ids=b['input_ids'], attention_mask=b['attention_mask']).last_hidden_state.float()
        mk = b['attention_mask'].unsqueeze(-1).float()
        if m.startswith(('nllb', 'm2m')): mk[:, 0] = 0  # drop the language tag
        out += list(((h * mk).sum(1) / mk.sum(1)).cpu().numpy())
    return out


def build_inits(setting, tok, E0, meta, model=None):
    F, H = meta['F'], meta['H']; ent = meta['entries']
    kn, KE = known_rows(tok, E0, set(F)); tnorm = KE.norm(dim=1).mean()
    scale = lambda v: v / v.norm() * tnorm
    mean = scale(KE.mean(0))
    from sklearn.linear_model import RidgeCV
    full = dict_entries(meta['lang'])
    fit = [c for c in kn if full.get(c, {}).get('gloss')]
    X = [str_vec(tok, E0, full[c]['gloss']) for c in fit]; ok = [k for k, x in enumerate(X) if x is not None]
    rr = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(np.stack([X[k].numpy() for k in ok]), np.stack([E0[kn[fit[k]]].numpy() for k in ok]))
    def gm(c):
        x = str_vec(tok, E0, ent[c]['gloss']); return scale(torch.tensor(rr.predict(x.numpy()[None])[0], dtype=torch.float32)) if x is not None else mean
    def rd(c, key='reading'):
        x = str_vec(tok, E0, ent[c].get(key) or ent[c]['reading']); return scale(x) if x is not None else mean
    comps = U.load_ids(); by = defaultdict(list)
    for c in kn:
        for p in comps.get(c, []): by[p].append(c)
    idf = {p: math.log(len(kn) / len(v)) for p, v in by.items()}
    def radical(c):
        acc, wsum = torch.zeros_like(mean), 0.0
        for p in comps.get(c, []):
            for d in by.get(p, []): acc += idf[p] * E0[kn[d]]; wsum += idf[p]
        return scale(acc / wsum) if wsum else mean
    vocab = U._vocab(tok)
    orow = lambda c: E0[i] if (i := U.char_token_id(tok, vocab, c)) is not None else mean  # a char unknown to this model has no original row
    I = {'mean': [mean for c in H], 'oracle': [orow(c) for c in H],
         'reading': [rd(c) for c in H], 'gloss_mapped': [gm(c) for c in H], 'radical': [radical(c) for c in H]}
    unit = lambda v: v / v.norm()
    I['gloss_mapped_reading'] = [scale(unit(a) + unit(b)) for a, b in zip(I['gloss_mapped'], I['reading'])]
    I['weighted'] = [scale(2 * unit(a) + unit(b)) for a, b in zip(I['gloss_mapped'], I['reading'])]
    d = list(range(1, len(H))) + [0]  # fixed derangement
    I['shuffled_gloss_mapped'] = [I['gloss_mapped'][k] for k in d]
    if model is not None:  # contextual dictionary prior: full entry, the model's own encoder, ridge map (method fixed in advance)
        fitf = [c for c in kn if full.get(c, {}).get('full')]
        Xf = np.stack(encode_ctx(setting, model, [full[c]['full'] for c in fitf]))
        rf = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(Xf, np.stack([E0[kn[c]].numpy() for c in fitf]))
        hv = [k for k, c in enumerate(H) if full.get(c, {}).get('full')]
        Xh = encode_ctx(setting, model, [full[H[k]]['full'] for k in hv]); gc = [mean for c in H]
        for j, k in enumerate(hv): gc[k] = scale(torch.tensor(rf.predict(Xh[j][None])[0], dtype=torch.float32))
        I['gloss_ctx'] = gc
        I['gloss_ctx_reading'] = [scale(2 * unit(a) + unit(b)) for a, b in zip(gc, I['reading'])]
    if meta['lang'] == 'ja':
        I['reading_kun'] = [rd(c, 'reading_kun') for c in H]
        I['weighted_kun'] = [scale(2 * unit(a) + unit(b)) for a, b in zip(I['gloss_mapped'], I['reading_kun'])]
    cos = {k: float(np.mean([torch.nn.functional.cosine_similarity(v, o, dim=0).item() for v, o in zip(vs, I['oracle'])])) for k, vs in I.items()}
    return {k: torch.stack(v) for k, v in I.items()}, cos, float(rr.score(np.stack([X[k].numpy() for k in ok]), np.stack([E0[kn[fit[k]]].numpy() for k in ok])))


def evaluate(setting):
    cfg, tok, model, meta = load(setting)
    F, H, sub = meta['F'], meta['H'], meta['sub']
    R = torch.load(out_dir(setting) / 'rows.pt')
    E0, start, W = extend(model, len(F))
    with torch.no_grad(): W[start:] = R['rows'].to(W)
    newmap = {sub[c]: start + k for k, c in enumerate(F)}
    inits, cos, r2 = build_inits(setting, tok, E0, meta, model)
    json.dump(dict(cos_to_oracle=cos, ridge_r2_train=r2), open(out_dir(setting) / 'inits_stats.json', 'w'), indent=1)
    print('cosine to oracle:', {k: round(v, 3) for k, v in cos.items()}, 'ridge r2', round(r2, 3), flush=True)
    test = [json.loads(l) for l in open(out_dir(setting) / 'test.jsonl', encoding='utf-8')]
    hid = torch.tensor([newmap[sub[c]] for c in H], device=W.device)
    bf16 = SET[setting]['model'] in ('madlad-3b', 'm2m100-1.2B'); model.eval()
    only = __import__('os').environ.get('ONLY_INITS', '').split(',') if __import__('os').environ.get('ONLY_INITS') else None
    for name, rows in inits.items():
        if only and name not in only: continue
        with torch.no_grad(): W[hid] = rows.to(W)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
            preds = U.translate(model, tok, [x['zh'] for x in test], cfg['bos'], newmap)
        json.dump({'init': name, 'predictions': preds}, open(out_dir(setting) / f'preds_{name}.json', 'w'), ensure_ascii=False)
        print(f'  {name}: done ({len(preds)})', flush=True)


def judge(setting):
    import pandas as pd
    import llm_word_judge as J
    from transformers import AutoModelForCausalLM, AutoTokenizer
    meta = json.load(open(out_dir(setting) / 'meta.json')); Hs = set(meta['H'])
    test = [json.loads(l) for l in open(out_dir(setting) / 'test.jsonl', encoding='utf-8')]
    tok = AutoTokenizer.from_pretrained(J.JUDGE, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(J.JUDGE, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ['yes', 'Yes']]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ['no', 'No']]
    name_only = [J.name_only(x['zh_orig'], x['en'], Hs) for x in test] if meta['lang'] == 'zh' else [False] * len(test)
    rows = []
    for fp in sorted(out_dir(setting).glob('preds_*.json')):
        P = json.load(open(fp)); name = P['init']
        items = [dict(src=J.mark(x['zh_orig'], Hs), ref=x['en'], hyp=h) for x, h in zip(test, P['predictions'])]
        prompts = [tok.apply_chat_template(J.messages(it), tokenize=False, add_generation_prompt=True) for it in items]
        if meta['lang'] == 'ja':  # same judge, language name swapped (the template text only; sources are Japanese)
            prompts = [p.replace('Chinese-English', 'Japanese-English').replace('Chinese word', 'Japanese word').replace('Chinese source', 'Japanese source') for p in prompts]
        sc = []
        for i in range(0, len(prompts), 16):
            enc = tok(prompts[i:i + 16], return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad(): lp = model(**enc).logits[:, -1].float().log_softmax(-1)
            py, pn = lp[:, yes].exp().sum(1), lp[:, no].exp().sum(1); sc += (py / (py + pn)).cpu().tolist()
        rows += [dict(init=name, idx=k, name_only=bool(name_only[k]), p_yes=float(s)) for k, s in enumerate(sc)]
        print(f'  {name}: judged correct {np.mean(np.array(sc) > .5):.3f}', flush=True)
    pd.DataFrame(rows).to_csv(out_dir(setting) / f'judge{J.JTAG}.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['prepare', 'train', 'eval', 'judge']); ap.add_argument('setting', choices=list(SET))
    a = ap.parse_args()
    {'prepare': prepare, 'train': train, 'eval': evaluate, 'judge': judge}[a.cmd](a.setting)
