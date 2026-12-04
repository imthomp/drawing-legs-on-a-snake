"""forget_words.py — The forgetting protocol for an alphabetic language (main-track push, method C): German -> English on
NLLB-600M. Words the model knows as single tokens ('▁Wort' in the vocabulary) are forgotten by replacing every
whole-word occurrence in the source with a distinct placeholder the model maps to <unk>; a random 30% get no training
data. Initializations for the held-out words:
  mean          mean embedding of the candidate German word tokens (excluding the forgotten ones)
  pieces        structure analogue: mean embedding of the word's best segmentation into smaller vocabulary pieces
                (compound parts / morphemes), the full-word token disallowed
  gloss_mapped  ridge from the model's static embedding of the word's first English translation (MUSE de-en
                dictionary) to the word's embedding, fit on known German words
  gloss_full_ctx_mapped  same with all translations, encoded by the model's own encoder (eng_Latn)
  shuffled_gloss_mapped  control: another held-out word's mapped gloss
  oracle        the word's original embedding
Name-like words: every dictionary translation equals the word itself (proper nouns, loanwords).
Subcommands: prepare | train | eval | judge  (setting de-nllb). Data: data/forget/de-nllb/.
Usage: PYTHONPATH=src python src/forget_words.py CMD"""
import argparse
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
OUT = ROOT / 'data' / 'forget' / 'de-nllb'
MODEL_ID, SRC = 'facebook/nllb-200-distilled-600M', 'deu_Latn'
N_FORGET, HELD_SHARE, K, MIN_FREQ, TOP_EXCLUDE = 600, 0.3, 50, 5, 500
BS, MICRO, LR, MAX_LEN, EPOCHS = 16, 8, 5e-4, 128, 3
WORD = re.compile(r'\b[^\W\d_]{3,}\b')


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_ID, src_lang=SRC, tgt_lang='eng_Latn')


def muse():
    D = defaultdict(list)
    for l in open(ROOT / 'data' / 'de' / 'dl' / 'muse_de-en.txt', encoding='utf-8'):
        p = l.split()
        if len(p) == 2: D[p[0]].append(p[1])
    return D


def prepare():
    from datasets import load_dataset
    OUT.mkdir(parents=True, exist_ok=True)
    tok = tokenizer(); vocab = tok.get_vocab(); D = muse()
    T = []
    for sp in ['dev', 'devtest']:
        T += list(zip(load_dataset('openlanguagedata/flores_plus', 'deu_Latn', split=sp)['text'], load_dataset('openlanguagedata/flores_plus', 'eng_Latn', split=sp)['text']))
    tz = {z.strip() for z, _ in T}
    words = sorted({w for z, _ in T for w in WORD.findall(z)})
    cand = [w for w in words if '▁' + w in vocab and D.get(w.lower())]
    cs = set(cand); freq, res, pairs, rng = Counter(), defaultdict(list), [], random.Random(42)
    for tr in load_dataset('Helsinki-NLP/opus-100', 'de-en', split='train')['translation']:
        de, en = tr['de'], tr['en']
        if de.strip() in tz or len(de) > 400 or not en.strip(): continue
        hit = sorted(set(WORD.findall(de)) & cs)
        if not hit: continue
        j = len(pairs); pairs.append((de, en))
        for w in hit:
            freq[w] += 1; r = res[w]
            if len(r) < K: r.append(j)
            else:
                t = rng.randrange(freq[w])
                if t < K: r[t] = j
    top = {w for w, _ in freq.most_common(TOP_EXCLUDE)}
    elig = sorted(w for w in cand if freq[w] >= MIN_FREQ and w not in top)
    F = random.Random(0).sample(elig, min(N_FORGET, len(elig))); H = sorted(random.Random(1).sample(F, int(round(HELD_SHARE * len(F)))))
    Hs = set(H)
    seen = {c for z, _ in T for c in z} | {c for z, _ in pairs for c in z}
    ph = [chr(cp) for cp in range(0x3400, 0x4DC0) if chr(cp) not in seen and tok.unk_token_id in tok(chr(cp), add_special_tokens=False)['input_ids']][:len(F)]
    sub = dict(zip(sorted(F), ph))
    pat = re.compile(r'\b(' + '|'.join(re.escape(w) for w in sorted(F, key=len, reverse=True)) + r')\b')
    S = lambda z: pat.sub(lambda m: sub[m.group(1)], z)
    has_h = lambda z: bool(set(WORD.findall(z)) & Hs)
    train = [(z, e) for z, e in (pairs[k] for k in sorted({k for w in F if w not in Hs for k in res[w]})) if not has_h(z)]
    test = [(z, e) for z, e in T if has_h(z)]
    for fn, rows in [('train.jsonl', train), ('test.jsonl', test)]:
        with open(OUT / fn, 'w', encoding='utf-8') as f:
            for z, e in rows: f.write(json.dumps({'zh': S(z), 'en': e, 'zh_orig': z}, ensure_ascii=False) + '\n')
    name_like = {w: all(t == w.lower() for t in D[w.lower()]) for w in F}
    meta = dict(setting='de-nllb', lang='de', F=sorted(F), H=H, sub=sub, freq={w: freq[w] for w in F}, n_eligible=len(elig),
                n_train=len(train), n_test=len(test), entries={w: D[w.lower()] for w in F}, name_like=name_like)
    json.dump(meta, open(OUT / 'meta.json', 'w'), ensure_ascii=False, indent=1)
    print(f'candidates {len(cand)}, eligible {len(elig)}, |F| {len(F)}, |H| {len(H)}, train {len(train)}, test {len(test)}, name-like held-out {sum(name_like[w] for w in H)}', flush=True)


def load():
    from transformers import AutoModelForSeq2SeqLM
    tok = tokenizer(); model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).cuda()
    return tok, model, json.load(open(OUT / 'meta.json'))


def extend(model, n):
    E0 = model.get_input_embeddings().weight.detach().clone().cpu(); start = E0.shape[0]
    model.resize_token_embeddings(start + n); W = model.get_input_embeddings().weight
    model.lm_head.register_forward_hook(lambda mod, inp, out: out.index_fill(-1, torch.arange(start, out.shape[-1], device=out.device), -1e4))
    return E0, start, W


def word_rows(tok, E0, exclude):
    """Embedding rows of the candidate German single-token words not being forgotten (mean-init and fit set)."""
    vocab = tok.get_vocab(); D = muse()
    ws = [p[1:] for p in vocab if p.startswith('▁') and len(p) > 3 and p[1:].isalpha() and p[1:] not in exclude and D.get(p[1:].lower())]
    return {w: vocab['▁' + w] for w in ws}


def train():
    tok, model, meta = load(); F, sub = meta['F'], meta['sub']
    E0, start, W = extend(model, len(F)); newmap = {sub[w]: start + k for k, w in enumerate(F)}
    wr = word_rows(tok, E0, set(F)); KE = E0[torch.tensor(list(wr.values()))]
    mean = KE.mean(0); mean = mean / mean.norm() * KE.norm(dim=1).mean()
    with torch.no_grad(): W[start:] = mean.to(W)
    rowmask = torch.zeros(W.shape[0], 1, device=W.device); rowmask[start:] = 1
    for p in model.parameters(): p.requires_grad_(False)
    W.requires_grad_(True); W.register_hook(lambda g: g * rowmask); opt = torch.optim.Adam([W], lr=LR)
    pairs = [json.loads(l) for l in open(OUT / 'train.jsonl', encoding='utf-8')]; random.Random(0).shuffle(pairs)
    steps = math.ceil(EPOCHS * len(pairs) / BS); print(f'{len(pairs)} pairs, {steps} steps', flush=True); model.train()
    for step in range(1, steps + 1):
        b = pairs[((step - 1) * BS) % len(pairs):][:BS]; opt.zero_grad(set_to_none=True)
        for k in range(0, len(b), MICRO):
            mb = b[k:k + MICRO]
            src = [U.encode(tok, x['zh'], newmap)[:MAX_LEN] for x in mb]; lab = [tok(text_target=x['en'], max_length=MAX_LEN, truncation=True)['input_ids'] for x in mb]
            L_, T_ = max(map(len, src)), max(map(len, lab))
            ids = torch.full((len(mb), L_), tok.pad_token_id); att = torch.zeros((len(mb), L_), dtype=torch.long); y = torch.full((len(mb), T_), -100)
            for j, (s, l) in enumerate(zip(src, lab)): ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; y[j, :len(l)] = torch.tensor(l)
            loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=y.cuda()).loss; (loss * len(mb) / len(b)).backward()
        opt.step()
        if step % 100 == 0: print(f'  step {step} loss {loss.item():.3f}', flush=True)
    assert torch.equal(W[:start].detach().cpu(), E0)
    torch.save({'F': F, 'rows': W[start:].detach().float().cpu(), 'start': start}, OUT / 'rows.pt')


def evaluate():
    from sklearn.linear_model import RidgeCV
    tok, model, meta = load(); F, H, sub, ent = meta['F'], meta['H'], meta['sub'], meta['entries']  # noqa: F841
    R = torch.load(OUT / 'rows.pt'); E0, start, W = extend(model, len(F))
    with torch.no_grad(): W[start:] = R['rows'].to(W)
    newmap = {sub[w]: start + k for k, w in enumerate(F)}; vocab = tok.get_vocab()
    wr = word_rows(tok, E0, set(F)); KE = E0[torch.tensor(list(wr.values()))]; tnorm = KE.norm(dim=1).mean().item()
    scale = lambda v: torch.tensor(np.asarray(v) * (tnorm / max(np.linalg.norm(v), 1e-6)), dtype=torch.float32)
    mean = scale(KE.mean(0).numpy()); D = muse()
    def static(s):
        ids = [i for i in tok(s, add_special_tokens=False)['input_ids'] if i not in (tok.unk_token_id,) and i < E0.shape[0]]
        ids = [i for i in ids if tok.convert_ids_to_tokens(i) != '▁']
        return E0[ids].mean(0).numpy() if ids else None
    etok = type(tok).from_pretrained(MODEL_ID, src_lang='eng_Latn')
    @torch.no_grad()
    def ctx(strs):
        out = []
        for i in range(0, len(strs), 64):
            b = etok(strs[i:i + 64], return_tensors='pt', padding=True, truncation=True, max_length=48).to('cuda')
            h = model.get_encoder()(input_ids=b['input_ids'], attention_mask=b['attention_mask']).last_hidden_state.float()
            m = b['attention_mask'].unsqueeze(-1).float(); m[:, 0] = 0; out += list(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        return out
    fitw = list(wr)
    I = {'mean': torch.stack([mean] * len(H)), 'oracle': torch.stack([E0[vocab['▁' + w]] for w in H])}
    # structure analogue: best segmentation of the word into vocabulary pieces, full-word token disallowed
    def pieces(w):
        best = {0: []}
        for i in range(1, len(w) + 1):
            for j in range(max(0, i - 12), i):
                if j in best and not (j == 0 and i == len(w)):
                    p = ('▁' if j == 0 else '') + w[j:i]
                    if p in vocab and (i not in best or len(best[j]) + 1 < len(best[i])): best[i] = best[j] + [vocab[p]]
        return best.get(len(w))
    I['pieces'] = torch.stack([scale(E0[ps].mean(0).numpy()) if (ps := pieces(w)) else mean for w in H])
    for name, txt, enc in [('gloss_mapped', lambda w: D[w.lower()][0], 'static'), ('gloss_full_ctx_mapped', lambda w: '; '.join(D[w.lower()][:5]), 'ctx')]:
        fx = [w for w in fitw if D.get(w.lower())]
        if enc == 'static':
            Xs = [static(txt(w)) for w in fx]; ok = [k for k, x in enumerate(Xs) if x is not None]; fx = [fx[k] for k in ok]; X = np.stack([Xs[k] for k in ok])
            Xt = [static(txt(w)) for w in H]
        else:
            X = np.stack(ctx([txt(w) for w in fx])); Xt = ctx([txt(w) for w in H])
        Y = E0[[wr[w] for w in fx]].numpy(); rr = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(X, Y)
        I[name] = torch.stack([scale(rr.predict(x[None])[0]) if x is not None else mean for x in Xt])
    d = list(range(1, len(H))) + [0]; I['shuffled_gloss_mapped'] = I['gloss_mapped'][d]
    cos = {k: float(np.mean([torch.nn.functional.cosine_similarity(v, o, dim=0).item() for v, o in zip(vs, I['oracle'])])) for k, vs in I.items()}
    json.dump({'cos_to_oracle': cos}, open(OUT / 'inits_stats.json', 'w'), indent=1); print('cosine to oracle', {k: round(v, 3) for k, v in cos.items()}, flush=True)
    test = [json.loads(l) for l in open(OUT / 'test.jsonl', encoding='utf-8')]
    hid = torch.tensor([newmap[sub[w]] for w in H], device=W.device); model.eval()
    for name, rows in I.items():
        with torch.no_grad(): W[hid] = rows.to(W)
        preds = U.translate(model, tok, [x['zh'] for x in test], 'eng_Latn', newmap)
        json.dump({'init': name, 'predictions': preds}, open(OUT / f'preds_{name}.json', 'w'), ensure_ascii=False); print(name, 'done', flush=True)


def judge():
    import pandas as pd
    import llm_word_judge as J
    from transformers import AutoModelForCausalLM, AutoTokenizer
    meta = json.load(open(OUT / 'meta.json')); Hs = set(meta['H']); nl = meta['name_like']
    test = [json.loads(l) for l in open(OUT / 'test.jsonl', encoding='utf-8')]
    pat = re.compile(r'\b(' + '|'.join(re.escape(w) for w in sorted(Hs, key=len, reverse=True)) + r')\b')
    jt = AutoTokenizer.from_pretrained(J.JUDGE, padding_side='left')
    jm = AutoModelForCausalLM.from_pretrained(J.JUDGE, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    yes = [jt.encode(w, add_special_tokens=False)[0] for w in ['yes', 'Yes']]; no = [jt.encode(w, add_special_tokens=False)[0] for w in ['no', 'No']]
    name_only = [all(nl[w] for w in set(WORD.findall(x['zh_orig'])) & Hs) for x in test]
    rows = []
    for fp in sorted(OUT.glob('preds_*.json')):
        P = json.load(open(fp))
        items = [dict(src=pat.sub(lambda m: '【' + m.group(1) + '】', x['zh_orig']), ref=x['en'], hyp=h) for x, h in zip(test, P['predictions'])]
        prompts = [jt.apply_chat_template(J.messages(it), tokenize=False, add_generation_prompt=True).replace('Chinese-English', 'German-English')
                   .replace('Chinese word', 'German word').replace('Chinese source', 'German source') for it in items]
        sc = []
        for i in range(0, len(prompts), 16):
            enc = jt(prompts[i:i + 16], return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad(): lp = jm(**enc).logits[:, -1].float().log_softmax(-1)
            py, pn = lp[:, yes].exp().sum(1), lp[:, no].exp().sum(1); sc += (py / (py + pn)).cpu().tolist()
        rows += [dict(init=P['init'], idx=k, name_only=bool(name_only[k]), p_yes=float(s)) for k, s in enumerate(sc)]
        print(P['init'], f'{np.mean(np.array(sc) > .5):.3f}', flush=True)
    pd.DataFrame(rows).to_csv(OUT / f'judge{J.JTAG}.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['prepare', 'train', 'eval', 'judge']); a = ap.parse_args()
    {'prepare': prepare, 'train': train, 'eval': evaluate, 'judge': judge}[a.cmd]()
