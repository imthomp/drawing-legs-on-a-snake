"""cantonese_zero.py — The Cantonese zero-data case study (notes/prereg_cantonese.md): only the rows of the 27 zero-data
characters differ between conditions; everything else is the existing Traditional-script fix
(results/unk_hant/<model>/mean_cjk_newrows.pt).
  mean     the rows as trained (no pair ever touched them, so the mean initialization)
  prior    dictionary text read by the model's encoder, ridge-mapped (fit on known characters' CC-CEDICT entries, as in
           zs_rich_priors), plus the Jyutping vector at weight 1:2; characters without a dictionary entry keep the mean row
  teacher  only the 27 rows trained, from the prior rows, on the LLM-written Cantonese pairs (3 epochs, the fix's batch
           size and learning rate; other rows and all weights frozen; new ids masked from the output as in the fix)
Translates the Cantonese FLORES+ dev+devtest sentences containing a zero-data character, tagged zho_Hans (primary) and
yue_Hant (secondary). Writes results/cantonese/<model>/preds.json and prior_stats.json.
Usage: PYTHONPATH=src python src/cantonese_zero.py --model nllb-600M [--bf16]"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import unk_embedding_init as U
from cantonese import ZERO_CHARS, dictionary_text, jyutping_plain, select_teacher_pairs
from cantonese_teacher import load_dicts
from prior_math import combine_meaning_pinyin, rescale_row

ROOT = Path(__file__).resolve().parent.parent
ALPHAS = np.logspace(-1, 5, 13)  # as zs_rich_priors
BS, MICRO, LR, MAX_LEN = 16, 8, 5e-4, 128  # as train_unk_embeddings


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--n_pairs', type=int, default=20); ap.add_argument('--epochs', type=float, default=3.0)
    ap.add_argument('--suffix', default='', help='output namespace suffix, e.g. _smoke'); a = ap.parse_args()
    out = ROOT / 'results' / f'cantonese{a.suffix}' / a.model; out.mkdir(parents=True, exist_ok=True)
    cfg = U.MODELS[a.model]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    tok_yue = AutoTokenizer.from_pretrained(cfg['id'], src_lang='yue_Hant', tgt_lang='eng_Latn')
    etok = AutoTokenizer.from_pretrained(cfg['id'], src_lang='eng_Latn')
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    E0 = model.get_input_embeddings().weight.detach().float().cpu()
    vocab = tok.get_vocab(); known = {c: i for c in U.cjk_range() if (i := U.char_token_id(tok, vocab, c)) is not None}
    canto, ced = load_dicts()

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

    def static(s):
        ids = [i for i in tok(s, add_special_tokens=False)['input_ids'] if i != tok.unk_token_id]
        return E0[ids].mean(0).numpy() if ids else None

    # meaning map: encoder reading of the full CC-CEDICT entry -> known character's embedding (as zs_rich_priors gm_full_ctx)
    fit = [c for c in known if ced.get(c)]
    X = np.stack(contextual(['; '.join(ced[c]) for c in fit])); Y = E0[[known[c] for c in fit]].numpy()
    rr = RidgeCV(alphas=ALPHAS).fit(X, Y)
    cv_r2 = float(np.mean(cross_val_score(RidgeCV(alphas=ALPHAS), X, Y, cv=KFold(5, shuffle=True, random_state=0), scoring='r2')))
    tnorm = E0[torch.tensor(list(known.values()))].norm(dim=1).mean().item()

    R = torch.load(ROOT / 'results' / 'unk_hant' / a.model / 'mean_cjk_newrows.pt'); start = R['start']
    newmap = dict(zip(R['chars'], range(start, start + len(R['chars']))))
    zero = [c for c in ZERO_CHARS if c in newmap]
    assert len(zero) == len(ZERO_CHARS), 'every zero-data character must have a row in the fix'
    zid = torch.tensor([newmap[c] for c in zero])
    mean_rows = R['rows'][zid - start].clone()
    texts = {c: dictionary_text(c, canto, ced) for c in zero}
    with_text = [k for k, c in enumerate(zero) if texts[c][0]]
    P = rr.predict(np.stack(contextual([texts[zero[k]][0] for k in with_text])))
    prior = mean_rows.clone()
    for j, k in enumerate(with_text):
        c = zero[k]
        rom = jyutping_plain(c, canto) or __import__('pypinyin').pinyin(c, style=__import__('pypinyin').Style.NORMAL)[0][0]
        rv = static(rom)
        meaning = rescale_row(P[j], tnorm)
        row = combine_meaning_pinyin(meaning[None], (rescale_row(rv, tnorm) if rv is not None else meaning)[None])[0]
        prior[k] = torch.tensor(rescale_row(row, tnorm), dtype=torch.float32)
    stats = dict(model=a.model, fit_chars=len(fit), cv_r2=cv_r2, zero_chars=len(zero), with_dictionary_text=len(with_text),
                 dictionary_source={c: texts[c][1] for c in zero}, romanization={c: jyutping_plain(c, canto) for c in zero})
    json.dump(stats, open(out / 'prior_stats.json', 'w'), indent=1, ensure_ascii=False)
    print({k: v for k, v in stats.items() if k not in ('dictionary_source', 'romanization')}, flush=True)

    model.resize_token_embeddings(start + len(R['chars'])); W = model.get_input_embeddings().weight
    with torch.no_grad():
        W[start:] = R['rows'].to(W)
    yue = U.load_hant('yue'); sel = [i for i, z in enumerate(yue.zh) if set(z) & set(zero)]
    srcs = [yue.zh[i] for i in sel]

    def set_rows(rows):
        with torch.no_grad():
            W[zid.to(W.device)] = rows.to(W)

    def run(tk):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
            return U.translate(model, tk, srcs, cfg['bos'], newmap)

    preds = {}
    for name, rows in [('mean', mean_rows), ('prior', prior)]:
        set_rows(rows); preds[name] = run(tok); preds[name + '|yue_tag'] = run(tok_yue)
        print(name, 'translated', flush=True)

    # teacher: train only the 27 rows from the prior, on the LLM-written pairs
    pairs = [json.loads(l) for l in open(ROOT / 'data' / 'cantonese_teacher_pairs.jsonl', encoding='utf-8')]
    pairs = select_teacher_pairs(pairs, zero, a.n_pairs)
    if not pairs:
        raise ValueError('no Cantonese teacher pairs selected')
    random.Random(0).shuffle(pairs)
    set_rows(prior)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    rowmask = torch.zeros(W.shape[0], 1, device=W.device); rowmask[zid.to(W.device)] = 1
    W.requires_grad_(True); W.register_hook(lambda g: g * rowmask)
    model.lm_head.register_forward_hook(lambda mod, inp, o: o.index_fill(-1, torch.arange(start, o.shape[-1], device=o.device), -1e4))
    opt = torch.optim.Adam([W], lr=LR)
    W_before = W.detach().clone()
    steps = math.ceil(a.epochs * len(pairs) / BS); model.train()
    for step in range(1, steps + 1):
        b = pairs[((step - 1) * BS) % len(pairs):][:BS]
        opt.zero_grad(set_to_none=True)
        for k in range(0, len(b), MICRO):
            mb = b[k:k + MICRO]
            src = [U.encode(tok, x['zh'], newmap)[:MAX_LEN] for x in mb]
            lab = [tok(text_target=x['en'], max_length=MAX_LEN, truncation=True)['input_ids'] for x in mb]
            L, T = max(map(len, src)), max(map(len, lab))
            ids = torch.full((len(mb), L), tok.pad_token_id); att = torch.zeros((len(mb), L), dtype=torch.long); y = torch.full((len(mb), T), -100)
            for j, (s, l) in enumerate(zip(src, lab)):
                ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; y[j, :len(l)] = torch.tensor(l)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
                loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=y.cuda()).loss
            (loss * len(mb) / len(b)).backward()
        opt.step()
        if step % 10 == 0:
            print(f'  step {step}/{steps} loss {loss.item():.3f}', flush=True)
    model.eval()
    changed = (W.detach() - W_before).abs().sum(1) > 0
    assert set(torch.nonzero(changed).flatten().tolist()) <= set(zid.tolist()), 'only the 27 rows may change'
    preds['teacher'] = run(tok); preds['teacher|yue_tag'] = run(tok_yue)
    json.dump({'model': a.model, 'sentence_index': sel, 'zh': srcs, 'en': [yue.en[i] for i in sel], 'n_teacher_pairs': len(pairs),
               'train_steps': steps, 'conditions': preds}, open(out / 'preds.json', 'w'), ensure_ascii=False, indent=1)
    print('done', len(sel), 'sentences;', len(pairs), 'teacher pairs;', steps, 'steps', flush=True)


if __name__ == '__main__':
    main()
