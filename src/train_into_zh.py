"""train_into_zh.py — English -> Chinese with new character rows (design: notes/prereg_cantonese.md, "Into-Chinese").
The zh->en fix only reads the new rows; here the decoder must write them. Same recipe as train_unk_embeddings (frozen
NLLB, only new rows trained, BS 16 in micro-batches of 8, lr 5e-4, 3 epochs), with three changes:
  - source = English (eng_Latn), target = Chinese encoded with new ids (into_zh.encode_target);
  - output masking replaced by the writable set (into_zh.writable_ids): new rows the run trained, plus the held-out
    characters under test (--heldout_split); all other new rows stay masked, as they are untrained and identical;
  - generation emits new ids (no suppression), decoded with into_zh.decode_with_new.
Runs (per model):
  --mode untouched           no new rows: the original model's output on every affected sentence (baseline)
  --mode full                rows trained on every mined pair (reversed); eval on every affected sentence
  --mode zs  --heldout_split _s1         zero-data data; held-out rows evaluated at mean, then swapped to the prior
  --mode synth --heldout_split _s1 ...   zero-data data + LLM pairs, held-out rows from the prior (--init_override)
  --mode few50 --heldout_split _s1       zero-data data + every mined pair of the held-out chars (reference)
Writes results/into_zh/<model>/<tag>.json: sentences, references, predictions per condition, writable count, steps.
Usage: PYTHONPATH=src python src/train_into_zh.py --model nllb-600M --mode full --data unk_train_pairs_k50.jsonl"""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import unk_embedding_init as U
from into_zh import decode_with_new, encode_target, writable_ids

ROOT = Path(__file__).resolve().parent.parent
BS, MICRO, LR, MAX_LEN = 16, 8, 5e-4, 128


@torch.no_grad()
def translate(model, tok, srcs, inv, bf16, bs=32):
    out = []
    for i in range(0, len(srcs), bs):
        enc = tok(srcs[i:i + bs], return_tensors='pt', padding=True, truncation=True, max_length=256).to(model.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
            g = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids('zho_Hans'), max_length=256, num_beams=1)
        out += [decode_with_new(tok, s.tolist(), inv) for s in g]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--mode', choices=['untouched', 'full', 'zs', 'synth', 'few50'], required=True)
    ap.add_argument('--data', default=None); ap.add_argument('--heldout_split', default=None)
    ap.add_argument('--init_override', nargs=2, default=None); ap.add_argument('--epochs', type=float, default=3.0)
    ap.add_argument('--swap_variants', nargs='*', default=None, help='zs mode: initializations to swap into the held-out rows after training (zs_inits.pt names, or gm_full_ctx_py)');
    ap.add_argument('--tag', default=None); ap.add_argument('--max_steps', type=int, default=None, help='smoke tests only')
    ap.add_argument('--limit_eval', type=int, default=None, help='smoke tests only'); a = ap.parse_args()
    tag = a.tag or (a.mode + (a.heldout_split or ''))
    out_dir = ROOT / 'results' / 'into_zh' / a.model; out_dir.mkdir(parents=True, exist_ok=True)
    cfg = U.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(cfg['id'], src_lang='eng_Latn', tgt_lang='zho_Hans')
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    probe = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    new_chars = [c for c in U.cjk_range() if probe.unk_token_id in probe(c, add_special_tokens=False)['input_ids']]
    held = U.load_heldout(); aff = held[[bool(set(new_chars) & set(z)) for z in held.zh]].reset_index(drop=True)
    H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{a.model}{a.heldout_split}.json'))['heldout_chars']) if a.heldout_split else set()
    ev = aff[[bool(H & set(z)) for z in aff.zh]].reset_index(drop=True) if H else aff
    if a.limit_eval:
        ev = ev.head(a.limit_eval)
    srcs, refs = list(ev.en), list(ev.zh)
    res = {'model': a.model, 'mode': a.mode, 'heldout_split': a.heldout_split, 'en': srcs, 'zh_ref': refs, 'predictions': {}}

    if a.mode == 'untouched':
        res['predictions']['untouched'] = translate(model, tok, srcs, {}, a.bf16)
        json.dump(res, open(out_dir / f'{tag}.json', 'w'), ensure_ascii=False); print('untouched done', len(srcs), flush=True)
        return

    E0 = model.get_input_embeddings().weight.detach().float().cpu(); start = E0.shape[0]
    newmap = dict(zip(new_chars, range(start, start + len(new_chars)))); inv = {v: k for k, v in newmap.items()}
    inits, _, _ = U.build_inits(E0, probe, new_chars)
    model.resize_token_embeddings(start + len(new_chars)); W = model.get_input_embeddings().weight
    with torch.no_grad():
        W[start:] = torch.stack([inits['mean_cjk'][c] for c in new_chars]).to(W)
    if a.init_override:
        Z = torch.load(a.init_override[0])
        idx = [newmap[c] for c in Z['chars'] if c in newmap]
        with torch.no_grad():
            W[torch.tensor(idx, device=W.device)] = Z['inits'][a.init_override[1]][[k for k, c in enumerate(Z['chars']) if c in newmap]].to(W)
        print('init override:', len(idx), 'rows', flush=True)
    pairs = [json.loads(l) for l in open(ROOT / 'data' / a.data, encoding='utf-8')]
    random.Random(0).shuffle(pairs)
    allowed = torch.tensor(writable_ids(newmap, [p['zh'] for p in pairs], H), device=W.device)
    blocked = torch.ones(W.shape[0], dtype=torch.bool, device=W.device); blocked[:start] = False; blocked[allowed] = False
    model.lm_head.register_forward_hook(lambda mod, inp, o: o.masked_fill(blocked, -1e4))
    res['writable_new_rows'] = int(len(allowed))
    for p_ in model.parameters():
        p_.requires_grad_(False)
    rowmask = torch.zeros(W.shape[0], 1, device=W.device); rowmask[start:] = 1
    W.requires_grad_(True); W.register_hook(lambda g: g * rowmask)
    opt = torch.optim.Adam([W], lr=LR)
    steps = math.ceil(a.epochs * len(pairs) / BS)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    print(len(pairs), 'pairs;', steps, 'steps;', len(allowed), 'writable new rows', flush=True)
    model.train()
    for step in range(1, steps + 1):
        b = pairs[((step - 1) * BS) % len(pairs):][:BS]
        opt.zero_grad(set_to_none=True)
        for k in range(0, len(b), MICRO):
            mb = b[k:k + MICRO]
            src = [tok(x['en'], truncation=True, max_length=MAX_LEN)['input_ids'] for x in mb]
            lab = [encode_target(tok, x['zh'], newmap, MAX_LEN) for x in mb]
            L, T = max(map(len, src)), max(map(len, lab))
            ids = torch.full((len(mb), L), tok.pad_token_id); att = torch.zeros((len(mb), L), dtype=torch.long); y = torch.full((len(mb), T), -100)
            for j, (s, l) in enumerate(zip(src, lab)):
                ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; y[j, :len(l)] = torch.tensor(l)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
                loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=y.cuda()).loss
            (loss * len(mb) / len(b)).backward()
        opt.step()
        if step % 200 == 0 or step == steps:
            print(f'  step {step}/{steps} loss {loss.item():.3f}', flush=True)
    model.eval()
    assert torch.equal(W[:start].detach().float().cpu(), E0), 'pre-existing embeddings changed'
    res['train_steps'] = steps; res['n_pairs'] = len(pairs)
    res['predictions'][a.mode] = translate(model, tok, srcs, inv, a.bf16)
    if a.mode == 'zs' and H:  # same trained rows; held-out rows swapped to each initialization in turn
        zdir = ROOT / 'results' / f'unk_v3_zs{a.heldout_split}' / a.model
        for v in (a.swap_variants or ['gm_full_ctx_py']):
            Z = torch.load(zdir / ('zs_rich_inits.pt' if v == 'gm_full_ctx_py' else 'zs_inits.pt'))
            idx = [newmap[c] for c in Z['chars'] if c in newmap]
            with torch.no_grad():
                W[torch.tensor(idx, device=W.device)] = Z['inits'][v][[k for k, c in enumerate(Z['chars']) if c in newmap]].to(W)
            res['predictions']['prior' if v == 'gm_full_ctx_py' else v] = translate(model, tok, srcs, inv, a.bf16)
            print('swapped', v, flush=True)
    json.dump(res, open(out_dir / f'{tag}.json', 'w'), ensure_ascii=False)
    print('done', tag, len(srcs), 'sentences', flush=True)


if __name__ == '__main__':
    main()
