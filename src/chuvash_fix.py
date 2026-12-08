"""chuvash_fix.py — The Chuvash-letters experiment (notes/prereg_chuvash.md). Stages:
  prep    (CPU) corpus -> data/chuvash/{train,dev}.jsonl (FLORES+ devtest matches removed, 1,000 dev pairs, seed 0),
          real10.jsonl (first 10 shuffled pairs containing each form), prompts.jsonl for the usage teacher
  pairs   (CPU) teacher answers data/chuvash/usage_raw.jsonl -> usage10.jsonl (kept if the form occurs and the sentence
          is not a FLORES+ sentence; first 10 per form)
  run     (GPU) one arm x one model: rows (unk / strip / mean / parts start), train the new rows only (paper recipe:
          Adam lr 5e-4, batch 16, micro 8, max length 128; 3 epochs for usage10/real10, 1 for full), translate the
          FLORES+ chv devtest into English (source tag tat_Cyrl), chrF++ and COMET-22 -> results/chuvash/<model>/<arm>.json
Usage: PYTHONPATH=src python src/chuvash_fix.py prep | pairs | run --model nllb-600M --arm parts [--bf16]"""
import argparse
import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DD, OUTD = ROOT / 'data' / 'chuvash', ROOT / 'results' / 'chuvash'
FLORES = Path('/nobackup/autodelete/usr/it238/flores_plus/devtest')
FORMS = ['ӑ', 'ӗ', 'ӳ', 'Ҫ', 'Ӑ', 'Ӗ', 'Ӳ']
BASE = {'ӑ': 'а', 'ӗ': 'е', 'ӳ': 'у', 'Ҫ': 'С', 'Ӑ': 'А', 'Ӗ': 'Е', 'Ӳ': 'У'}
CYR = [chr(c) for c in range(ord('А'), ord('я') + 1)] + ['Ё', 'ё']  # the 66 basic Cyrillic letters
SRC_LANG, TGT = 'tat_Cyrl', 'eng_Latn'
BS, MICRO, LR, MAX_LEN = 16, 8, 5e-4, 128
ARMS = {'unk': (None, None, 0), 'strip': (None, None, 0), 'mean': ('mean', None, 0), 'parts': ('parts', None, 0),
        'usage10_mean': ('mean', 'usage10.jsonl', 3), 'usage10_parts': ('parts', 'usage10.jsonl', 3),
        'real10_mean': ('mean', 'real10.jsonl', 3), 'full': ('mean', 'train.jsonl', 1)}
PROMPT = ('Write 20 natural, varied sentences in Chuvash (чӑвашла) that each contain the letter "{f}"{case}. After each, '
          'give a faithful English translation. Answer only with a JSON list of objects with keys "chv" and "en".')


def strip(s):
    return ''.join(BASE.get(c, c) for c in s)


def flores(lang):
    return [json.loads(line)['text'] for line in open(FLORES / f'{lang}.jsonl', encoding='utf-8')]


def first_k(pairs, form, k):
    """The first k pairs whose Chuvash side contains the form, in the given order."""
    return [p for p in pairs if form in p['chv']][:k]


def parse_pairs(raw):
    """[(chv, en)] from a teacher answer (a JSON list, possibly inside a code fence); [] if unparseable."""
    m = re.search(r'\[.*\]', raw, re.S)
    try:
        items = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    return [(x['chv'].strip(), x['en'].strip()) for x in items if isinstance(x, dict) and x.get('chv') and x.get('en')]


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def prep():
    import pandas as pd
    from huggingface_hub import hf_hub_download
    DD.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(hf_hub_download('alexantonov/chuvash_english_parallel', 'data/train-00000-of-00001.parquet', repo_type='dataset'))
    test = set(flores('chv_Cyrl'))
    pairs = [{'chv': c, 'en': e} for c, e in zip(d.chv, d.en) if isinstance(c, str) and isinstance(e, str) and c.strip() and e.strip()]
    removed = sum(p['chv'] in test for p in pairs); pairs = [p for p in pairs if p['chv'] not in test]
    random.Random(0).shuffle(pairs)
    dev, train = pairs[:1000], pairs[1000:]
    write_jsonl(DD / 'dev.jsonl', dev); write_jsonl(DD / 'train.jsonl', train)
    write_jsonl(DD / 'real10.jsonl', [p for f in FORMS for p in first_k(train, f, 10)])
    write_jsonl(DD / 'prompts.jsonl', [{'char': f, 'prompt': PROMPT.format(f=f, case=' (as a capital letter, e.g. at the start of a word)' if f.isupper() else '')} for f in FORMS])
    stats = {'pairs': len(pairs) + removed, 'flores_matches_removed': removed, 'train': len(train), 'dev': len(dev),
             'real10_per_form': {f: len(first_k(train, f, 10)) for f in FORMS},
             'train_pairs_with_form': {f: sum(f in p['chv'] for p in train) for f in FORMS}}
    OUTD.mkdir(parents=True, exist_ok=True); json.dump(stats, open(OUTD / 'prep.json', 'w'), indent=1, ensure_ascii=False); print(stats)


def pairs_stage():
    test = set(flores('chv_Cyrl')); rows, stats = [], {}
    for line in open(DD / 'usage_raw.jsonl', encoding='utf-8'):
        r = json.loads(line); got = parse_pairs(r['raw'])
        kept = [{'chv': c, 'en': e, 'form': r['char']} for c, e in got if r['char'] in c and c not in test][:10]
        rows += kept; stats[r['char']] = {'parsed': len(got), 'kept': len(kept)}
    write_jsonl(DD / 'usage10.jsonl', rows); json.dump(stats, open(OUTD / 'usage_stats.json', 'w'), indent=1, ensure_ascii=False); print(stats)


def run(model_name, arm, bf16):
    import torch
    from sacrebleu.metrics import CHRF
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    import unk_embedding_init as U
    cfg = U.MODELS[model_name]
    tok = AutoTokenizer.from_pretrained(cfg['id'], src_lang=SRC_LANG, tgt_lang=TGT)
    assert all(tok.unk_token_id in tok(f, add_special_tokens=False)['input_ids'] for f in FORMS)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda()
    E0 = model.get_input_embeddings().weight.detach().clone().cpu(); start = E0.shape[0]
    init, data, epochs = ARMS[arm]
    newmap = dict(zip(FORMS, range(start, start + len(FORMS)))) if init else None
    info = {'model': model_name, 'arm': arm}
    if init:
        ids = lambda c: tok(c, add_special_tokens=False)['input_ids']
        mean = torch.stack([E0[ids(c)[-1]] for c in CYR if tok.unk_token_id not in ids(c)]).mean(0)
        rows = torch.stack([mean if init == 'mean' else E0[ids(BASE[f])[-1]] for f in FORMS])
        model.resize_token_embeddings(start + len(FORMS)); W = model.get_input_embeddings().weight
        with torch.no_grad():
            W[start:] = rows.to(W)
        assert model.lm_head.weight.data_ptr() == W.data_ptr()
    if data:
        for p_ in model.parameters():
            p_.requires_grad_(False)
        mask = torch.zeros(W.shape[0], 1, device=W.device); mask[start:] = 1
        W.requires_grad_(True); W.register_hook(lambda g: g * mask)
        opt = torch.optim.Adam([W], lr=LR)
        pairs = [json.loads(line) for line in open(DD / data, encoding='utf-8')]
        random.Random(0).shuffle(pairs)
        steps = math.ceil(epochs * len(pairs) / BS); model.train()
        for step in range(1, steps + 1):
            b = pairs[((step - 1) * BS) % len(pairs):][:BS]
            opt.zero_grad(set_to_none=True)
            for k in range(0, len(b), MICRO):
                mb = b[k:k + MICRO]
                src = [U.encode(tok, x['chv'], newmap)[:MAX_LEN] for x in mb]
                lab = [tok(text_target=x['en'], max_length=MAX_LEN, truncation=True)['input_ids'] for x in mb]
                L, T = max(map(len, src)), max(map(len, lab))
                ids_ = torch.full((len(mb), L), tok.pad_token_id); att = torch.zeros((len(mb), L), dtype=torch.long); y = torch.full((len(mb), T), -100)
                for j, (s, l_) in enumerate(zip(src, lab)):
                    ids_[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; y[j, :len(l_)] = torch.tensor(l_)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                    loss = model(input_ids=ids_.cuda(), attention_mask=att.cuda(), labels=y.cuda()).loss
                (loss * len(mb) / len(b)).backward()
            opt.step()
            if step % 200 == 0:
                print(f'  step {step}/{steps} loss {loss.item():.3f}', flush=True)
        assert torch.equal(W[:start].detach().cpu(), E0), 'pre-existing embeddings changed'
        info |= {'train_pairs': len(pairs), 'steps': steps}
        model.eval()
    src = flores('chv_Cyrl'); refs = flores('eng_Latn')
    if arm == 'strip':
        src = [strip(s) for s in src]
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
        hyp = U.translate(model, tok, src, TGT, newmap)
    info['chrf'] = CHRF(word_order=2).corpus_score(hyp, [refs]).score
    del model; torch.cuda.empty_cache()
    from comet import download_model, load_from_checkpoint
    cm = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    seg = cm.predict([{'src': s, 'mt': h, 'ref': r} for s, h, r in zip(flores('chv_Cyrl'), hyp, refs)], batch_size=64, gpus=1).scores
    info['comet'] = sum(seg) / len(seg)
    (OUTD / model_name).mkdir(parents=True, exist_ok=True)
    json.dump(info | {'predictions': hyp, 'comet_segments': seg}, open(OUTD / model_name / f'{arm}.json', 'w'), ensure_ascii=False)
    print({k: v for k, v in info.items()}, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['prep', 'pairs', 'run'])
    ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--arm', choices=list(ARMS)); ap.add_argument('--bf16', action='store_true')
    a = ap.parse_args()
    {'prep': prep, 'pairs': pairs_stage}.get(a.stage, lambda: run(a.model, a.arm, a.bf16))()
