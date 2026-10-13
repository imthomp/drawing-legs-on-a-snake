"""
unk_embedding_init.py — Zero-shot prototype: give <unk> CJK characters their own embeddings,
initialized from characters the model already knows, instead of decomposing the input.

Strategies (all training-free):
  unk        original model/tokenizer (unknown chars -> <unk>)
  mean_cjk   mean embedding of all known CJK characters
  components mean embedding of the char's known IDS components (e.g. 赵 -> 走)
  comp_nbrs  IDF-weighted mean of known chars sharing an IDS component (rarer component = heavier)
  phonetic   mean of known chars with the same pinyin+tone (names are often transliterated)
  variant    embedding of an in-vocab Unihan variant (else mean_cjk)
  comp_phon  average of comp_nbrs and phonetic
Strategies fall back to mean_cjk for characters with no anchor; coverage is reported.

Every URO/Ext-A character the tokenizer maps to <unk> is added (not only test-set characters).
New tokens are suppressed during generation (embeddings are tied to the output layer).
"""
import argparse
import json
import math
import pathlib
import re
import zipfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from pypinyin import Style, pinyin
from sacrebleu import corpus_bleu
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = {
    'nllb-600M': dict(id='facebook/nllb-200-distilled-600M', tok_kw=dict(src_lang='zho_Hans', tgt_lang='eng_Latn'),
                      bos='eng_Latn'),
    'opus-mt': dict(id='Helsinki-NLP/opus-mt-zh-en', tok_kw={}, bos=None),
    'nllb-3.3B': dict(id='facebook/nllb-200-3.3B', tok_kw=dict(src_lang='zho_Hans', tgt_lang='eng_Latn'),
                      bos='eng_Latn'),
    'm2m100-1.2B': dict(id='facebook/m2m100_1.2B', tok_kw=dict(src_lang='zh', tgt_lang='en'), bos='__en__'),
    'nllb-1.3B': dict(id='facebook/nllb-200-distilled-1.3B', tok_kw=dict(src_lang='zho_Hans', tgt_lang='eng_Latn'),
                      bos='eng_Latn'),
    'mbart-50': dict(id='facebook/mbart-large-50-many-to-many-mmt', tok_kw=dict(src_lang='zh_CN', tgt_lang='en_XX'), bos='en_XX'),
    'madlad-3b': dict(id='google/madlad400-3b-mt', tok_kw={}, bos=None, prefix='<2en> '),
}
SRC_PREFIX = {c['id']: c['prefix'] for c in MODELS.values() if c.get('prefix')}  # e.g. MADLAD target tag on the source
STRATEGIES = ['unk', 'mean_cjk', 'components', 'comp_nbrs', 'phonetic', 'variant', 'comp_phon', 'pinyin_str', 'pinyin_shuf', 'mean_pinyin']
IDS_MARK = re.compile(r'[⿰-⿻&;\[\]A-Za-z0-9^$]')


def cjk_range():
    return [chr(c) for c in list(range(0x4E00, 0xA000)) + list(range(0x3400, 0x4DC0))]


def load_ids():
    comps = {}
    for line in open(ROOT / 'data' / 'ids.txt', encoding='utf-8'):
        p = line.rstrip('\n').split('\t')
        if len(p) >= 3 and len(p[1]) == 1:
            parts = [c for c in IDS_MARK.sub('', p[2]) if c != p[1]]
            if parts:
                comps[p[1]] = parts
    return comps


def load_variants():
    var = defaultdict(list)
    keys = {'kSimplifiedVariant', 'kTraditionalVariant', 'kSemanticVariant', 'kZVariant',
            'kSpecializedSemanticVariant', 'kCompatibilityVariant'}
    with zipfile.ZipFile(ROOT / 'data' / 'Unihan.zip') as z:
        for line in z.open('Unihan_Variants.txt'):
            p = line.decode().strip().split('\t')
            if len(p) == 3 and p[1] in keys:
                var[chr(int(p[0][2:], 16))] += [chr(int(u[2:].split('<')[0], 16)) for u in p[2].split()]
    return var


def char_token_id(tok, vocab, ch):
    """Id of the single vocab entry representing ch, or None if ch is unknown."""
    if ch in vocab:
        return vocab[ch]
    if '▁' + ch in vocab:
        return vocab['▁' + ch]
    return None


def build_inits(E, tok, new_chars):
    vocab = tok.get_vocab()
    known = {c: i for c in cjk_range() if (i := char_token_id(tok, vocab, c)) is not None}
    known_ids = torch.tensor(list(known.values()))
    mean_cjk = E[known_ids].mean(0)
    comps, var = load_ids(), load_variants()
    # component -> known chars containing it; component IDF over known chars
    by_comp = defaultdict(list)
    for c in known:
        for p in set(comps.get(c, [])):
            by_comp[p].append(c)
    idf = {p: math.log(len(known) / len(v)) for p, v in by_comp.items()}
    by_py = defaultdict(list)
    for c in known:
        by_py[pinyin(c, style=Style.TONE3)[0][0]].append(c)

    def mean_of(chars):
        ids = [known[c] for c in chars if c in known]
        return E[torch.tensor(ids)].mean(0) if ids else None

    inits = {s: {} for s in STRATEGIES if s != 'unk'}
    cover = Counter()
    for ch in new_chars:
        cs = comps.get(ch, [])
        v_comp = mean_of(cs)
        nb, w = [], []
        for p in set(cs):
            for c in by_comp.get(p, [])[:200]:
                nb.append(known[c]); w.append(idf.get(p, 0.0))
        v_nbr = (E[torch.tensor(nb)] * torch.tensor(w).unsqueeze(1)).sum(0) / sum(w) if nb and sum(w) > 0 else None
        v_phon = mean_of(by_py.get(pinyin(ch, style=Style.TONE3)[0][0], []))
        v_var = mean_of([x for x in var.get(ch, []) if x != ch][:1])
        for name, vec in [('components', v_comp), ('comp_nbrs', v_nbr), ('phonetic', v_phon), ('variant', v_var)]:
            cover[name] += vec is not None
            inits[name][ch] = vec if vec is not None else mean_cjk
        # pinyin_str: the model's own embedding of the char's toneless pinyin (default reading), mean over subword ids
        py_ids = [i for i in tok(pinyin(ch, style=Style.NORMAL)[0][0], add_special_tokens=False)['input_ids'] if i != tok.unk_token_id]
        v_pystr = E[torch.tensor(py_ids)].mean(0) if py_ids else None
        cover['pinyin_str'] += v_pystr is not None
        inits['pinyin_str'][ch] = v_pystr if v_pystr is not None else mean_cjk
        both = [x for x in (v_nbr, v_phon) if x is not None]
        cover['comp_phon'] += bool(both)
        inits['comp_phon'][ch] = torch.stack(both).mean(0) if both else mean_cjk
        inits['mean_cjk'][ch] = mean_cjk
    # pinyin_shuf (control): each char gets ANOTHER new char's pinyin-string init, chosen by a fixed-seed shuffle that
    # never keeps a char's own reading -> separates 'the right sound' from 'starting near Latin-script token embeddings'
    import random as _r
    reading = {ch: pinyin(ch, style=Style.NORMAL)[0][0] for ch in new_chars}
    donors = list(new_chars); _r.Random(0).shuffle(donors)
    for k, ch in enumerate(new_chars):
        j = k
        tries = 0
        while reading[donors[j % len(donors)]] == reading[ch] and tries < len(donors):  # guard: a donor with another reading may not exist
            j += 1; tries += 1
        inits['pinyin_shuf'][ch] = inits['pinyin_str'][donors[j % len(donors)]]
    # mean_pinyin: average of the mean_cjk and pinyin_str starting points (norm-rescaled below like every init)
    for ch in new_chars:
        inits['mean_pinyin'][ch] = (inits['mean_cjk'][ch] / inits['mean_cjk'][ch].norm()
                                    + inits['pinyin_str'][ch] / inits['pinyin_str'][ch].norm().clamp(min=1e-6)) / 2
    # averaging shrinks norms; rescale every init to the mean norm of known CJK embeddings
    target = E[known_ids].norm(dim=1).mean()
    for d in inits.values():
        for ch, vec in d.items():
            d[ch] = vec * (target / vec.norm().clamp(min=1e-6))
    return inits, {k: v / len(new_chars) for k, v in cover.items()}, len(known)


def load_eval_sets():
    v = load_dataset('wmt19', 'zh-en', split='validation')
    news = pd.DataFrame([e['translation'] for e in v]).sample(n=500, random_state=42).reset_index(drop=True)
    unseen = pd.read_csv(ROOT / 'data' / 'unseen_char_test.csv').rename(columns={'chinese': 'zh', 'english': 'en'})
    return {'newstest': news[['zh', 'en']], 'unseen': unseen[['zh', 'en']], 'heldout': load_heldout()}


def load_hant(variety):
    """FLORES+ dev+devtest in traditional script: variety 'cmn' (cmn_Hant, Taiwanese Mandarin) or 'yue' (yue_Hant)."""
    zh, en = [], []
    for sp in ['dev', 'devtest']:
        zh += load_dataset('openlanguagedata/flores_plus', f'{variety}_Hant', split=sp)['text']
        en += load_dataset('openlanguagedata/flores_plus', 'eng_Latn', split=sp)['text']
    return pd.DataFrame({'zh': zh, 'en': en})


def load_heldout():
    """WMT20 + WMT21 news test (sacrebleu) + FLORES+ dev/devtest; drop sentences found in WMT19 train
    (list computed by src/provenance_check.py) and exact duplicates."""
    zh, en, src = [], [], []
    for t in ['wmt20', 'wmt21']:
        a = [l.rstrip('\n') for l in open(ROOT / 'data' / f'{t}.zh-en.zh', encoding='utf-8')]
        b = [l.rstrip('\n') for l in open(ROOT / 'data' / f'{t}.zh-en.en', encoding='utf-8')]
        zh += a; en += b; src += [t] * len(a)
    for sp in ['dev', 'devtest']:
        a = load_dataset('openlanguagedata/flores_plus', 'cmn_Hans', split=sp)['text']
        b = load_dataset('openlanguagedata/flores_plus', 'eng_Latn', split=sp)['text']
        zh += a; en += b; src += [f'flores_{sp}'] * len(a)
    df = pd.DataFrame({'zh': zh, 'en': en, 'source': src}).drop_duplicates('zh').reset_index(drop=True)
    excl = ROOT / 'data' / 'heldout_in_wmt19_train.txt'
    if excl.exists():
        bad = {l.rstrip('\n') for l in open(excl, encoding='utf-8')}
        df = df[~df.zh.str.strip().isin(bad)].reset_index(drop=True)
    return df


_VOCAB = {}


def _vocab(tok):
    """tok.get_vocab() rebuilds a ~128k-entry dict on slow tokenizers (~300 ms); cache it per tokenizer object."""
    if id(tok) not in _VOCAB:
        _VOCAB[id(tok)] = tok.get_vocab()
    return _VOCAB[id(tok)]


def encode(tok, s, newmap):
    """Base tokenization, with each <unk> span expanded to per-character new ids (if newmap).
    Nothing else changes, so sentences without unknown chars are byte-identical to the original."""
    s = SRC_PREFIX.get(getattr(tok, 'name_or_path', ''), '') + s
    unk = tok.unk_token_id
    if tok.is_fast:
        e = tok(s, return_offsets_mapping=True, truncation=True, max_length=256)
        ids = []
        for i, (a, b) in zip(e['input_ids'], e['offset_mapping']):
            if i == unk and newmap and any(c in newmap for c in s[a:b]):
                ids.extend(newmap.get(c, unk) for c in s[a:b] if not c.isspace())
            else:
                ids.append(i)
        return ids
    vocab = _vocab(tok)                                      # slow tokenizers: map unknown pieces
    full = tok(s, truncation=True, max_length=256)['input_ids']
    special = set(tok.all_special_ids)
    pre = []
    while len(pre) < len(full) and full[len(pre)] in special and full[len(pre)] != tok.eos_token_id:
        pre.append(full[len(pre)])                           # e.g. M2M-100 source-language token
    ids = []
    for piece in tok.tokenize(s):
        if piece in vocab or not newmap or not any(c in newmap for c in piece):
            ids.append(vocab.get(piece, unk))
            continue
        core = piece.lstrip('▁')
        if piece.startswith('▁') and '▁' in vocab and core:
            ids.append(vocab['▁'])
        ids.extend(newmap.get(c, unk) for c in core)
    return pre + ids[:255 - len(pre)] + [tok.eos_token_id]


def translate(model, tok, srcs, bos, newmap=None):
    kw = dict(max_length=256, num_beams=1)
    if bos:
        kw['forced_bos_token_id'] = tok.convert_tokens_to_ids(bos)
    if newmap:
        kw['suppress_tokens'] = list(newmap.values())        # never generate the new (source) chars
    out = []
    for i in range(0, len(srcs), 32):
        seqs = [encode(tok, s, newmap) for s in srcs[i:i + 32]]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, q in enumerate(seqs):
            ids[j, :len(q)] = torch.tensor(q); att[j, :len(q)] = 1
        with torch.no_grad():
            g = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device), **kw)
        out.extend(tok.batch_decode(g, skip_special_tokens=True))
    return out


def main(model_key):
    from comet import download_model, load_from_checkpoint
    comet = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    cfg = MODELS[model_key]
    sets = load_eval_sets()
    out_dir = ROOT / 'results' / 'unk_init'
    out_dir.mkdir(parents=True, exist_ok=True)

    base_tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unk = base_tok.unk_token_id
    new_chars = [c for c in cjk_range() if unk in base_tok(c, add_special_tokens=False)['input_ids']]
    print(f"[{model_key}] {len(new_chars)} CJK chars map to <unk>", flush=True)

    tok = base_tok
    # sanity: the encoder path must reproduce the tokenizer exactly when nothing is remapped,
    # and sentences without unknown chars must be unchanged when remapping is on
    newset = set(new_chars)
    for s in sets['newstest']['zh'][:200]:
        assert encode(tok, s, None) == tok(s, truncation=True, max_length=256)['input_ids'], s
    nchk = 0
    for s in sets['newstest']['zh']:
        if not newset & set(s):
            assert encode(tok, s, {'\x00': -1}) == encode(tok, s, None); nchk += 1
    print(f"  ✓ encoder matches tokenizer; unchanged on {nchk} sentences without <unk> chars", flush=True)

    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    E0 = model.get_input_embeddings().weight.detach().clone().cpu()
    inits, cover, n_known = build_inits(E0, base_tok, new_chars)
    print(f"  known CJK chars: {n_known}; anchor coverage: { {k: round(v, 3) for k, v in cover.items()} }", flush=True)
    new_ids = list(range(E0.shape[0], E0.shape[0] + len(new_chars)))
    newmap = dict(zip(new_chars, new_ids))
    model.resize_token_embeddings(E0.shape[0] + len(new_chars))
    assert model.lm_head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()

    affected = {k: [bool(newset & set(s)) for s in df['zh']] for k, df in sets.items()}
    rows = []
    for strat in STRATEGIES:
        if strat == 'unk':
            m, nm = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval(), None
        else:
            W = model.get_input_embeddings().weight
            with torch.no_grad():
                W[torch.tensor(new_ids)] = torch.stack([inits[strat][c] for c in new_chars]).to(W)
            m, nm = model, newmap
        for split, df in sets.items():
            srcs, refs = df['zh'].tolist(), df['en'].tolist()
            preds = translate(m, tok, srcs, cfg['bos'], nm)
            sc = comet.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
                               batch_size=64, gpus=1, progress_bar=False).scores
            mask = np.array(affected[split])
            rows.append(dict(model=model_key, strategy=strat, split=split, n=len(srcs), n_affected=int(mask.sum()),
                             comet=float(np.mean(sc)), comet_affected=float(np.mean(np.array(sc)[mask])),
                             bleu=corpus_bleu(preds, [refs]).score))
            json.dump({'strategy': strat, 'split': split, 'predictions': preds, 'comet_scores': list(map(float, sc)),
                       'affected': mask.tolist()}, open(out_dir / f'{model_key}_{strat}_{split}.json', 'w'),
                      ensure_ascii=False)
            print(f"  {strat:10s} {split:8s} COMET={np.mean(sc):.4f} affected({mask.sum()})="
                  f"{np.mean(np.array(sc)[mask]):.4f}", flush=True)
        if strat == 'unk':
            del m
            torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out_dir / f'{model_key}_summary.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(MODELS), required=True)
    main(ap.parse_args().model)
