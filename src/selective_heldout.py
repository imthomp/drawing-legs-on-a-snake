"""selective_heldout.py — Saunders et al. (2020)-style inference-only decomposition on the held-out pool.
Each character the model maps to <unk> is replaced by its depth-1 IDS components (same rule as
finetune_experiment_v8 selective_radicals); the untouched model translates. Same affected subset, decoding
(U.translate) and COMET (original Chinese source) as train_unk_embeddings.py, so name_recovery.py and
analyze_unk_v3.py read the output like any other condition.
Output: results/unk_v3/<model>/selrad[known]_heldout_affected_step0.json
Usage: PYTHONPATH=src python src/selective_heldout.py --model nllb-3.3B [--bf16]"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import unk_embedding_init as U
from encoder import LinguisticEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
ENC = LinguisticEncoder(ids_path=str(DATA / 'ids.txt'), wubi_path=str(DATA / 'wubi.txt'),
                        cangjie_path=str(DATA / 'cangjie.txt'))


def to_pinyin(s, oov):
    """Replace each char in oov by its toneless pinyin syllable (pypinyin default reading), space-separated."""
    from pypinyin import Style, pinyin
    return ''.join((' ' + pinyin(c, style=Style.NORMAL)[0][0] + ' ') if c in oov else c for c in s)


def to_gloss(s, oov, ced):
    """Replace each char in oov by its first CC-CEDICT English gloss (the meaning analogue of to_pinyin); chars without
    a non-name gloss stay as they are (i.e. <unk>)."""
    return ''.join((' ' + ced[c][0] + ' ') if c in oov and ced.get(c) else c for c in s)


def to_variant(s, oov, isknown, var):
    """Replace each char in oov by its first Unihan variant (simplified/traditional/semantic/z-variant) the model
    knows; chars without such a variant stay as they are (i.e. <unk>)."""
    def rep(c):
        k = [v for v in var.get(c, []) if v != c and isknown(v)]
        return k[0] if k else c
    return ''.join(rep(c) if c in oov else c for c in s)


def unknown_components(oov, isunk):
    """Depth-1 components of oov chars that are themselves unknown to the model (what selective decomposition
    feeds the model as <unk>); chars without a decomposition are excluded (they stay <unk>)."""
    out = set()
    for c in oov:
        u = ENC.to_radicals(c).split() or [c]
        if u != [c]:
            out |= {x for x in u if isunk(x)}
    return sorted(out)


def decompose(s, oov, known_only=False):
    """Replace each char in oov by its depth-1 components. known_only: drop components that are themselves in oov
    (a char with no known component stays as is, i.e. <unk>)."""
    def rep(c):
        u = ENC.to_radicals(c).split() or [c]
        if known_only:
            u = [x for x in u if x not in oov] or [c]
        return ' ' + ' '.join(u) + ' '
    return ''.join(rep(c) if c in oov else c for c in s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--known_only', action='store_true')
    ap.add_argument('--pinyin', action='store_true', help='substitute pinyin instead of components')
    a = ap.parse_args()
    cfg = U.MODELS[a.model]
    from comet import download_model, load_from_checkpoint
    comet = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    oov = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    h = U.load_heldout()
    h = h[[bool(oov & set(s)) for s in h['zh']]].reset_index(drop=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    srcs, refs = h['zh'].tolist(), h['en'].tolist()
    dec = [to_pinyin(s, oov) if a.pinyin else decompose(s, oov, a.known_only) for s in srcs]
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
        preds = U.translate(model, tok, dec, cfg['bos'])
    sc = comet.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
                       batch_size=64, gpus=1, progress_bar=False).scores
    out = ROOT / 'results' / 'unk_v3' / a.model
    json.dump({'predictions': preds, 'comet_scores': list(map(float, sc)), 'decomposed_sources': dec},
              open(out / (('selpinyin' if a.pinyin else f"selrad{'known' if a.known_only else ''}") + '_heldout_affected_step0.json'), 'w'), ensure_ascii=False)
    print(a.model, len(srcs), 'COMET', np.mean(sc), '| ex:', dec[0][:80], '->', preds[0][:80])


if __name__ == '__main__':
    main()
