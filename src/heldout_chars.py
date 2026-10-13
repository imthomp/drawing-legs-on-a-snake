"""heldout_chars.py — Zero-data generalization split. Among unknown chars (for the given model) that occur in the test
pool AND have mined training pairs, hold out a random 30% (seed) and drop every mined pair containing one.
  variety simp: test pool = WMT20/21 + FLORES+ (load_heldout), mined = unk_train_pairs_k50[_<model>].jsonl
  variety hant: test pool = FLORES+ cmn_Hant + yue_Hant, mined = unk_train_pairs_hant_k50.jsonl (converted WMT19)
Outputs: data/zs_heldout_chars_<model><sfx>.json, data/unk_train_pairs_k50_zs_<model><sfx>.jsonl
  sfx = '' (seed 0, simp) | '_s<seed>' | '_hant' | '_hant_s<seed>'
Usage: PYTHONPATH=src python src/heldout_chars.py MODEL [--seed N] [--variety simp|hant]"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent


def suffix(seed, variety):
    return ('_hant' if variety == 'hant' else '') + (f'_s{seed}' if seed else '')


def test_pool(variety):
    if variety == 'hant':
        return pd.concat([U.load_hant(v).assign(variety=v) for v in ['cmn', 'yue']], ignore_index=True)
    return U.load_heldout().assign(variety='simp')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variety', default='simp', choices=['simp', 'hant']); a = ap.parse_args()
    src = ('unk_train_pairs_hant_k50.jsonl' if a.variety == 'hant' else
           {'nllb-600M': 'unk_train_pairs_k50.jsonl', 'nllb-3.3B': 'unk_train_pairs_k50.jsonl',
            'opus-mt': 'unk_train_pairs_k50_opus-mt.jsonl', 'm2m100-1.2B': 'unk_train_pairs_k50_m2m100-1.2B.jsonl',
            'nllb-1.3B': 'unk_train_pairs_k50.jsonl', 'mbart-50': 'unk_train_pairs_k50_mbart-50.jsonl',
            'madlad-3b': 'unk_train_pairs_k50_madlad-3b.jsonl'}[a.model])
    cfg = U.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    test_chars = {c for z in test_pool(a.variety).zh for c in z if c in unknown}
    pairs = [json.loads(l) for l in open(ROOT / 'data' / src, encoding='utf-8')]
    trained = {c for p in pairs for c in p['zh'] if c in unknown}
    cand = sorted(test_chars & trained)
    H = sorted(random.Random(a.seed).sample(cand, round(0.3 * len(cand))))
    Hs = set(H); kept = [p for p in pairs if not (Hs & set(p['zh']))]
    sfx = suffix(a.seed, a.variety)
    json.dump({'model': a.model, 'seed': a.seed, 'variety': a.variety, 'source_pairs': src, 'heldout_chars': H,
               'n_candidates': len(cand), 'n_test_unknown_chars': len(test_chars), 'pairs_before': len(pairs),
               'pairs_after': len(kept)}, open(ROOT / 'data' / f'zs_heldout_chars_{a.model}{sfx}.json', 'w'), ensure_ascii=False, indent=1)
    with open(ROOT / 'data' / f'unk_train_pairs_k50_zs_{a.model}{sfx}.jsonl', 'w', encoding='utf-8') as f:
        for p in kept:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(a.model, sfx or '(base)', 'test unknown', len(test_chars), 'with data', len(cand), 'held out', len(H), 'pairs', len(pairs), '->', len(kept))


if __name__ == '__main__':
    main()
