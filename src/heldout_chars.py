"""heldout_chars.py — Zero-data generalization split. Among unknown chars (for the given model) that occur in the
held-out test pool AND have mined training pairs, hold out a random 30% (seed 0). Write the held-out list and the
mined training data with every pair containing a held-out char removed. The fix trained on that data never sees the
held-out chars, so their rows stay at initialization and different zero-data initializations can be swapped in.
Outputs: data/zs_heldout_chars_<model>.json, data/unk_train_pairs_k50_zs_<model>.jsonl"""
import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
M = sys.argv[1] if len(sys.argv) > 1 else 'nllb-600M'
SRC = {'nllb-600M': 'unk_train_pairs_k50.jsonl', 'nllb-3.3B': 'unk_train_pairs_k50.jsonl',
       'opus-mt': 'unk_train_pairs_k50_opus-mt.jsonl', 'm2m100-1.2B': 'unk_train_pairs_k50_m2m100-1.2B.jsonl'}[M]
cfg = U.MODELS[M]
tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
test_chars = {c for z in U.load_heldout().zh for c in z if c in unknown}
pairs = [json.loads(l) for l in open(ROOT / 'data' / SRC, encoding='utf-8')]
trained = {c for p in pairs for c in p['zh'] if c in unknown}
cand = sorted(test_chars & trained)
H = sorted(random.Random(0).sample(cand, round(0.3 * len(cand))))
Hs = set(H)
kept = [p for p in pairs if not (Hs & set(p['zh']))]
json.dump({'model': M, 'heldout_chars': H, 'n_candidates': len(cand), 'n_test_unknown_chars': len(test_chars),
           'pairs_before': len(pairs), 'pairs_after': len(kept)}, open(ROOT / 'data' / f'zs_heldout_chars_{M}.json', 'w'),
          ensure_ascii=False, indent=1)
with open(ROOT / 'data' / f'unk_train_pairs_k50_zs_{M}.jsonl', 'w', encoding='utf-8') as f:
    for p in kept:
        f.write(json.dumps(p, ensure_ascii=False) + '\n')
print(M, 'test unknown chars', len(test_chars), 'with data', len(cand), 'held out', len(H), 'pairs', len(pairs), '->', len(kept))
