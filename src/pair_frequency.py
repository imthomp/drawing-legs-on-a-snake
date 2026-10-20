"""pair_frequency.py — How often would a missing character have no (or few) training pairs? Nearly every character NLLB
cannot read in our test sets has mined pairs in the full WMT19 zh-en corpus, so we ask how this changes with a smaller
parallel corpus. Each WMT19 training pair gets a uniform random key (seed 0); a corpus of N pairs is the N pairs with
the smallest keys, so for each test-unknown character we keep its five smallest keys and read off its pair count at any
N up to five. Reports, per corpus size, the share of test-unknown characters with zero and with fewer than five pairs,
and the share of affected test sentences containing at least one zero-pair character. Writes
results/pair_frequency.json. Usage: PYTHONPATH=src python src/pair_frequency.py [MODEL]"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
m = sys.argv[1] if len(sys.argv) > 1 else 'nllb-600M'
cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
held = U.load_heldout(); aff = [z for z in held.zh if unknown & set(z)]
T = sorted(unknown & set(''.join(aff)))
Ts = set(T); keys = {c: [] for c in T}  # max-heap (negated) of the five smallest keys
d = load_dataset('wmt19', 'zh-en', split='train'); n = len(d); rng = np.random.default_rng(0); u = rng.random(n)
for i, ex in enumerate(d['translation']):
    for c in Ts & set(ex['zh']):
        h = keys[c]
        if len(h) < 5: heapq.heappush(h, -u[i])
        elif -h[0] > u[i]: heapq.heapreplace(h, -u[i])
    if i % 2_000_000 == 0: print(i, flush=True)
ks = {c: sorted(-x for x in h) for c, h in keys.items()}
res = {'model': m, 'corpus_pairs': n, 'test_unknown_chars': len(T), 'affected_sentences': len(aff), 'sizes': {}}
for N in [10_000, 100_000, 1_000_000, 10_000_000, n]:
    f = N / n; cnt = {c: sum(k <= f for k in ks[c]) for c in T}
    zero = {c for c in T if cnt[c] == 0}
    res['sizes'][str(N)] = dict(zero_share=len(zero) / len(T), lt5_share=sum(cnt[c] < 5 for c in T) / len(T),
                                sent_with_zero_share=sum(bool(zero & set(z)) for z in aff) / len(aff))
    print(N, res['sizes'][str(N)], flush=True)
json.dump(res, open(ROOT / 'results' / 'pair_frequency.json', 'w'), indent=1)
