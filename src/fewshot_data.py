"""fewshot_data.py — Few-shot curve data: the zero-data training set (held-out chars removed) plus exactly n mined pairs
per held-out character (random, seed 0, from the full K=50 mined set; a pair may serve several held-out chars).
Output: data/unk_train_pairs_k50_zs_<model>_few<n>.jsonl for n in 1 2 5 10 20 50 (50 = all mined pairs, the matched full-data point)
Usage: PYTHONPATH=src python src/fewshot_data.py MODEL"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M = sys.argv[1]
SRC = {'nllb-600M': 'unk_train_pairs_k50.jsonl', 'nllb-3.3B': 'unk_train_pairs_k50.jsonl'}[M]
H = json.load(open(ROOT / 'data' / f'zs_heldout_chars_{M}.json'))['heldout_chars']
full = [json.loads(l) for l in open(ROOT / 'data' / SRC, encoding='utf-8')]
base = [json.loads(l) for l in open(ROOT / 'data' / f'unk_train_pairs_k50_zs_{M}.jsonl', encoding='utf-8')]
by = {c: [k for k, p in enumerate(full) if c in p['zh']] for c in H}
rng = random.Random(0)
order = {c: rng.sample(v, len(v)) for c, v in by.items()}
for n in [1, 2, 5, 10, 20, 50]:
    add = sorted({k for c in H for k in order[c][:n]})
    with open(ROOT / 'data' / f'unk_train_pairs_k50_zs_{M}_few{n}.jsonl', 'w', encoding='utf-8') as f:
        for p in base + [full[k] for k in add]:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(M, 'n =', n, 'added pairs', len(add), 'chars covered', sum(1 for c in H if order[c][:n]))
