"""provenance_check.py — How many evaluation sentences appear verbatim in the WMT19 zh-en train split.
Output: results/test_provenance.json"""
import json
from pathlib import Path

from datasets import load_dataset

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
sets = U.load_eval_sets()
want = {k: {s.strip() for s in df['zh']} for k, df in sets.items()}
hit = {k: set() for k in want}
for b in load_dataset('wmt19', 'zh-en', split='train').iter(batch_size=100_000):
    for tr in b['translation']:
        z = tr['zh'].strip()
        for k, w in want.items():
            if z in w:
                hit[k].add(z)
out = {k: {'distinct': len(want[k]), 'rows': len(sets[k]), 'in_train': len(hit[k])} for k in want}
json.dump(out, open(ROOT / 'results' / 'test_provenance.json', 'w'), indent=1)
print(out)
