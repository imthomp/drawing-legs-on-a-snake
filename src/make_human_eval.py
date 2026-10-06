"""
make_human_eval.py — Blind pairwise human evaluation packet for the unknown-character fix.

Samples N held-out sentences (containing a character the model maps to <unk>) where system A and system B
differ, randomizes which system appears as Translation 1, and writes:
  human_eval/items.csv        — what annotators see (id, source, reference, translation_1, translation_2, choice, comment)
  human_eval/key.csv          — hidden mapping id -> which system is translation_1
  human_eval/INSTRUCTIONS.md
Score with:  python src/make_human_eval.py --score human_eval/annotator_*.csv
"""
import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'human_eval'

INSTRUCTIONS = """# Translation comparison — instructions

For each row you will see a Chinese **source** sentence, an English **reference** translation (for guidance
only — it is one valid translation, not the only one), and two machine translations.

Fill in the `choice` column with exactly one of:
- `1` — Translation 1 is better
- `2` — Translation 2 is better
- `tie` — they are equally good (or equally bad)

Judge mainly **meaning**: which translation conveys what the Chinese says more accurately and completely?
Use fluency only to break near-ties. Pay attention to names, places, and rare characters.
The two translations come from different systems in random order; there is no pattern to which side is better.
Optional: use `comment` for anything notable (e.g. "1 drops the name"). Please do not discuss items with the
other annotators until everyone is done. Save the file as `annotator_<yourname>.csv`.
"""


def make(a_file, b_file, a_name, b_name, n, seed):
    A, B = json.load(open(a_file)), json.load(open(b_file))
    assert len(A['predictions']) == len(B['predictions'])
    srcs, refs = A['sources'], A['references']
    idx = [i for i in range(len(srcs)) if A['predictions'][i].strip() != B['predictions'][i].strip()]
    rng = random.Random(seed)
    pick = sorted(rng.sample(idx, min(n, len(idx))))
    items, key = [], []
    for k, i in enumerate(pick):
        a_first = rng.random() < 0.5
        t1, t2 = (A, B) if a_first else (B, A)
        items.append(dict(id=k + 1, source=srcs[i], reference=refs[i], translation_1=t1['predictions'][i],
                          translation_2=t2['predictions'][i], choice='', comment=''))
        key.append(dict(id=k + 1, src_index=i, translation_1=a_name if a_first else b_name,
                        translation_2=b_name if a_first else a_name))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(items).to_csv(OUT / 'items.csv', index=False)
    pd.DataFrame(key).to_csv(OUT / 'key.csv', index=False)
    (OUT / 'INSTRUCTIONS.md').write_text(INSTRUCTIONS)
    print(f'{len(idx)} differing sentences; sampled {len(pick)} → {OUT}/items.csv (key in key.csv)')


def score(files):
    key = pd.read_csv(OUT / 'key.csv').set_index('id')
    systems = sorted(set(key.translation_1) | set(key.translation_2))
    prefs = {}
    for f in files:
        d = pd.read_csv(f).set_index('id')
        c = d.choice.astype(str).str.strip().str.lower()
        pref = [key.loc[i, 'translation_1'] if v == '1' else key.loc[i, 'translation_2'] if v == '2' else 'tie'
                for i, v in c.items()]
        prefs[Path(f).stem] = pd.Series(pref, index=d.index)
        w = pd.Series(pref).value_counts()
        a, b = w.get(systems[0], 0), w.get(systems[1], 0)
        print(f'{Path(f).stem}: {systems[0]} {a} | {systems[1]} {b} | tie {w.get("tie", 0)} | sign test p={binomtest(a, a + b).pvalue:.4f}')
    P = pd.DataFrame(prefs)
    maj = P.apply(lambda r: r.value_counts().idxmax() if r.value_counts().max() >= 2 else 'tie', axis=1)
    w = maj.value_counts(); a, b = w.get(systems[0], 0), w.get(systems[1], 0)
    print(f'majority: {systems[0]} {a} | {systems[1]} {b} | tie/no-majority {w.get("tie", 0)} | p={binomtest(a, a + b).pvalue:.4f}')
    cols = list(P.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            x, y = P[cols[i]], P[cols[j]]
            po = (x == y).mean()
            pe = sum((x == s).mean() * (y == s).mean() for s in set(x) | set(y))
            print(f'  agreement {cols[i]} vs {cols[j]}: {po:.2f} raw, Cohen kappa {(po - pe) / (1 - pe):.2f}')
    P.assign(majority=maj).to_csv(OUT / 'scored.csv')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--a'); ap.add_argument('--b')
    ap.add_argument('--a_name', default='lora_new_embeddings'); ap.add_argument('--b_name', default='lora_only')
    ap.add_argument('--n', type=int, default=60); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--score', nargs='*')
    x = ap.parse_args()
    score(x.score) if x.score else make(x.a, x.b, x.a_name, x.b_name, x.n, x.seed)
