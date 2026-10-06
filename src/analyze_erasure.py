"""analyze_erasure.py — Paired bootstrap of radical-probe vs shuffled-probe (and vs random) erasure, per position (Holm within model x control).
Output: results/concept_erasure_v2/paired_tests.csv  (delta = COMET(radical) - COMET(control); negative = radical more harmful)"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent.parent / 'results' / 'concept_erasure_v2'
rows = []
for m in ['opus-mt', 'nllb-600M']:
    pts = sorted({Path(f).stem.split(f'{m}_radical_')[1] for f in glob.glob(str(R / f'{m}_radical_*.json'))})
    for p in pts:
        r = np.array(json.load(open(R / f'{m}_radical_{p}.json'))['comet_scores'])
        for ctrl in ['scrambled', 'random']:
            c = np.array(json.load(open(R / f'{m}_{ctrl}_{p}.json'))['comet_scores'])
            d = r - c
            bm = d[np.random.default_rng(0).integers(0, len(d), (10_000, len(d)))].mean(1)
            pv = max(2 * min((bm >= 0).mean(), (bm <= 0).mean()), 1e-4)
            rows.append(dict(model=m, point=p, control=ctrl, delta=float(d.mean()), p=pv))
df = pd.DataFrame(rows)
from analyze_v8 import holm  # Holm within (model, control) over all erasure positions
df['p_holm'] = np.nan
for _, g in df.groupby(['model', 'control']):
    df.loc[g.index, 'p_holm'] = holm(g.p.values)
df.to_csv(R / 'paired_tests.csv', index=False)
print(df.round(4).to_string(index=False))
