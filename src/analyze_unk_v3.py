"""analyze_unk_v3.py — Unknown-character fix across models (results/unk_v3/<model>/), paired bootstrap.
Contrasts per model & eval set: each condition vs <unk>; lora_mean_cjk vs lora_unk (data-matched);
mean_cjk vs lora_unk; lora_comp_nbrs vs lora_mean_cjk (does radical structure help?).
Output: results/unk_v3_stats.csv"""
import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import norm
import pandas as pd

R = Path(__file__).resolve().parent.parent / 'results' / 'unk_v3'
CONTRASTS = [('lora_unk', 'unk'), ('mean_cjk', 'unk'), ('lora_mean_cjk', 'unk'), ('lora_comp_nbrs', 'unk'),
             ('lora_mean_cjk', 'lora_unk'), ('mean_cjk', 'lora_unk'), ('lora_comp_nbrs', 'lora_mean_cjk'),
             ('selrad', 'unk'), ('mean_cjk', 'selrad'), ('selradknown', 'unk'), ('lora_selrad', 'unk'),
             ('lora_mean_cjk', 'lora_selrad'), ('lora_selrad', 'lora_unk'),
             ('selpinyin', 'unk'), ('lora_selpinyin', 'unk'), ('lora_mean_cjk', 'lora_selpinyin'), ('mean_cjk', 'selpinyin'),
             ('lora_compemb', 'unk'), ('lora_mean_cjk', 'lora_compemb'), ('qwen', 'unk'), ('lora_mean_cjk', 'qwen'), ('lora_pinyin_str', 'lora_mean_cjk'), ('lora_pinyin_str', 'unk'), ('lora_pinyin_shuf', 'lora_mean_cjk'), ('lora_mean_pinyin', 'lora_mean_cjk'), ('lora_pinyin_shuf', 'unk'), ('lora_mean_pinyin', 'unk'), ('selgloss', 'unk'), ('lora_selgloss', 'unk'), ('lora_mean_cjk', 'lora_selgloss'), ('selvariant', 'unk'), ('lora_selvariant', 'unk'), ('lora_mean_cjk', 'lora_selvariant')]  # Saunders-style inference-only decomposition (selective_heldout.py)


def final(model, cond, ev):
    fs = glob.glob(str(R / model / f'{cond}_{ev}_step*.json'))
    if not fs:
        return None
    f = max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))
    return np.array(json.load(open(f))['comet_scores'])


rows = []
for mdir in sorted(p for p in R.iterdir() if p.is_dir()):
    m = mdir.name
    evs = sorted({re.sub(r'^(lora_)?[a-z_]+?_(?=(newstest|unseen|heldout))', '', Path(f).stem).rsplit('_step', 1)[0]
                  for f in glob.glob(str(mdir / '*_step*.json'))})
    for ev in evs:
        for a, b in CONTRASTS:
            x, y = final(m, a, ev), final(m, b, ev)
            if x is None or y is None:
                continue
            d = x - y
            bm = d[np.random.default_rng(0).integers(0, len(d), (10_000, len(d)))].mean(1)
            # two-sided p from the bootstrap SE (normal approx.): not floored at 1/B, so Holm over a large family is meaningful
            p = float(2 * norm.sf(abs(d.mean()) / bm.std(ddof=1))) if bm.std() > 0 else 1.0
            rows.append(dict(model=m, eval=ev, cond=a, ref=b, n=len(d), comet=float(x.mean()), ref_comet=float(y.mean()),
                             delta=float(d.mean()), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)), p=p))
df = pd.DataFrame(rows)
from analyze_v8 import holm  # Holm over the Table-1 family: every held-out contrast, all models
df['p_holm'] = np.nan
h = df['eval'] == 'heldout_affected'
df.loc[h, 'p_holm'] = holm(df.loc[h, 'p'].values)
df.to_csv(R.parent / 'unk_v3_stats.csv', index=False)
pd.set_option('display.width', 220)
print(df.round(4).to_string(index=False))

# ── MetricX-24 (score_metricx.py) on the held-out affected set; sign flipped so positive = better ────────────
def final_mx(model, cond):
    f = R / model / f'{cond}_heldout_affected_metricx.json'
    return -np.array(json.load(open(f))['metricx24']) if f.exists() else None


mx = []
for mdir in sorted(p for p in R.iterdir() if p.is_dir()):
    for a, b in CONTRASTS:
        x, y = final_mx(mdir.name, a), final_mx(mdir.name, b)
        if x is None or y is None:
            continue
        d = x - y
        bm = d[np.random.default_rng(0).integers(0, len(d), (10_000, len(d)))].mean(1)
        p = float(2 * norm.sf(abs(d.mean()) / bm.std(ddof=1))) if bm.std() > 0 else 1.0
        mx.append(dict(model=mdir.name, cond=a, ref=b, n=len(d), metricx=float(-x.mean()), ref_metricx=float(-y.mean()),
                       delta=float(d.mean()), lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)), p=p))
mx = pd.DataFrame(mx)
mx['p_holm'] = holm(mx.p.values)  # own family: all MetricX contrasts, all models
mx.to_csv(R.parent / 'unk_v3_metricx_stats.csv', index=False)
print(mx.round(3).to_string(index=False))
