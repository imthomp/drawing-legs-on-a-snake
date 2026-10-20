"""prep_ref_judge.py — Full-training reference for a held-out split: package the held-out-character sentences of the
matched 50-pair run (mean init, every mined pair of each held-out character; results/unk_v3_few<sfx>/<model>/) as
results/unk_v3_zs<sfx>/<model>/zs_preds_full50.json, so the judge scores mean, the dictionary prior, and full training
on the same sentences in one family. Usage: PYTHONPATH=src python src/prep_ref_judge.py MODEL SUFFIX"""
import glob
import json
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
m, sfx = sys.argv[1], sys.argv[2]
cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
held = U.load_heldout(); aff = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{sfx}.json'))['heldout_chars'])
sel = [i for i, z in enumerate(aff.zh) if H & set(z)]
fs = glob.glob(str(ROOT / 'results' / f'unk_v3_few{sfx}' / m / 'mean_cjk_few50*_heldout_affected_step*.json'))
d = json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))))
assert len(d['predictions']) == len(aff)
ref = json.load(open(ROOT / 'results' / f'unk_v3_zs{sfx}' / m / 'zs_preds_mean.json'))['predictions']; assert len(ref) == len(sel)
json.dump({'variant': 'full50', 'predictions': [d['predictions'][i] for i in sel]}, open(ROOT / 'results' / f'unk_v3_zs{sfx}' / m / 'zs_preds_full50.json', 'w'), ensure_ascii=False)
print(m, sfx, len(sel), 'sentences')
