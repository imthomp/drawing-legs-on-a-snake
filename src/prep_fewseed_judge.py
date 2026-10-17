"""prep_fewseed_judge.py — Few-shot structure check with new seeds: package the held-out-character sentences of the
seed-1/2 few-shot runs (1 or 2 pairs per held-out char, pair sample and training seed = s; inits mean / radical /
pred_struct) as zs_preds_few<n>_<init>_ps<s>.json under results/unk_v3_zs_fewseed/<model>/ for llm_word_judge.py
(--suffix _fewseed). Seed 0 is in results/unk_v3_zs_fewjudge/. Usage: PYTHONPATH=src python src/prep_fewseed_judge.py MODEL"""
import glob
import json
import re
import shutil
import sys
from pathlib import Path

from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
m = sys.argv[1]
out = ROOT / 'results' / 'unk_v3_zs_fewseed' / m; out.mkdir(parents=True, exist_ok=True)
shutil.copy(ROOT / 'data' / f'zs_heldout_chars_{m}.json', ROOT / 'data' / f'zs_heldout_chars_{m}_fewseed.json')
cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
held = U.load_heldout(); aff = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}.json'))['heldout_chars'])
sel = [i for i, z in enumerate(aff.zh) if H & set(z)]
names = []
for n in [1, 2]:
    for ps in [1, 2]:
        for v in ['mean', 'radical', 'pred_struct']:
            tag = f'mean_cjk_s{ps}_few{n}' + ('' if v == 'mean' else f'_{v}') + f'_ps{ps}'
            fs = glob.glob(str(ROOT / 'results' / 'unk_v3_few' / m / f'{tag}_heldout_affected_step*.json'))
            d = json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))))
            name = f'few{n}_{v}_ps{ps}'
            json.dump({'variant': name, 'predictions': [d['predictions'][i] for i in sel]}, open(out / f'zs_preds_{name}.json', 'w'), ensure_ascii=False)
            names.append(name)
print(' '.join(names))
