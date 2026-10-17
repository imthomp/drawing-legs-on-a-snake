"""prep_zscomp_judge.py — Compositional structure on characters without data: package the held-out-character sentences
of the two LoRA runs trained on the zero-data split (results/unk_v3_zscomp/<model>/: lora_mean_cjk = character rows, the
held-out ones never trained; lora_compemb = unknown characters decomposed into components, unknown components get rows
trained inside OTHER characters) as zs_preds_<cond>.json under results/unk_v3_zs_comp/<model>/, so llm_word_judge.py
(--suffix _comp --zs_ref lora_mean_cjk) judges them on the held-out characters.
Also: compemb (frozen, component rows only), lora_mean_cjk_weighted (LoRA, held-out rows start from the weighted
dictionary prior), and the frozen zero-data fix with mean / weighted init (frozen_mean, frozen_weighted).
Usage: PYTHONPATH=src python src/prep_zscomp_judge.py MODEL"""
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
out = ROOT / 'results' / 'unk_v3_zs_comp' / m; out.mkdir(parents=True, exist_ok=True)
shutil.copy(ROOT / 'data' / f'zs_heldout_chars_{m}.json', ROOT / 'data' / f'zs_heldout_chars_{m}_comp.json')
cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
held = U.load_heldout(); aff = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}.json'))['heldout_chars'])
sel = [i for i, z in enumerate(aff.zh) if H & set(z)]
for c in ['lora_mean_cjk', 'lora_compemb', 'compemb', 'lora_mean_cjk_weighted']:
    fs = glob.glob(str(ROOT / 'results' / 'unk_v3_zscomp' / m / f'{c}_heldout_affected_step*.json'))
    if not fs:
        print('missing', c); continue
    d = json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))))
    assert len(d['predictions']) == len(aff)
    json.dump({'variant': c, 'predictions': [d['predictions'][i] for i in sel]}, open(out / f'zs_preds_{c}.json', 'w'), ensure_ascii=False)
for v, name in [('mean', 'frozen_mean'), ('gloss_mapped2_pinyin1', 'frozen_weighted')]:  # frozen zero-data fix, same sentences
    z = json.load(open(ROOT / 'results' / 'unk_v3_zs' / m / f'zs_preds_{v}.json'))['predictions']
    assert len(z) == len(sel)
    json.dump({'variant': name, 'predictions': z}, open(out / f'zs_preds_{name}.json', 'w'), ensure_ascii=False)
print(m, len(sel), 'sentences packaged')
