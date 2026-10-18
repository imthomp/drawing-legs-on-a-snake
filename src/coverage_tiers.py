"""coverage_tiers.py — Coverage of the 2013 Table of General Standard Chinese Characters (通用规范汉字表; Unihan kTGH
serial numbers: tier 1 = 1-3500 common, tier 2 = 3501-6500, tier 3 = 6501-8105) by each model's vocabulary, and the
tiers of the NLLB-unknown characters in the test pool. Merges into results/paperA_checks.json."""
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
tier = {}
for l in open(ROOT / 'data' / 'unihan' / 'Unihan_OtherMappings.txt', encoding='utf-8'):
    if '\tkTGH\t' in l:
        cp, _, v = l.rstrip('\n').split('\t'); n = int(v.split(':')[1])
        tier[chr(int(cp[2:], 16))] = 1 if n <= 3500 else 2 if n <= 6500 else 3
res = json.load(open(ROOT / 'results' / 'paperA_checks.json'))
sizes = Counter(tier.values()); res['tier_sizes'] = {str(k): v for k, v in sorted(sizes.items())}
for m in ['nllb-600M', 'm2m100-1.2B', 'opus-mt', 'madlad-3b']:
    c = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(c['id'], **c['tok_kw'])
    unk = {ch for ch in tier if tok.unk_token_id in tok(ch, add_special_tokens=False)['input_ids']}
    res[f'tier_unknown_{m}'] = {str(t): sum(1 for ch in unk if tier[ch] == t) for t in (1, 2, 3)}
    print(m, res[f'tier_unknown_{m}'], flush=True)
c = U.MODELS['nllb-600M']; tok = AutoTokenizer.from_pretrained(c['id'], **c['tok_kw'])
held = U.load_heldout(); pool_unk = {ch for z in held.zh for ch in z if ch in set(U.cjk_range()) and tok.unk_token_id in tok(ch, add_special_tokens=False)['input_ids']}
res['tier_test_unknown_nllb'] = {str(t): sum(1 for ch in pool_unk if tier.get(ch) == t) for t in (1, 2, 3)} | {'none': sum(1 for ch in pool_unk if ch not in tier)}
print('test-pool NLLB-unknown by tier', res['tier_test_unknown_nllb'], 'sizes', res['tier_sizes'])
json.dump(res, open(ROOT / 'results' / 'paperA_checks.json', 'w'), indent=1, ensure_ascii=False)
