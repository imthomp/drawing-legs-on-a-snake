"""paperA_checks.py — Facts Paper A states that no other script records:
 1. unaffected sentences are untouched: on the 500-sentence newstest sample, outputs of the frozen fix (mean_cjk) vs the
    untouched model, split by whether the sentence contains an NLLB-unknown character (identical share)
 2. cost: new rows added, rows that receive training data, added parameters, training wall-clock (from SLURM, if given)
 3. Traditional/Cantonese: unknown chars in yue_Hant affected sentences that never occur in cmn_Hant, and how many of
    them have mined Traditional training pairs
 4. name-target sanity: share of name targets that are ordinary English words (lowercase form in /usr/share/dict/words
    and not capitalized-only), the likeliest false positives
 5. benchmark size: sentences affected for at least one of the four models vs for NLLB
Output: results/paperA_checks.json (merged, not overwritten)"""
import glob
import json
import re
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

import name_recovery as N
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
OUT = R / 'paperA_checks.json'
res = json.load(open(OUT)) if OUT.exists() else {}


def last(p):
    fs = glob.glob(str(p)); return json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1))))) if fs else None


cfg = U.MODELS['nllb-600M']; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
news = U.load_eval_sets()['newstest']
aff = np.array([bool(unknown & set(z)) for z in news.zh])
for m in ['nllb-600M', 'nllb-3.3B']:
    a = last(R / 'unk_v3' / m / 'unk_newstest_all_step*.json')['predictions']; b = last(R / 'unk_v3' / m / 'mean_cjk_newstest_all_step*.json')['predictions']
    same = np.array([x == y for x, y in zip(a, b)])
    res[f'unaffected_identical_{m}'] = float(same[~aff].mean()); res[f'affected_identical_{m}'] = float(same[aff].mean())
    res['newstest_n'] = int(len(news)); res['newstest_unaffected_n'] = int((~aff).sum())
st = json.load(open(ROOT / 'data' / 'unk_train_stats_k50.json'))
res['rows_added'] = len(unknown); res['rows_trained'] = st['chars_kept']; res['mined_pairs'] = st['pairs']
for m in ['nllb-600M', 'nllb-3.3B']:
    from transformers import AutoConfig
    d = AutoConfig.from_pretrained(U.MODELS[m]['id']).d_model
    res[f'params_added_{m}'] = len(unknown) * d; res[f'd_model_{m}'] = d
    res[f'params_total_{m}'] = {'nllb-600M': 615_000_000, 'nllb-3.3B': 3_300_000_000}[m]  # nominal sizes (model names)
cmn = U.load_hant('cmn'); yue = U.load_hant('yue')
cu = {c for z in cmn.zh for c in z} & unknown; yu = {c for z in yue.zh for c in z} & unknown
only = yu - cu
ht = json.load(open(ROOT / 'data' / 'unk_train_stats_hant_k50.json'))
pairs = [json.loads(l)['zh'] for l in open(ROOT / 'data' / 'unk_train_pairs_hant_k50.jsonl', encoding='utf-8')]
trained = {c for z in pairs for c in z} & unknown
res.update(hant_cmn_unknown=len(cu), hant_yue_unknown=len(yu), hant_yue_only=len(only), hant_yue_only_trained=len(only & trained),
           hant_yue_only_chars=''.join(sorted(only)), hant_yue_affected=int(sum(bool(set(z) & unknown) for z in yue.zh)),
           hant_yue_affected_by_only=int(sum(bool(set(z) & only) for z in yue.zh)))
words = {w.strip() for w in open('/usr/share/dict/words') if w.strip().islower()}
held = U.load_heldout(); df = held[[bool(unknown & set(z)) for z in held.zh]]
T = [w for z, e in zip(df.zh, df.en) for w in N.targets(z, e, unknown)]
common = [w for w in T if w.lower() in words]
res.update(name_targets=len(T), name_targets_english_words=len(common), name_targets_english_word_examples=sorted(set(common))[:40])
B = [json.loads(l) for l in open(ROOT / 'release' / 'oov_benchmark_zh_en.jsonl', encoding='utf-8')]
res.update(bench_n=len(B), bench_nllb_affected=sum(bool(b['unknown_chars'].get('nllb-600M')) for b in B),
           bench_models=sorted(B[0]['unknown_chars']))
json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
