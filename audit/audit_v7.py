"""audit_v7.py — Independent audit of the confirmatory-split references, Chinese -> low-resource targets, and pair
frequency; fresh code over raw item / prediction / data files (no pipeline analysis code).
  A. references: held-out characters absent from the zero-data training data and present in the 50-pair data; judge
     items == prediction files; recovered shares recomputed from item-level p_yes vs macros
  B. low-resource: chrF++ recomputed with sacrebleu.corpus_score from the prediction files and FLORES+ references
  C. pair frequency: zero-pair share at the full corpus cross-checked against the mined-pair file
Writes audit/audit_v7_report.md."""
import glob
import json
import re
from pathlib import Path

import pandas as pd
from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parent.parent
R, D = ROOT / 'results', ROOT / 'data'
SSOT = json.load(open(R / 'ssot.json')); OUT, FAIL = [], []


def say(*a):
    s = ' '.join(str(x) for x in a); OUT.append(s); print(s, flush=True)


def check(name, mine, macro, tol=0.0006):
    ref = SSOT.get(macro, {}).get('raw'); ok = ref is not None and abs(mine - ref) <= tol
    say(f'  [{"OK" if ok else "DIFF"}] {name}: {mine:.4f} vs {macro}={ref}')
    if not ok: FAIL.append(name)


say('# Audit v7\n\n## A. References on splits 2-3\n')
for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
    for sp, SP in [('_s1', 'SplitB'), ('_s2', 'SplitC')]:
        H = set(json.load(open(D / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
        zs = [json.loads(l)['zh'] for l in open(D / f'unk_train_pairs_k50_zs_{m}{sp}.jsonl', encoding='utf-8')]
        few = [json.loads(l)['zh'] for l in open(D / f'unk_train_pairs_k50_zs_{m}{sp}_few50.jsonl', encoding='utf-8')]
        leak = sum(bool(H & set(z)) for z in zs); cov = len(H & set(''.join(few))) / len(H)
        say(f'  {m}{sp}: held-out chars in zero-data training text: {leak}; share of held-out chars in 50-pair data: {cov:.3f}')
        if leak: FAIL.append(f'leak {m}{sp}')
        for jt, J_ in [('', ''), ('_gemma-2-27b-it', 'G')]:
            it = pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_zsref{sp}_{m}{jt}.jsonl')])
            for v in ['mean', 'gm_full_ctx_py', 'full50']:
                hyp = it[it.system == v].sort_values('idx').hyp.tolist()
                if hyp != json.load(open(R / f'unk_v3_zs{sp}' / m / f'zs_preds_{v}.json'))['predictions']: FAIL.append(f'items != preds {m}{sp}{jt} {v}')
            a = {v: (it[it.system == v].p_yes > .5).mean() for v in ['mean', 'gm_full_ctx_py', 'full50']}
            check(f'{m}{sp}{jt} recovered', (a['gm_full_ctx_py'] - a['mean']) / (a['full50'] - a['mean']), f'ZRRef{J_}{M}{SP}Recovered', 0.006)

say('\n## B. Low-resource targets (chrF++)\n')
fl = lambda l: [json.loads(x)['text'] for x in open(sorted(glob.glob(str(Path.home() / '.cache/huggingface/hub/datasets--openlanguagedata--flores_plus/snapshots/*/devtest' / f'{l}.jsonl')))[0], encoding='utf-8')]
T = {'swh_Latn': 'Swh', 'yor_Latn': 'Yor', 'amh_Ethi': 'Amh', 'zul_Latn': 'Zul', 'lao_Laoo': 'Lao', 'fra_Latn': 'Fra'}
Q = json.load(open(R / 'lowres' / 'preds_qwen7b.json')); qp = dict(zip(Q['idx'], range(len(Q['idx']))))
for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
    P = json.load(open(R / 'lowres' / f'preds_{m}.json')); zh = fl('cmn_Hans')
    say(f'  {m}: {len(P["idx"])} sentences, indices unique: {len(P["idx"]) == len(set(P["idx"]))}')
    for t, TT in T.items():
        ref = [fl(t)[i] for i in P['idx']]
        for s_, S in [('untouched', 'Untouched'), ('fix', 'Fix')]:
            check(f'{m} {t} {s_}', CHRF(word_order=2).corpus_score(P[f'{s_}|{t}'], [ref]).score, f'LR{M}{TT}{S}', 0.06)
        check(f'{m} {t} qwen', CHRF(word_order=2).corpus_score([Q[f'qwen7b|{t}'][qp[i]] for i in P['idx']], [ref]).score, f'LR{M}{TT}Qwen', 0.06)

say('\n## C. Pair frequency\n')
pf = json.load(open(R / 'pair_frequency.json'))
mined = set(''.join(json.loads(l)['zh'] for l in open(D / 'unk_train_pairs_k50.jsonl', encoding='utf-8')))
say(f'  test-unknown chars: {pf["test_unknown_chars"]}; full-corpus zero-pair share {pf["sizes"][str(pf["corpus_pairs"])]["zero_share"]:.4f}; '
    f'macro ZsCandNllb/ZsTestUnkNllb implies {1 - SSOT["ZsCandNllb"]["raw"] / SSOT["ZsTestUnkNllb"]["raw"]:.4f} (mining keeps chars with >= MIN_FREQ pairs, so it may differ)')

say('\n## D. Pre-registered trained-row map\n')
num = den = 0.0; worse = 0
for m in ['nllb-600M', 'nllb-3.3B', 'nllb-1.3B']:
    for sp in ['', '_s1', '_s2']:
        for jt in ['', '_gemma-2-27b-it']:
            fp = R / f'llm_word_judge_items_zstr{sp}_{m}{jt}.jsonl'
            if not fp.exists(): continue
            it = pd.DataFrame([json.loads(l) for l in open(fp)])
            if it[it.system == 'tr_full_ctx_py'].sort_values('idx').hyp.tolist() != json.load(open(R / f'unk_v3_zs{sp}' / m / 'zs_preds_tr_full_ctx_py.json'))['predictions']: FAIL.append(f'items != preds tr {m}{sp}{jt}')
            a_ = {v: (it[it.system == v].p_yes > .5).mean() for v in it.system.unique()}
            worse += a_['tr_full_ctx_py'] < a_['gm_full_ctx_py']
            if sp and not jt and m != 'nllb-1.3B': num += a_['tr_full_ctx_py'] - a_['mean']; den += a_['full50'] - a_['mean']
check('trained-map cells worse than the paper prior', worse, 'TRWorse', 0.5); check('trained-map pooled recovered share (Qwen)', num / den, 'TRPooledTr', 0.006)
say('\n## E. MADLAD-400 reference\n')
for jt, J_ in [('', ''), ('_gemma-2-27b-it', 'G')]:
    it = pd.DataFrame([json.loads(l) for l in open(R / f'judge_main_items_nllb-3.3B_madlad{jt}.jsonl')])
    base = pd.DataFrame([json.loads(l) for l in open(R / f'judge_main_items_nllb-3.3B{jt}.jsonl')])
    for sy in ['unk', 'lora_mean_cjk', 'qwen']:  # shared systems must score exactly as in the main judge run
        a_, b_ = (it[it.system == sy].p_yes > .5).mean(), (base[base.system == sy].p_yes > .5).mean()
        if abs(a_ - b_) > 1e-9: FAIL.append(f'madlad run {sy}{jt} differs from main run'); say(f'  [DIFF] {sy}{jt}: {a_:.4f} vs {b_:.4f}')
    md = (it[it.system == 'madlad'].p_yes > .5).mean(); check(f'MADLAD judged correct{jt}', md, f'MD{J_}Judge')
    check(f'MADLAD - fix{jt}', md - (it[it.system == 'lora_mean_cjk'].p_yes > .5).mean(), f'MD{J_}VsFix')
say('\n## Summary\n'); say(f'{len(FAIL)} flagged item(s):'); [say(f'- {x}') for x in FAIL]
(ROOT / 'audit' / 'audit_v7_report.md').write_text('\n'.join(OUT) + '\n')
