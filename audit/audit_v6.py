"""audit_v6.py — Independent audit of the main-track additions (after audit_v5): fresh code over raw item / prediction /
data files; does not import the pipeline's analysis code.
  A. contextual dictionary priors on real gaps (zsrich, all splits, both judges): judge items == prediction files, same
     sentence set as the pool, shared mean arm identical to the original zero-data run, rates and deltas vs macros
  B. recovered share of full training, recomputed; confirmation-split range
  C. forgetting, all five settings: data integrity (no held-out token in training text, placeholders absent from
     original text, substitution exact), rates, clustered CI for the encoder gloss, gap closed vs macros
  D. component-meaning control (zscompmean): rates vs macros
  E. every macro used in the rebuilt tables (table_zs, table_forget) is defined and sourced
Writes audit/audit_v6_report.md."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import unk_embedding_init as U  # data loader only (file IO)

ROOT = Path(__file__).resolve().parent.parent
R, D, L = ROOT / 'results', ROOT / 'data', ROOT / 'latex'
SSOT = json.load(open(R / 'ssot.json'))
OUT, FAIL = [], []
WORD = re.compile(r'\b[^\W\d_]{3,}\b')


def say(*a):
    s = ' '.join(str(x) for x in a); OUT.append(s); print(s, flush=True)


def check(name, mine, macro, tol=0.0006):
    if macro not in SSOT: say(f'  [MISSING] {name}: {macro}'); FAIL.append(name); return
    ref = SSOT[macro]['raw']; ok = ref is not None and abs(mine - ref) <= tol
    say(f'  [{"OK" if ok else "DIFF"}] {name}: {mine:.4f} vs {macro}={ref if ref is None else round(ref, 4)}')
    if not ok: FAIL.append(name)


MM = {'nllb-600M': 'Nllb', 'nllb-1.3B': 'NllbMid', 'nllb-3.3B': 'NllbBig'}
RV = {'gm_first_static': 'FirstStatic', 'gm_full_ctx': 'FullCtx', 'gm_full_ctx_py': 'FullCtxPy', 'gm_joint_py_var': 'JointPyVar'}
held = U.load_heldout()

say('# Audit v6\n'); say('## A. Contextual dictionary priors (real gaps)\n')
for m in MM:
    for sp, SP in [('', ''), ('_s1', 'SplitB'), ('_s2', 'SplitC')]:
        for jt, J_ in [('', ''), ('_gemma-2-27b-it', 'G')]:
            fp = R / f'llm_word_judge_items_zsrich{sp}_{m}{jt}.jsonl'
            if not fp.exists(): continue
            it = pd.DataFrame([json.loads(l) for l in open(fp)]); it['ok'] = (it.p_yes > .5).astype(float)
            H = set(json.load(open(D / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
            pool = [z for z in held.zh if H & set(z)]
            srcs = it[it.system == 'mean'].sort_values('idx').src.str.replace('【', '').str.replace('】', '').tolist()
            W = it.pivot(index='idx', columns='system', values='ok')
            mism = [v for v in RV if v in W and it[it.system == v].sort_values('idx').hyp.tolist() != json.load(open(R / f'unk_v3_zs{sp}' / m / f'zs_preds_{v}.json'))['predictions']]
            say(f'  {m}{sp}{" gemma" if jt else ""}: {len(W)} sentences, pool match {srcs == pool}, items != preds for {mism or "none"}')
            if srcs != pool or mism: FAIL.append(f'zsrich integrity {m}{sp}{jt}')
            M = MM[m] + SP
            for v, V in RV.items():
                if v in W:
                    check(f'{m}{sp}{jt} {v} delta', (W[v] - W['mean']).mean(), f'ZR{J_}{M}{V}Delta')
            if sp == '' and jt == '':
                z = pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_zs_{m}.jsonl')])
                same = abs((z[z.system == 'mean'].p_yes > .5).mean() - W['mean'].mean()) < 1e-9
                say(f'    mean arm identical to the original zero-data run: {same}')
                if not same: FAIL.append(f'mean arm {m}')

say('\n## B. Recovered share and confirmation range\n')
for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
    f = pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_few50_{m}.jsonl')]); ref = (f[f.system == 'few50_mean'].p_yes > .5).mean()
    it = pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_zsrich_{m}.jsonl')]); mn = (it[it.system == 'mean'].p_yes > .5).mean()
    for v, mac in [('gm_full_ctx_py', f'ZRRecoveredPy{M}'), ('gm_joint_py_var', f'ZRRecovered{M}')]:
        b = (it[it.system == v].p_yes > .5).mean(); check(f'{m} recovered share {v}', (b - mn) / (ref - mn), mac, 0.006)
    # the 50-pair reference and the zero-data run use the same sentences
    fi = f[f.system == 'few50_mean'].sort_values('idx').src.tolist(); zi = it[it.system == 'mean'].sort_values('idx').src.tolist()
    say(f'  {m}: 50-pair reference and zero-data run judged on identical marked sources: {fi == zi}')
    if fi != zi: FAIL.append(f'reference sentence mismatch {m}')
ds = []
for m in ['nllb-600M', 'nllb-3.3B']:
    for sp in ['_s1', '_s2']:
        it = pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_zsrich{sp}_{m}.jsonl')]); it['ok'] = (it.p_yes > .5).astype(float)
        W = it.pivot(index='idx', columns='system', values='ok'); ds.append((W['gm_full_ctx_py'] - W['mean']).mean())
check('confirmation min', min(ds), 'ZRConfMin', 0.0006); check('confirmation max', max(ds), 'ZRConfMax', 0.0006)

say('\n## C. Forgetting, all settings\n')
FS = {'zh-nllb': 'ZhNllb', 'zh-madlad': 'ZhMadlad', 'zh-m2m': 'ZhMtm', 'ja-nllb': 'JaNllb', 'de-nllb': 'DeNllb'}
for st, ST in FS.items():
    d = D / 'forget' / st; meta = json.load(open(d / 'meta.json')); H, F, sub = set(meta['H']), set(meta['F']), meta['sub']; de = meta['lang'] == 'de'
    tr = [json.loads(l) for l in open(d / 'train.jsonl', encoding='utf-8')]; te = [json.loads(l) for l in open(d / 'test.jsonl', encoding='utf-8')]
    toks = (lambda z: set(WORD.findall(z))) if de else (lambda z: set(z))
    leak = sum(bool(H & toks(x['zh_orig'])) for x in tr)
    ph = set(sub.values()); orig_ph = sum(bool(ph & set(x['zh_orig'])) for x in tr + te)
    if de:
        pat = re.compile(r'\b(' + '|'.join(re.escape(w) for w in sorted(F, key=len, reverse=True)) + r')\b')
        exact = all(pat.sub(lambda mm: sub[mm.group(1)], x['zh_orig']) == x['zh'] for x in tr + te)
    else:
        exact = all(''.join(sub.get(c, c) for c in x['zh_orig']) == x['zh'] for x in tr + te)
    say(f'  {st}: |F|={len(F)} |H|={len(H)} train={len(tr)} test={len(te)}; held-out token in training text: {leak}; placeholders in original text: {orig_ph}; substitution exact: {exact}')
    if leak or orig_ph or not exact: FAIL.append(f'forget integrity {st}')
    J = pd.read_csv(d / 'judge.csv'); J['ok'] = (J.p_yes > .5).astype(float); W = J.pivot(index='idx', columns='init', values='ok')
    ctx = 'gloss_full_ctx_mapped' if de else 'gloss_ctx'
    gap = (W[ctx].mean() - W['mean'].mean()) / (W['oracle'].mean() - W['mean'].mean())
    check(f'{st} gap closed (encoder gloss)', gap, f'FP{ST}GlossCtxGap', 0.006)
    key = np.array([next(w for w in WORD.findall(x['zh_orig']) if w in H) if de else next(c for c in x['zh_orig'] if c in H) for x in te])
    dd = (W[ctx] - W['mean']).values; grp = pd.Series(np.arange(len(dd))).groupby(key[W.index]).apply(list).tolist()
    idx = np.random.default_rng(5).integers(0, len(grp), (4000, len(grp))); sm = np.array([dd[g].sum() for g in grp]); ct = np.array([len(g) for g in grp])
    cb = sm[idx].sum(1) / ct[idx].sum(1)
    say(f'    encoder gloss - mean: {100 * dd.mean():+.1f} pts, clustered 95% CI [{100 * np.percentile(cb, 2.5):+.1f}, {100 * np.percentile(cb, 97.5):+.1f}]')

say('\n## D. Component-meaning control\n')
for m in MM:
    it = pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_zscompmean_{m}.jsonl')]); it['ok'] = (it.p_yes > .5).astype(float)
    W = it.pivot(index='idx', columns='system', values='ok')
    check(f'{m} component meanings delta', (W['comp_meaning_ctx'] - W['mean']).mean(), f'ZR{MM[m]}CompMeaningDelta')

say('\n## E. Rebuilt tables\n')
defined = set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', (L / 'generated' / 'macros.tex').read_text()))
for t in ['table_zs.tex', 'table_forget.tex']:
    used = set(re.findall(r'\\([A-Z][A-Za-z]+)', (L / 'generated' / t).read_text())) - {'Huge'}
    used = {u for u in used if u.startswith(('ZsJ', 'ZR', 'FS', 'FP', 'Zs'))}
    miss = [u for u in used if u not in defined or u not in SSOT]
    say(f'  {t}: {len(used)} data macros, undefined or unsourced: {miss}')
    if miss: FAIL.append(f'table macros {t}')

say('\n## Summary\n'); say(f'{len(FAIL)} flagged item(s):'); [say(f'- {x}') for x in FAIL]
(ROOT / 'audit' / 'audit_v6_report.md').write_text('\n'.join(OUT) + '\n')
