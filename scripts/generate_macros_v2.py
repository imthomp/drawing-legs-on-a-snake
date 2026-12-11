"""
generate_macros_v2.py — Single writer of results/ssot.json and latex/macros.tex for paper v2.

Reads ONLY the corrected result files (audit 2026-09-29 onward):
  results/v8_stats.csv, results/zhja_v2_stats.csv, results/unk_stats.csv,
  results/concept_erasure_v2/*_results.csv, results/probing/crossscript_probe_v2b.csv,
  results/llm_eval/judgments_v2_*.csv, results/coverage_stats.json, data/unk_train_stats_k50*.json,
  src/finetune_experiment_v8.py (hyperparameters, parsed with ast — not imported).
Every value is computed here from those files; nothing is hand-typed.
"""
import ast
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
SSOT, MACROS = {}, []

MODEL = {'nllb-600M': 'Nllb', 'opus-mt': 'Opus', 'mBERT': 'Mbert', 'XLM-R-L': 'Xlmr'}
SIZE = {0: 'Zero', 50: 'Fifty', 250: 'TwoFifty', 500: 'FiveHundred', 1000: 'Thousand'}
REP = {'radicals': 'Rad', 'cangjie': 'Cangjie', 'wubi': 'Wubi', 'pinyin': 'Pinyin', 'byte': 'Byte',
       'random_index': 'RandIdx', 'morphemes': 'Morph', 'sentencepiece': 'Sp', 'selective_radicals': 'SelRad'}
CHAR_REPS = ['radicals', 'cangjie', 'wubi', 'pinyin', 'byte', 'random_index']
PART = {'Chinese': 'Zh', 'Japanese-all': 'JaAll', 'Japanese-excl': 'JaExcl', 'Korean-all': 'KoAll',
        'Korean-excl': 'KoExcl'}


def add(name, raw, display, source):
    assert re.fullmatch(r'[A-Za-z]+', name), f'bad macro name {name}'
    assert name not in SSOT, f'duplicate macro {name}'
    SSOT[name] = {'raw': raw if not isinstance(raw, (np.floating, np.integer)) else raw.item(),
                  'display': display, 'source': source}
    MACROS.append(f'\\newcommand{{\\{name}}}{{{display}}}')


def f3(x): return f'{x:.3f}'
def f2(x): return f'{x:.2f}'
def f1(x): return f'{x:.1f}'
def pct(x, d=0): return f'{100 * x:.{d}f}\\%'
def sgn(x, fmt=f3):
    t = fmt(abs(x))
    return ('' if float(t) == 0 else ('$-$' if x < 0 else '$+$')) + t
def comma(n): return f'{int(n):,}'
def pval(p, B=10_000):
    return f'$p<{1/B * 10:.3g}$'.replace('0.001', '0.001') if p <= 1 / B else (f'$p={p:.3f}$' if p >= 0.001 else '$p<0.001$')
def star(p, a=0.05): return '$^{*}$' if p < a else ''


# ── Hyperparameters / design (parsed, not imported) ───────────────────────────
src = (ROOT / 'src' / 'finetune_experiment_v8.py').read_text()
consts = {}
for node in ast.parse(src).body:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name):
                v = node.value
                if isinstance(v, ast.Call) and getattr(v.func, 'id', None) == 'dict':
                    consts[t.id] = {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords}
                    continue
                try:
                    consts[t.id] = ast.literal_eval(v)
                except ValueError:
                    pass
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
        for t, v in zip(node.targets[0].elts, node.value.elts):
            consts[t.id] = ast.literal_eval(v)
S = 'finetune_experiment_v8.py'
add('LoraR', consts['LORA']['r'], str(consts['LORA']['r']), S)
add('LoraAlpha', consts['LORA']['lora_alpha'], str(consts['LORA']['lora_alpha']), S)
add('LoraDropout', consts['LORA']['lora_dropout'], str(consts['LORA']['lora_dropout']), S)
add('LoraLR', consts['TRAIN']['lr'], '$5\\times10^{-5}$' if consts['TRAIN']['lr'] == 5e-5 else str(consts['TRAIN']['lr']), S)
add('LoraBatch', consts['TRAIN']['batch_size'], str(consts['TRAIN']['batch_size']), S)
add('LoraEpochs', consts['TRAIN']['epochs'], str(consts['TRAIN']['epochs']), S)
add('MaxLen', consts['TRAIN']['max_length'], str(consts['TRAIN']['max_length']), S)
add('NSeeds', len(consts['ALL_SEEDS']), str(len(consts['ALL_SEEDS'])), S)
add('SeedList', consts['ALL_SEEDS'], ', '.join(map(str, consts['ALL_SEEDS'])), S)
add('NReps', len(consts['REPRESENTATIONS']), str(len(consts['REPRESENTATIONS'])), S)
add('NTestSents', consts['TEST_SIZE'], str(consts['TEST_SIZE']), S)
add('NValSents', consts['VAL_SIZE'], str(consts['VAL_SIZE']), S)
add('NPoolSents', consts['POOL_SIZE'] - consts['VAL_SIZE'], comma(consts['POOL_SIZE'] - consts['VAL_SIZE']), S)
sizes = consts['TRAIN_SIZES']
add('TrainSizes', sizes, ', '.join(comma(s) for s in sizes[1:]), S)
add('NBoot', 10_000, '10,000', 'analyze_v8.py (B)')
add('MTMaxSizeWord', max(sizes), comma(max(sizes)), S)

# ── Main MT grid ─────────────────────────────────────────────────────────────
v8 = pd.read_csv(R / 'v8_stats.csv')
S = 'v8_stats.csv'
cmp_ = v8[v8.rep != 'baseline']
add('NComparisons', len(cmp_), str(len(cmp_)), S)
add('NGridReps', cmp_.rep.nunique(), str(cmp_.rep.nunique()), S)
add('NGridSizes', cmp_.train_size.nunique(), str(cmp_.train_size.nunique()), S)
add('NGridModels', cmp_.model.nunique(), str(cmp_.model.nunique()), S)
add('NSigHolm', int((cmp_.p_comet_holm < 0.05).sum()), str(int((cmp_.p_comet_holm < 0.05).sum())), S)
add('NNegDelta', int((cmp_.d_comet < 0).sum()), str(int((cmp_.d_comet < 0).sum())), S)
for split, sp in [('test', '')]:  # rare-character 'unseen' set dropped (audit B1)
    t = v8[v8.split == split]
    for m, M in MODEL.items():
        if m not in set(t.model):
            continue
        for n in sizes:
            b = t[(t.model == m) & (t.train_size == n) & (t.rep == 'baseline')].iloc[0]
            add(f'MT{sp}{M}{SIZE[n]}Base', b.comet, f3(b.comet), S)
            add(f'MT{sp}{M}{SIZE[n]}BaseBleu', b.corpus_bleu, f1(b.corpus_bleu), S)
            for rep, RP in REP.items():
                r = t[(t.model == m) & (t.train_size == n) & (t.rep == rep)].iloc[0]
                add(f'MT{sp}{M}{SIZE[n]}{RP}', r.d_comet, sgn(r.d_comet), S)
                add(f'MT{sp}{M}{SIZE[n]}{RP}Sig', r.p_comet_holm, star(r.p_comet_holm), S)
    sel = t[t.rep.isin(CHAR_REPS) & (t.train_size > 0)]  # 'after fine-tuning': exclude zero-shot (size 0)
    add(f'MT{sp}CharRepMin', -sel.d_comet.max(), f2(-sel.d_comet.max()), S)
    add(f'MT{sp}CharRepMax', -sel.d_comet.min(), f2(-sel.d_comet.min()), S)
    for rep, RP in [('morphemes', 'Morph'), ('sentencepiece', 'Sp'), ('radicals', 'Rad')]:
        s_ = t[(t.rep == rep) & (t.train_size > 0)]
        add(f'MT{sp}{RP}Min', -s_.d_comet.max(), f3(-s_.d_comet.max()), S)
        add(f'MT{sp}{RP}Max', -s_.d_comet.min(), f3(-s_.d_comet.min()), S)
t = v8[v8.split == 'test']
for m, M in [('nllb-600M', 'Nllb'), ('opus-mt', 'Opus')]:  # inference/training-time decomposition of unknown chars only
    sr = t[(t.model == m) & (t.rep == 'selective_radicals')]
    add(f'SelRad{M}Min', -sr.d_comet.max(), f3(-sr.d_comet.max()), S); add(f'SelRad{M}Max', -sr.d_comet.min(), f3(-sr.d_comet.min()), S)
    add(f'SelRad{M}NNeg', int((sr.d_comet < 0).sum()), str(int((sr.d_comet < 0).sum())), S)
    add(f'SelRad{M}NSig', int((sr.p_comet_holm < 0.05).sum()), str(int((sr.p_comet_holm < 0.05).sum())), S)
    add(f'SelRad{M}N', len(sr), str(len(sr)), S)
ft = t[t.train_size > 0]  # fine-tuned cells only
rad = ft[ft.rep == 'radicals'].set_index(['model', 'train_size']).d_comet
ctrl = ft[ft.rep.isin(['random_index', 'byte'])].groupby(['model', 'train_size']).d_comet.min()
cmax = ft[ft.rep.isin(['random_index', 'byte'])].groupby(['model', 'train_size']).d_comet.max()
add('NRadBelowBothCtrl', int((rad < ctrl).sum()), str(int((rad < ctrl).sum())), S + ' (fine-tuned cells: radicals < both byte and random_index)')
add('NRadAboveBothCtrl', int((rad > cmax).sum()), str(int((rad > cmax).sum())), S + ' (fine-tuned cells: radicals > both byte and random_index)')
add('NCells', len(rad), str(len(rad)), S)
zs = t[(t.train_size == 0) & (t.rep == 'baseline')].set_index('model').comet
th = t[(t.train_size == 1000) & (t.rep == 'baseline')].set_index('model').comet
for m, M in [('nllb-600M', 'Nllb'), ('opus-mt', 'Opus')]:
    add(f'FTGain{M}', th[m] - zs[m], sgn(th[m] - zs[m]), S + ' baseline n=1000 minus zero-shot')
# BLEU-artifact test
x = t[t.rep != 'baseline'].merge(t[t.rep == 'baseline'][['model', 'train_size', 'corpus_bleu', 'comet']],
                                 on=['model', 'train_size'], suffixes=('', '_b'))
add('NBleuCompensated', int((x.corpus_minus_sent_drop > 0).sum()), str(int((x.corpus_minus_sent_drop > 0).sum())), S)
add('NBleuConds', len(x), str(len(x)), S)
ms = x[x.rep.isin(['morphemes', 'sentencepiece'])].copy()
ms['rel_bleu'] = ms.d_corpus_bleu / ms.corpus_bleu_b
ms['rel_comet'] = ms.d_comet / ms.comet_b
add('NBleuDropsMore', int((ms.rel_bleu < ms.rel_comet).sum()), str(int((ms.rel_bleu < ms.rel_comet).sum())), S)
add('NMorphSpConds', len(ms), str(len(ms)), S)
add('NBleuAboveBase', int((x.d_corpus_bleu > 0).sum()), str(int((x.d_corpus_bleu > 0).sum())), S)

# ── LLM judges ───────────────────────────────────────────────────────────────
JUDGE = {'llama8b': 'Llama', 'aya8b': 'Aya', 'qwen32b': 'Qwen'}
for j, J in JUDGE.items():
    d = pd.read_csv(R / 'llm_eval' / f'judgments_v2_{j}.csv')
    S = f'llm_eval/judgments_v2_{j}.csv'
    add(f'Judge{J}N', len(d), str(len(d)), S)
    add(f'Judge{J}PosA', (d.winner == 'A').mean(), pct((d.winner == 'A').mean()), S)
    add(f'Judge{J}PosB', (d.winner == 'B').mean(), pct((d.winner == 'B').mean()), S)
    for (m, rep), g in d.groupby(['mt_model', 'rep_b']):
        a, b, e = (g.preferred == 'baseline').sum(), (g.preferred == 'rep').sum(), (g.preferred == 'equal').sum()
        p = binomtest(int(a), int(a + b)).pvalue
        k = f'Judge{J}{MODEL[m]}{REP[rep]}'
        add(k + 'Base', int(a), str(int(a)), S); add(k + 'Rep', int(b), str(int(b)), S)
        add(k + 'Eq', int(e), str(int(e)), S); add(k + 'P', p, pval(p), S)
add('JudgeNPerPair', 200, '200', 'llm_eval_v2.py --n_sentences')
pos = {j: pd.read_csv(R / 'llm_eval' / f'judgments_v2_{j}.csv') for j in JUDGE}
pa = [(d.winner == 'A').mean() for d in pos.values()]; pb = [(d.winner == 'B').mean() for d in pos.values()]
add('JudgePosAMin', min(pa), pct(min(pa)), 'llm_eval/judgments_v2_*.csv'); add('JudgePosAMax', max(pa), pct(max(pa)), 'llm_eval/judgments_v2_*.csv')
add('JudgePosBMin', min(pb), pct(min(pb)), 'llm_eval/judgments_v2_*.csv'); add('JudgePosBMax', max(pb), pct(max(pb)), 'llm_eval/judgments_v2_*.csv')

# ── Zh→Ja ────────────────────────────────────────────────────────────────────
zj = pd.read_csv(R / 'zhja_v2_stats.csv')
S = 'zhja_v2_stats.csv'
for _, r in zj.iterrows():
    k = f'ZJ{SIZE[r.train_size]}{REP[r.rep]}'
    add(k, r.delta, sgn(r.delta), S); add(k + 'Sig', r.p_holm, star(r.p_holm), S)
for n in sorted(zj.train_size.unique()):
    add(f'ZJ{SIZE[n]}Base', zj[zj.train_size == n].base_comet.iloc[0], f3(zj[zj.train_size == n].base_comet.iloc[0]), S)
for rep, RP in [('radicals', 'Rad'), ('sentencepiece', 'Sp'), ('morphemes', 'Morph')]:
    s_ = zj[zj.rep == rep]
    add(f'ZJ{RP}Min', -s_.delta.max(), f3(-s_.delta.max()), S); add(f'ZJ{RP}Max', -s_.delta.min(), f3(-s_.delta.min()), S)
rs = zj[zj.rep.isin(['radicals', 'sentencepiece'])]
add('ZJRadSpNSig', int((rs.p_holm < 0.05).sum()), str(int((rs.p_holm < 0.05).sum())), S)
add('ZJRadSpN', len(rs), str(len(rs)), S)
add('ZJNSizes', zj.train_size.nunique(), str(zj.train_size.nunique()), S)
add('ZJMorphNSig', int((zj[zj.rep == 'morphemes'].p_holm < 0.05).sum()), str(int((zj[zj.rep == 'morphemes'].p_holm < 0.05).sum())), S)

# ── Probing (cross-script v2b) ───────────────────────────────────────────────
cs = pd.read_csv(R / 'probing' / 'crossscript_probe_v2b.csv')
S = 'probing/crossscript_probe_v2b.csv'
for _, r in cs.iterrows():
    k = f'CS{MODEL[r.model]}{PART[r.partition]}'
    add(k + 'Acc', r.probe_acc, pct(r.probe_acc, 1), S); add(k + 'Maj', r.majority, pct(r.majority, 1), S)
    add(k + 'Scr', r.scrambled_acc, pct(r.scrambled_acc, 1), S); add(k + 'Unk', r.unk_frac, pct(r.unk_frac), S)
    add(k + 'N', r.n_chars, comma(r.n_chars), S)
    add(k + 'KnownN', r.known_n, comma(r.known_n), S); add(k + 'KnownAcc', r.known_probe_acc, pct(r.known_probe_acc, 1), S)
    add(k + 'KnownMaj', r.known_majority, pct(r.known_majority, 1), S); add(k + 'KnownScr', r.known_scrambled, pct(r.known_scrambled, 1), S)
    if r.partition != 'Chinese':
        add(k + 'TrN', r.transfer_known_n, comma(r.transfer_known_n), S)
        add(k + 'TrAcc', r.transfer_known_acc, pct(r.transfer_known_acc, 1), S)
        add(k + 'TrMaj', r.transfer_known_majority, pct(r.transfer_known_majority, 1), S)
        add(k + 'TrScr', r.transfer_known_scrambled, pct(r.transfer_known_scrambled, 1), S)
nz = cs[cs.partition != 'Chinese']
add('CSUnkMin', nz.unk_frac.min(), pct(nz.unk_frac.min()), S); add('CSUnkMax', nz.unk_frac.max(), pct(nz.unk_frac.max()), S)
ratio_known = cs.known_probe_acc / cs.known_majority
add('CSKnownRatioMin', ratio_known.min(), f1(ratio_known.min()), S); add('CSKnownRatioMax', ratio_known.max(), f1(ratio_known.max()), S)
ex = nz[nz.partition.str.endswith('excl')]   # text: 'outside the Chinese frequency list' = excl partitions only
tr = ex.transfer_known_acc / ex.transfer_known_majority
add('CSTransferRatioMin', tr.min(), f1(tr.min()), S); add('CSTransferRatioMax', tr.max(), f1(tr.max()), S)
add('CSTransferAccMin', ex.transfer_known_acc.min(), pct(ex.transfer_known_acc.min(), 1), S)
add('CSTransferAccMax', ex.transfer_known_acc.max(), pct(ex.transfer_known_acc.max(), 1), S)
from scipy.stats import binomtest  # one-sided binomial test vs the majority rate; Wilson 95% CI
from statsmodels.stats.proportion import proportion_confint
def _binom(acc, n, maj):
    k = int(round(acc * n))
    return binomtest(k, n, maj, alternative='greater').pvalue, proportion_confint(k, n, method='wilson')[0]
_t = [_binom(r.transfer_known_acc, int(r.transfer_known_n), r.transfer_known_majority) for _, r in ex.iterrows()]
add('CSTransferPMax', max(p for p, _ in _t), pval(max(p for p, _ in _t)), S + ' (binomial vs majority, max over excl partitions)')
add('CSTransferCILoMin', min(l for _, l in _t), pct(min(l for _, l in _t), 1), S + ' (Wilson 95% lower bound, min)')

# ── Concept erasure v2 ───────────────────────────────────────────────────────
alld = []
NUMW = ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten', 'Eleven', 'Twelve']
PTW = {**{f'in{i}': f'In{NUMW[i]}' for i in range(1, 13)}, 'final': 'Final'}
CEPTS = {}
for m, M in [('opus-mt', 'Opus'), ('nllb-600M', 'Nllb')]:
    d = pd.read_csv(R / 'concept_erasure_v2' / f'{m}_results.csv')
    S = f'concept_erasure_v2/{m}_results.csv'
    base = d[d.condition == 'baseline'].comet.iloc[0]
    add(f'CE{M}Base', base, f3(base), S)
    add(f'CE{M}Maj', d.majority.dropna().iloc[0], pct(d.majority.dropna().iloc[0], 1), S)
    p = d[d.condition != 'baseline'].pivot_table(index='point', columns='condition', values=['comet', 'var_removed', 'probe_acc_after', 'probe_acc_before'], aggfunc='first')
    pts = [x for x in p.index if x != 'all']
    add(f'CE{M}NPoints', len(pts), str(len(pts)), S)
    add(f'CE{M}Rank', int(d['rank'].dropna().iloc[0]), str(int(d['rank'].dropna().iloc[0])), S)
    for pt in ['in1', 'final', 'all']:
        P = {'in1': 'First', 'final': 'Final', 'all': 'All'}[pt]
        for c, C in [('radical', 'Rad'), ('random', 'Rnd'), ('scrambled', 'Scr')]:
            add(f'CE{M}{P}{C}', p.loc[pt, ('comet', c)], f3(p.loc[pt, ('comet', c)]), S)
    q = p.loc[pts]
    alld.append(q)
    add(f'CE{M}NRadBelowRnd', int((q[('comet', 'radical')] < q[('comet', 'random')]).sum()), str(int((q[('comet', 'radical')] < q[('comet', 'random')]).sum())), S)
    diff = (q[('comet', 'radical')] - q[('comet', 'scrambled')]).abs()
    add(f'CE{M}MaxRadScrDiff', diff.max(), f3(diff.max()), S)
    add(f'CE{M}MeanRadScrDiff', diff.mean(), f3(diff.mean()), S)
    for c, C in [('radical', 'Rad'), ('random', 'Rnd'), ('scrambled', 'Scr')]:
        v = q[('var_removed', c)]
        add(f'CE{M}Var{C}Min', v.min(), pct(v.min()), S); add(f'CE{M}Var{C}Max', v.max(), pct(v.max()), S)
    for c, C in [('probe_acc_before', 'ProbeBefore'), ]:
        v = q[(c, 'radical')]
        add(f'CE{M}{C}Min', v.min(), pct(v.min(), 1), S); add(f'CE{M}{C}Max', v.max(), pct(v.max(), 1), S)
    for pt in pts:  # per-position probe accuracy (appendix table tab:probemt)
        PN = PTW[pt]
        add(f'CE{M}{PN}ProbeBefore', q.loc[pt, ('probe_acc_before', 'radical')], pct(q.loc[pt, ('probe_acc_before', 'radical')], 1), S)
        add(f'CE{M}{PN}ProbeAfter', q.loc[pt, ('probe_acc_after', 'radical')], pct(q.loc[pt, ('probe_acc_after', 'radical')], 1), S)
    CEPTS[m] = pts
    add(f'CE{M}NLayers', sum(x.startswith('in') for x in pts), str(sum(x.startswith('in') for x in pts)), S)
    v = q[('probe_acc_after', 'radical')]
    add(f'CE{M}ProbeAfterMin', v.min(), pct(v.min(), 1), S); add(f'CE{M}ProbeAfterMax', v.max(), pct(v.max(), 1), S)

rat = pd.concat([q[('probe_acc_before', 'radical')] / pd.read_csv(R / 'concept_erasure_v2' / f'{m}_results.csv').majority.dropna().iloc[0]
                 for m, q in zip(['opus-mt', 'nllb-600M'], alld)])
add('CEProbeRatioMin', rat.min(), f'{rat.min():.1f}', 'concept_erasure_v2 probe_acc_before / majority')
add('CEProbeRatioMax', rat.max(), f'{rat.max():.1f}', 'concept_erasure_v2 probe_acc_before / majority')
_ce = (ROOT / 'src' / 'concept_erasure_v2.py').read_text()
_nchars = int(re.search(r'N_CHARS, N_TEST = (\d+)', _ce).group(1))
_ntest = int(round(_nchars * float(re.search(r'test_size=([\d.]+)', _ce).group(1))))
add('CEProbeNTest', _ntest, comma(_ntest), 'concept_erasure_v2.py (N_CHARS x test_size)')
_maj = pd.read_csv(R / 'concept_erasure_v2' / 'nllb-600M_results.csv').majority.dropna().iloc[0]
_pr = [_binom(a, _ntest, _maj) for q in alld for a in q[('probe_acc_before', 'radical')]]
add('CEProbePMax', max(p for p, _ in _pr), pval(max(p for p, _ in _pr)), 'concept_erasure_v2 (binomial vs majority, max over positions/models)')
add('CEProbeCILoMin', min(l for _, l in _pr), pct(min(l for _, l in _pr), 1), 'concept_erasure_v2 (Wilson 95% lower bound, min)')
pt_ = pd.read_csv(R / 'concept_erasure_v2' / 'paired_tests.csv')
S = 'concept_erasure_v2/paired_tests.csv'
for m, M in [('opus-mt', 'Opus'), ('nllb-600M', 'Nllb')]:
    q = pt_[(pt_.model == m) & (pt_.control == 'scrambled') & (pt_.point != 'all')]
    more, less = q[(q.p_holm < 0.05) & (q.delta < 0)], q[(q.p_holm < 0.05) & (q.delta > 0)]  # Holm across positions
    add(f'CE{M}NRadMoreHarm', len(more), str(len(more)), S); add(f'CE{M}NRadLessHarm', len(less), str(len(less)), S)
    add(f'CE{M}MaxRadMoreHarm', -more.delta.min() if len(more) else 0.0, f3(-more.delta.min() if len(more) else 0.0), S)
    j = pt_[(pt_.model == m) & (pt_.control == 'scrambled') & (pt_.point == 'all')].iloc[0]
    add(f'CE{M}AllRadMinusScr', j.delta, sgn(j.delta), S); add(f'CE{M}AllRadMinusScrP', j.p_holm, pval(j.p_holm), S)
    qr = pt_[(pt_.model == m) & (pt_.control == 'random') & (pt_.point != 'all')]
    add(f'CE{M}NRadSigBelowRnd', int(((qr.p_holm < 0.05) & (qr.delta < 0)).sum()), str(int(((qr.p_holm < 0.05) & (qr.delta < 0)).sum())), S)

# ── Coverage / unknown characters ────────────────────────────────────────────
cov = json.load(open(R / 'coverage_stats.json'))
S = 'coverage_stats.json'
for m, M in [('nllb-600M', 'Nllb'), ('opus-mt', 'Opus')]:
    c = cov[m]
    add(f'Cov{M}Known', c['known_cjk_single_token'], comma(c['known_cjk_single_token']), S)
    add(f'Cov{M}Unknown', c['unknown_cjk'], comma(c['unknown_cjk']), S)
    for split, sp in [('newstest', 'News'), ('unseen', 'Unseen')]:
        add(f'Cov{M}{sp}Affected', c[split]['sentences_with_unknown_cjk'], str(c[split]['sentences_with_unknown_cjk']), S)
        add(f'Cov{M}{sp}AffectedPct', c[split]['sentences_with_unknown_cjk'] / c[split]['n_sentences'],
            pct(c[split]['sentences_with_unknown_cjk'] / c[split]['n_sentences']), S)
        add(f'Cov{M}{sp}UnkShare', c[split]['unk_token_share'], pct(c[split]['unk_token_share'], 1), S)
add('CovCjkRange', cov['nllb-600M']['cjk_range_size'], comma(cov['nllb-600M']['cjk_range_size']), S)
for f, sfx in [('unk_train_stats_k50.json', 'Nllb'), ('unk_train_stats_k50_opus-mt.json', 'Opus')]:
    fp = ROOT / 'data' / f
    if fp.exists():
        st = json.load(open(fp))
        add(f'Mine{sfx}Pairs', st['pairs'], comma(st['pairs']), f'data/{f}')
        add(f'Mine{sfx}Chars', st['chars_kept'], comma(st['chars_kept']), f'data/{f}')
        add(f'Mine{sfx}TestCovered', st['test_unknown_chars_with_training_data'], comma(st['test_unknown_chars_with_training_data']), f'data/{f}')
        add(f'Mine{sfx}TestChars', st['test_unknown_chars'], comma(st['test_unknown_chars']), f'data/{f}')
add('MineK', 50, '50', 'mine_unk_pairs.py argv (K=50 run)')
add('KLow', 5, '5', 'mine_unk_pairs.py argv (K=5 run, low-budget sweep)')
prov = json.load(open(R / 'test_provenance.json'))
for k, K in [('newstest', 'News'), ('unseen', 'Unseen')]:
    add(f'Prov{K}InTrain', prov[k]['in_train'], str(prov[k]['in_train']), 'test_provenance.json')
    add(f'Prov{K}Distinct', prov[k]['distinct'], str(prov[k]['distinct']), 'test_provenance.json')
    add(f'Prov{K}Rows', prov[k]['rows'], str(prov[k]['rows']), 'test_provenance.json')
hx = [l for l in (ROOT / 'data' / 'heldout_in_wmt19_train.txt').read_text().splitlines() if l.strip()]
add('HeldInTrain', len(hx), str(len(hx)), 'data/heldout_in_wmt19_train.txt (heldout_exclusions.py)')
us = pd.read_csv(R / 'unk_stats.csv')
S = 'unk_stats.csv'
COND = {'mean_cjk': 'Mean', 'components': 'Comp', 'comp_nbrs': 'CompNbr', 'phonetic': 'Phon', 'variant': 'Var',
        'comp_phon': 'CompPhon', 'random': 'Rand', 'lora_unk': 'LoraUnk', 'lora_mean_cjk': 'LoraMean'}
EV = {'newstest_affected': 'News', 'unseen_affected': 'Unseen', 'newstest_all': 'NewsAll'}
EXP = {'zeroshot_init': 'ZS', 'trained_k10': 'TrTen', 'trained_k50': 'Tr'}
REF = {'unk': '', 'random': 'VsRand', 'mean_cjk': 'VsMean', 'lora_unk': 'VsLoraUnk'}
for _, r in us.iterrows():
    k = f'U{EXP[r.experiment]}{MODEL[r.model]}{COND[r.condition]}{EV[r.eval]}{REF[r.reference]}'
    add(k, r.delta, sgn(r.delta), S); add(k + 'P', r.p, pval(r.p), S)
    if r.reference == 'unk':
        add(k + 'Comet', r.comet, f3(r.comet), S)
for m, M in [('nllb-600M', 'Nllb'), ('opus-mt', 'Opus')]:
    for ev, E in EV.items():
        z = us[(us.model == m) & (us['eval'] == ev) & (us.reference == 'unk')]
        if len(z):
            add(f'U{M}{E}UnkComet', z.ref_comet.iloc[0], f3(z.ref_comet.iloc[0]), S)
for ev, E in EV.items():
    g = us[(us.experiment == 'trained_k50') & (us.model == 'nllb-600M') & (us['eval'] == ev) & (us.reference == 'unk')
           & us.condition.isin(['random', 'mean_cjk', 'comp_nbrs', 'comp_phon'])]
    if len(g):
        add(f'UTrNllb{E}Min', g.delta.min(), sgn(g.delta.min()), S); add(f'UTrNllb{E}Max', g.delta.max(), sgn(g.delta.max()), S)
        add(f'UTrNllb{E}MinAbs', abs(g.delta.min()), f3(abs(g.delta.min())), S); add(f'UTrNllb{E}MaxAbs', abs(g.delta.max()), f3(abs(g.delta.max())), S)
zs = us[(us.experiment == 'zeroshot_init') & (us.model == 'nllb-600M') & (us['eval'] == 'newstest_affected')]
add('UZSNllbNewsMin', zs.delta.max(), sgn(zs.delta.max()), S); add('UZSNllbNewsMax', zs.delta.min(), sgn(zs.delta.min()), S)
zo = us[(us.experiment == 'zeroshot_init') & (us.model == 'opus-mt') & (us['eval'] == 'unseen_affected')]
add('UZSOpusUnseenMin', zo.delta.max(), sgn(zo.delta.max()), S); add('UZSOpusUnseenMax', zo.delta.min(), sgn(zo.delta.min()), S)

lt = json.load(open(R / 'llm_tokenizer_coverage.json'))
S = 'llm_tokenizer_coverage.json'
add('LLMNllbUnkOcc', lt['nllb_unknown_occurrences_newstest'], str(lt['nllb_unknown_occurrences_newstest']), S)
for k, K in [('Qwen2.5', 'Qwen'), ('Llama-3.1', 'Llama'), ('Aya-Expanse', 'Aya'), ('Gemma', 'Gemma'), ('Mistral', 'Mistral')]:
    add(f'LLM{K}Split', lt[k]['nllb_unknown_occ_split'], str(lt[k]['nllb_unknown_occ_split']), S)
    add(f'LLM{K}Unk', lt[k]['cjk_unk'], str(lt[k]['cjk_unk']), S)
add('LLMMaxUnk', max(lt[k]['cjk_unk'] for k in lt if k != 'nllb_unknown_occurrences_newstest'), str(max(lt[k]['cjk_unk'] for k in lt if k != 'nllb_unknown_occurrences_newstest')), S)

# ── v3: unknown-character fix across models, held-out set ───────────────────
M4 = {'nllb-600M': 'Nllb', 'nllb-3.3B': 'NllbBig', 'opus-mt': 'Opus', 'm2m100-1.2B': 'Mtm'}
C5 = {'unk': 'Unk', 'lora_unk': 'LoraUnk', 'mean_cjk': 'Emb', 'lora_mean_cjk': 'LoraEmb', 'lora_comp_nbrs': 'LoraRad', 'selrad': 'SelRad', 'selradknown': 'SelRadKnown', 'lora_selrad': 'LoraSelRad', 'selpinyin': 'SelPinyin',
      'lora_selpinyin': 'LoraSelPinyin', 'lora_compemb': 'LoraCompEmb', 'qwen': 'Qwen', 'lora_pinyin_str': 'LoraPy',
      'lora_pinyin_shuf': 'LoraPyShuf', 'lora_mean_pinyin': 'LoraMeanPy', 'selgloss': 'SelGloss', 'lora_selgloss': 'LoraSelGloss',
      'selvariant': 'SelVariant', 'lora_selvariant': 'LoraSelVariant'}
def pend(name, what):
    add(name, None, r'\PENDING{' + what + '}', 'PENDING')
v3 = pd.read_csv(R / 'unk_v3_stats.csv')
S = 'unk_v3_stats.csv'
for m, M in M4.items():
    for ev, E in [('heldout_affected', 'Held'), ('newstest_all', 'NewsAll')]:
        q = v3[(v3.model == m) & (v3['eval'] == ev)]
        u = q[q.ref == 'unk']
        if len(u):
            add(f'V{M}{E}N', int(u.n.iloc[0]), comma(u.n.iloc[0]), S)
            add(f'V{M}{E}UnkComet', u.ref_comet.iloc[0], f3(u.ref_comet.iloc[0]), S)
        else:
            pend(f'V{M}{E}N', m); pend(f'V{M}{E}UnkComet', m)
        for (c, ref) in [('lora_unk', 'unk'), ('mean_cjk', 'unk'), ('lora_mean_cjk', 'unk'), ('lora_comp_nbrs', 'unk'),
                         ('lora_mean_cjk', 'lora_unk'), ('mean_cjk', 'lora_unk'), ('lora_comp_nbrs', 'lora_mean_cjk')]\
                        + ([('selrad', 'unk'), ('mean_cjk', 'selrad'), ('selradknown', 'unk'), ('lora_selrad', 'unk'),
                            ('lora_mean_cjk', 'lora_selrad'), ('lora_selrad', 'lora_unk'), ('selpinyin', 'unk'), ('lora_selpinyin', 'unk'),
                            ('lora_mean_cjk', 'lora_selpinyin'), ('lora_compemb', 'unk'), ('lora_mean_cjk', 'lora_compemb'),
                            ('lora_pinyin_str', 'unk'), ('lora_pinyin_shuf', 'unk'), ('lora_mean_pinyin', 'unk'),
                            ('selgloss', 'unk'), ('lora_selgloss', 'unk'), ('selvariant', 'unk'), ('lora_selvariant', 'unk')]
                           + ([('qwen', 'unk'), ('lora_mean_cjk', 'qwen')] if m == 'nllb-3.3B' else []) if ev == 'heldout_affected' else []):
            k = f'V{M}{E}{C5[c]}' + ('' if ref == 'unk' else 'Vs' + C5[ref])
            r = q[(q.cond == c) & (q.ref == ref)]
            if len(r):
                add(k, r.delta.iloc[0], sgn(r.delta.iloc[0]), S)
                pp = r.p_holm.iloc[0] if pd.notna(r.p_holm.iloc[0]) else r.p.iloc[0]  # Holm over held-out family
                add(k + 'P', pp, pval(pp), S); add(k + 'Sig', pp, star(pp), S)
            else:
                pend(k, m); pend(k + 'P', m); add(k + 'Sig', None, '', 'PENDING')
wx = pd.read_csv(R / 'unk_v3_metricx_stats.csv')  # MetricX-24, sign flipped (positive = better); Holm within MetricX family
for m, M in M4.items():
    for (c, ref) in [('lora_unk', 'unk'), ('mean_cjk', 'unk'), ('lora_mean_cjk', 'unk'), ('selrad', 'unk'), ('lora_selrad', 'unk'),
                     ('lora_mean_cjk', 'lora_unk'), ('lora_mean_cjk', 'lora_selrad'), ('lora_selrad', 'lora_unk'),
                     ('selpinyin', 'unk'), ('lora_selpinyin', 'unk'), ('lora_mean_cjk', 'lora_selpinyin'), ('lora_compemb', 'unk'),
                     ('lora_mean_cjk', 'lora_compemb')] + ([('qwen', 'unk'), ('lora_mean_cjk', 'qwen')] if m == 'nllb-3.3B' else []):
        k = f'W{M}{C5[c]}' + ('' if ref == 'unk' else 'Vs' + C5[ref])
        r = wx[(wx.model == m) & (wx.cond == c) & (wx.ref == ref)]
        if len(r):
            add(k, r.delta.iloc[0], sgn(r.delta.iloc[0], f2), 'unk_v3_metricx_stats.csv')
            add(k + 'P', r.p_holm.iloc[0], pval(r.p_holm.iloc[0]), 'unk_v3_metricx_stats.csv')
            add(k + 'Sig', r.p_holm.iloc[0], star(r.p_holm.iloc[0]), 'unk_v3_metricx_stats.csv')
        else:
            pend(k, m); pend(k + 'P', m); add(k + 'Sig', None, '', 'PENDING')
nr = pd.read_csv(R / 'name_recovery.csv')
S = 'name_recovery.csv'
for m, M in M4.items():
    q = nr[nr.model == m]
    if len(q):
        add(f'NR{M}Targets', int(q.n_targets.iloc[0]), comma(q.n_targets.iloc[0]), S)
        add(f'NR{M}Sents', int(q.n_sentences.iloc[0]), comma(q.n_sentences.iloc[0]), S)
    for c, C in C5.items():
        r = q[q.cond == c]
        if len(r):
            add(f'NR{M}{C}', r.rate.iloc[0], pct(r.rate.iloc[0]), S)
            if c != 'unk' and pd.notna(r.get('p_vs_unk', pd.Series([np.nan])).iloc[0]):
                add(f'NR{M}{C}P', r.p_holm_vs_unk.iloc[0], pval(r.p_holm_vs_unk.iloc[0]), S)
        else:
            pend(f'NR{M}{C}', m)
    r = q[q.cond == 'lora_comp_nbrs']
    if len(r):
        add(f'NR{M}RadVsEmb', r.d_vs_lora_mean_cjk.iloc[0], sgn(r.d_vs_lora_mean_cjk.iloc[0] * 100, f1) + r'\,pt', S)
        add(f'NR{M}RadVsEmbP', r.p_holm_vs_lora_mean_cjk.iloc[0], pval(r.p_holm_vs_lora_mean_cjk.iloc[0]), S)
    else:
        pend(f'NR{M}RadVsEmb', m); pend(f'NR{M}RadVsEmbP', m)
for m, M in M4.items():  # head-to-head: new embeddings (frozen model) vs inference-only decomposition
    r = nr[(nr.model == m) & (nr.cond == 'mean_cjk')]
    if len(r) and 'd_vs_selrad' in r and pd.notna(r.d_vs_selrad.iloc[0]):
        add(f'NR{M}EmbVsSelRad', r.d_vs_selrad.iloc[0], sgn(r.d_vs_selrad.iloc[0] * 100, f1) + r'\,pt', S)
        add(f'NR{M}EmbVsSelRadP', r.p_holm_vs_selrad.iloc[0], pval(r.p_holm_vs_selrad.iloc[0]), S)
    else:
        pend(f'NR{M}EmbVsSelRad', m); pend(f'NR{M}EmbVsSelRadP', m)
for m, M in M4.items():  # trained head-to-head: LoRA + new embeddings vs LoRA on decomposed inputs (same mined data)
    r = nr[(nr.model == m) & (nr.cond == 'lora_mean_cjk')]
    if len(r) and 'd_vs_lora_selrad' in r and pd.notna(r.d_vs_lora_selrad.iloc[0]):
        add(f'NR{M}LoraEmbVsLoraSelRad', r.d_vs_lora_selrad.iloc[0], sgn(r.d_vs_lora_selrad.iloc[0] * 100, f1) + r'\,pt', S)
        add(f'NR{M}LoraEmbVsLoraSelRadP', r.p_holm_vs_lora_selrad.iloc[0], pval(r.p_holm_vs_lora_selrad.iloc[0]), S)
    else:
        pend(f'NR{M}LoraEmbVsLoraSelRad', m); pend(f'NR{M}LoraEmbVsLoraSelRadP', m)
for m, M in M4.items():  # raw (uncorrected) p for the initialization contrast, reported with 'n.s. after correction'
    r = nr[(nr.model == m) & (nr.cond == 'lora_comp_nbrs')]
    if len(r) and pd.notna(r.p_vs_lora_mean_cjk.iloc[0]):
        add(f'NR{M}RadVsEmbPRaw', r.p_vs_lora_mean_cjk.iloc[0], pval(r.p_vs_lora_mean_cjk.iloc[0]), S + ' (uncorrected)')
    r = nr[(nr.model == m) & (nr.cond == 'lora_selrad')]  # trained decomposition vs LoRA alone, name recovery
    if len(r) and pd.notna(r.get('d_vs_lora_unk', pd.Series([np.nan])).iloc[0]):
        add(f'NR{M}LoraSelRadVsLoraUnk', r.d_vs_lora_unk.iloc[0], sgn(r.d_vs_lora_unk.iloc[0] * 100, f1) + r'\,pt', S)
        add(f'NR{M}LoraSelRadVsLoraUnkP', r.p_holm_vs_lora_unk.iloc[0], pval(r.p_holm_vs_lora_unk.iloc[0]), S)
        add(f'NR{M}LoraSelRadVsLoraUnkPRaw', r.p_vs_lora_unk.iloc[0], pval(r.p_vs_lora_unk.iloc[0]), S + ' (uncorrected)')
    else:
        pend(f'NR{M}LoraSelRadVsLoraUnk', m); pend(f'NR{M}LoraSelRadVsLoraUnkP', m); pend(f'NR{M}LoraSelRadVsLoraUnkPRaw', m)
    q = v3[(v3.model == m) & (v3['eval'] == 'heldout_affected') & (v3.cond == 'lora_comp_nbrs') & (v3.ref == 'lora_mean_cjk')]
    if len(q):
        add(f'V{M}HeldLoraRadVsLoraEmbPRaw', q.p.iloc[0], pval(q.p.iloc[0]), 'unk_v3_stats.csv (uncorrected)')
for m, M in M4.items():  # LoRA + new emb. vs the new comparison arms (name recovery, Holm p)
    r = nr[(nr.model == m) & (nr.cond == 'lora_mean_cjk')]
    for ref, RF in [('lora_selpinyin', 'LoraSelPinyin'), ('lora_compemb', 'LoraCompEmb'), ('qwen', 'Qwen'), ('selpinyin', 'SelPinyin')]:
        c = f'p_holm_vs_{ref}'
        if len(r) and c in r and pd.notna(r[c].iloc[0]):
            add(f'NR{M}LoraEmbVs{RF}', r[f'd_vs_{ref}'].iloc[0], sgn(r[f'd_vs_{ref}'].iloc[0] * 100, f1) + r'\,pt', S)
            add(f'NR{M}LoraEmbVs{RF}P', r[c].iloc[0], pval(r[c].iloc[0]), S)
        else:
            pend(f'NR{M}LoraEmbVs{RF}', m); pend(f'NR{M}LoraEmbVs{RF}P', m)
_sp = v3[(v3['eval'] == 'heldout_affected') & (v3.cond == 'selpinyin') & (v3.ref == 'unk')]  # pinyin COMET cost, all models
if len(_sp) == len(M4):
    add('SelPinyinCometMin', -_sp.delta.max(), f3(-_sp.delta.max()), 'unk_v3_stats.csv (selpinyin vs unk, |delta| range)')
    add('SelPinyinCometMax', -_sp.delta.min(), f3(-_sp.delta.min()), 'unk_v3_stats.csv (selpinyin vs unk, |delta| range)')
    add('SelPinyinNWorse', int((_sp.delta < 0).sum()), str(int((_sp.delta < 0).sum())), 'unk_v3_stats.csv')
else:
    pend('SelPinyinCometMin', 'pinyin'); pend('SelPinyinCometMax', 'pinyin'); pend('SelPinyinNWorse', 'pinyin')
_wp = wx[(wx.cond == 'selpinyin') & (wx.ref == 'unk')]  # pinyin MetricX cost (sign flipped: negative = worse)
if len(_wp) == len(M4):
    assert (_wp.delta < 0).all() and (_wp.p_holm < 0.05).all()
    add('SelPinyinMetricXMin', -_wp.delta.max(), f2(-_wp.delta.max()), 'unk_v3_metricx_stats.csv (selpinyin vs unk)')
    add('SelPinyinMetricXMax', -_wp.delta.min(), f2(-_wp.delta.min()), 'unk_v3_metricx_stats.csv (selpinyin vs unk)')
else:
    pend('SelPinyinMetricXMin', 'pinyin'); pend('SelPinyinMetricXMax', 'pinyin')
assert (v3[(v3['eval'] == 'heldout_affected') & (v3.cond == 'lora_mean_cjk') & (v3.ref == 'unk')].delta >= 0).all()
assert (wx[(wx.cond == 'lora_mean_cjk') & (wx.ref == 'unk')].delta >= 0).all()
r = nr[(nr.model == 'nllb-3.3B') & (nr.cond == 'lora_mean_cjk')]
add('NRNllbBigLoraEmbVsSelPinyinAbs', abs(r.d_vs_selpinyin.iloc[0]), f1(abs(r.d_vs_selpinyin.iloc[0]) * 100) + r'\,pt', S + ' (|fix - pinyin|)')
assert r.d_vs_selpinyin.iloc[0] > 0, 'text says pinyin is BELOW the fix'
for m, M in M4.items():  # name recovery vs mean init (LoRA + new emb.), Holm over the name-recovery family
    for c, C in C5.items():
        r = nr[(nr.model == m) & (nr.cond == c)]
        if c != 'lora_mean_cjk' and len(r) and 'p_holm_vs_lora_mean_cjk' in r and pd.notna(r.p_holm_vs_lora_mean_cjk.iloc[0]):
            add(f'NR{M}{C}VsLoraEmbSig', r.p_holm_vs_lora_mean_cjk.iloc[0], star(r.p_holm_vs_lora_mean_cjk.iloc[0]), S)
            add(f'NR{M}{C}VsLoraEmb', r.d_vs_lora_mean_cjk.iloc[0], sgn(r.d_vs_lora_mean_cjk.iloc[0] * 100, f1) + r'\,pt', S)
            add(f'NR{M}{C}VsLoraEmbP', r.p_holm_vs_lora_mean_cjk.iloc[0], pval(r.p_holm_vs_lora_mean_cjk.iloc[0]), S)
su = pd.read_csv(R / 'name_seen_unseen.csv')  # name_seen_unseen.py
for m, M in M4.items():
    q = su[su.model == m]
    sn, un = q[(q.subset == 'seen') & (q.cond == 'unk')], q[(q.subset == 'unseen') & (q.cond == 'unk')]
    tot = int(sn.n_targets.iloc[0] + un.n_targets.iloc[0])
    add(f'NS{M}SeenShare', sn.n_targets.iloc[0] / tot, pct(sn.n_targets.iloc[0] / tot), 'name_seen_unseen.csv')
    add(f'NS{M}UnseenN', int(un.n_targets.iloc[0]), str(int(un.n_targets.iloc[0])), 'name_seen_unseen.csv')
    for sub, SB in [('seen', 'Seen'), ('unseen', 'Unseen')]:
        for c, C in [('unk', 'Unk'), ('lora_unk', 'LoraUnk'), ('mean_cjk', 'Emb'), ('lora_mean_cjk', 'LoraEmb')]\
                    + ([('qwen', 'Qwen')] if m == 'nllb-3.3B' else []):
            x = q[(q.subset == sub) & (q.cond == c)]
            if len(x):
                add(f'NS{M}{SB}{C}', x.rate.iloc[0], pct(x.rate.iloc[0]), 'name_seen_unseen.csv')
                if c != 'unk':
                    add(f'NS{M}{SB}{C}P', x.p_vs_unk.iloc[0], pval(x.p_vs_unk.iloc[0]), 'name_seen_unseen.csv (uncorrected)')
            else:
                pend(f'NS{M}{SB}{C}', m)
full = nr[nr.cond.isin(['lora_mean_cjk', 'unk'])].pivot_table(index='model', columns='cond', values='rate').dropna()
add('NRModelsDone', len(full), str(len(full)), S)
for m, M in M4.items():
    if m in cov:
        h = cov[m].get('heldout')
        if h:
            add(f'Cov{M}HeldAffected', h['sentences_with_unknown_cjk'], comma(h['sentences_with_unknown_cjk']), 'coverage_stats.json')
            add(f'Cov{M}HeldN', h['n_sentences'], comma(h['n_sentences']), 'coverage_stats.json')
            add(f'Cov{M}HeldAffectedPct', h['sentences_with_unknown_cjk'] / h['n_sentences'], pct(h['sentences_with_unknown_cjk'] / h['n_sentences']), 'coverage_stats.json')
            add(f'Cov{M}HeldUnkCharShare', h['unknown_char_share_affected'], pct(h['unknown_char_share_affected'], 1), 'coverage_stats.json (affected sentences)')
        if M not in ('Nllb', 'Opus'):
            add(f'Cov{M}Known', cov[m]['known_cjk_single_token'], comma(cov[m]['known_cjk_single_token']), 'coverage_stats.json')
            add(f'Cov{M}NewsAffected', cov[m]['newstest']['sentences_with_unknown_cjk'], str(cov[m]['newstest']['sentences_with_unknown_cjk']), 'coverage_stats.json')
fp = ROOT / 'data' / 'unk_train_stats_k50_m2m100-1.2B.json'
if fp.exists():
    st = json.load(open(fp)); add('MineMtmPairs', st['pairs'], comma(st['pairs']), f'data/{fp.name}')

svc = json.load(open(R / 'selective_vocab_check.json'))  # selective_vocab_check.py
for m, M in [('nllb-600M', 'Nllb'), ('opus-mt', 'Opus'), ('m2m100-1.2B', 'Mtm')]:
    v = svc[m]; S_ = 'selective_vocab_check.json'
    add(f'SV{M}CompUnk', v['components_unk'], comma(v['components_unk']), S_)
    add(f'SV{M}Comp', v['distinct_components'], comma(v['distinct_components']), S_)
    add(f'SV{M}HeldAnyUnk', v['heldout_share_any_unk'], pct(v['heldout_share_any_unk']), S_)
    add(f'SV{M}HeldAllUnk', v['heldout_share_all_unk'], pct(v['heldout_share_all_unk']), S_)
ne = json.load(open(R / 'name_examples.json'))
add('NEFixOnly', ne['targets_fix_only'], str(ne['targets_fix_only']), 'name_examples.json')
if (R / 'zs_example.json').is_file():
    ZX_ = json.loads((R / 'zs_example.json').read_text())
    add('YExEligible', ZX_['eligible'], str(ZX_['eligible']), 'zs_example.json (sentences where both judges reject mean and prior and accept synth10_prior and full50)')
    add('YExSents', ZX_['sentences'], comma(ZX_['sentences']), 'zs_example.json (judged sentences, NLLB-3.3B confirmation cells)')
add('NEUntouchedOnly', ne['targets_untouched_only'], str(ne['targets_untouched_only']), 'name_examples.json')

import glob as _g
def _zs(d):
    out = {}
    for f in _g.glob(str(R / d / '*_0_s42_preds.json')):
        j = json.load(open(f)); out[(j['model'], j['rep'])] = float(np.mean(j['comet_scores']))
    return out
_o, _n = _zs('predictions_v8'), _zs('predictions_v8_len512')
shifts = [(_n[k] - _n[(k[0], 'baseline')]) - (_o[k] - _o[(k[0], 'baseline')]) for k in _n if k[1] != 'baseline' and k in _o]
S = 'predictions_v8_len512 vs predictions_v8 (zero-shot)'
add('TruncShiftMin', min(shifts), sgn(min(shifts)), S); add('TruncShiftMax', max(shifts), sgn(max(shifts)), S)
add('TruncLongLen', 512, '512', 'finetune_experiment_v8.py --max_len (truncation check run)')

# ── zero-shot decomposition on newer models ─────────────────────────────────
zq = pd.read_csv(R / 'llm_zs_results_qwen2.5-7b.csv')
zn = pd.read_csv(R / 'v8_results_s42_nllb33.csv'); zn = zn[zn.split == 'test']
for d_, key, col in [(zq, 'Qwen', 'comet'), (zn, 'NllbBig', 'comet')]:
    S = 'llm_zs_results_qwen2.5-7b.csv' if key == 'Qwen' else 'v8_results_s42_nllb33.csv'
    b = d_[d_.rep == 'baseline'][col].iloc[0]
    add(f'ZS{key}Base', b, f3(b), S)
    for rep, RP in REP.items():
        r = d_[d_.rep == rep]
        if len(r):
            add(f'ZS{key}{RP}', r[col].iloc[0] - b, sgn(r[col].iloc[0] - b), S)
    ch = d_[d_.rep.isin(CHAR_REPS)][col] - b
    add(f'ZS{key}CharMin', -ch.max(), f2(-ch.max()), S); add(f'ZS{key}CharMax', -ch.min(), f2(-ch.min()), S)
    chp = d_[d_.rep.isin([r for r in CHAR_REPS if r != 'pinyin'])][col] - b
    add(f'ZS{key}CharNoPyMin', -chp.max(), f2(-chp.max()), S); add(f'ZS{key}CharNoPyMax', -chp.min(), f2(-chp.min()), S)
    add(f'ZS{key}NWorse', int((d_[d_.rep != 'baseline'][col] < b).sum()), str(int((d_[d_.rep != 'baseline'][col] < b).sum())), S)
    add(f'ZS{key}NReps', int((d_.rep != 'baseline').sum()), str(int((d_.rep != 'baseline').sum())), S)
zst = pd.read_csv(R / 'zs_stats.csv')  # analyze_zs_sig.py: paired bootstrap, Holm within model
for m, key in [('qwen2.5-7b', 'Qwen'), ('nllb-3.3B', 'NllbBig')]:
    for _, r in zst[zst.model == m].iterrows():
        add(f'ZS{key}{REP[r.rep]}Sig', r.p_holm, star(r.p_holm), 'zs_stats.csv')
        assert abs(SSOT[f'ZS{key}{REP[r.rep]}']['raw'] - r.d_comet) < 1e-6, (key, r.rep)

# ── design constants used in captions ───────────────────────────────────────
add('AlphaLevel', 0.05, '0.05', 'analyze_v8.py / generate_macros_v2.star() significance level')
add('CILevel', 95, '95', 'analyze_v8.py percentile CI (2.5, 97.5)')

# ── bold helpers: bold is decided from SSOT raw values, never by hand ───────
def _raw(name):
    v = SSOT.get(name)
    return None if v is None or v['raw'] is None else float(v['raw'])


def best_set(names, extra=None):
    """names whose raw value is the column maximum (extra: (label, value) competitor, e.g. raw chars = 0)."""
    vals = {n: _raw(n) for n in names if _raw(n) is not None}
    if extra is not None:
        vals[extra[0]] = extra[1]
    if not vals:
        return set()
    mx = max(vals.values())
    return {n for n, v in vals.items() if abs(v - mx) < 1e-12}


def cell(name, bold, sig=True):
    body = f'\\{name}' + (f'\\{name}Sig' if sig and (name + 'Sig') in SSOT else '')
    return f'\\textbf{{{body}}}' if bold else body


# ── Table 1 (main text): the coverage fix, bold = best in column within block ─
T1M = [('NllbBig', 'NLLB-3.3B'), ('Nllb', 'NLLB-600M'), ('Opus', 'opus-mt'), ('Mtm', 'M2M-1.2B')]
T1R = [(r'untouched model', 'Unk'), (r'unknown chars $\to$ radicals', 'SelRad'), (r'unknown chars $\to$ pinyin', 'SelPinyin'),
       (r'LoRA, \texttt{<unk>} kept', 'LoraUnk'), (r'LoRA, unk.\ $\to$ radicals', 'LoraSelRad'), (r'LoRA, unk.\ $\to$ pinyin', 'LoraSelPinyin'),
       (r'LoRA, unk.\ $\to$ radicals + comp.\ emb.', 'LoraCompEmb'), (r'new embeddings only', 'Emb'), (r'LoRA + new emb.', 'LoraEmb')]
t1 = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{8pt}', r'\begin{tabular}{lrrrr}', r'\toprule',
      '& ' + ' & '.join(n for _, n in T1M) + r' \\']
blocks = [(r'\textit{Names containing an unknown character translated correctly}', lambda M, C: f'NR{M}{C}', T1R, False, True),
          (r'\textit{$\Delta$COMET on affected test sentences, vs.\ untouched}', lambda M, C: f'V{M}Held{C}', T1R[1:], True, False),
          (r'\textit{$\Delta$MetricX-24 error reduction on the same sentences, vs.\ untouched (positive = fewer errors)}',
           lambda M, C: f'W{M}{C}', T1R[1:], True, False)]
for title, nm, rows, sig, bold in blocks:  # bold only where the block is a ranking (name recovery)
    t1 += [r'\midrule', r'\multicolumn{5}{l}{' + title + r'} \\']
    bests = {M: best_set([nm(M, C) for _, C in rows]) if bold else set() for M, _ in T1M}
    for lab, C in rows:
        t1.append(lab + ' & ' + ' & '.join(cell(nm(M, C), nm(M, C) in bests[M], sig) for M, _ in T1M) + r' \\')
t1 += [r'\bottomrule', r'\end{tabular}',
       r'\caption{The coverage fix on WMT20/21 + FLORES+ test sentences that contain a character the model maps to \texttt{<unk>} ('
       + ', '.join(f'\\V{M}HeldN' for M, _ in T1M) + r'{} sentences, in column order). '
       r'Unknown chars $\to$ radicals: each \texttt{<unk>}-mapped character is replaced by its components, at inference only \citep{saunders-etal-2020-inference} or also in LoRA training on the mined data. '
       r'Name recovery counts reference words that romanize the unknown character and are reproduced exactly (\NRNllbBigTargets{} targets for NLLB). '
       r'MetricX-24 is an error score (lower is better), so its differences are negated: untouched minus system. Bold: best name recovery per model. Differences are computed before rounding. '
       r'$^{*}$paired bootstrap, Holm-corrected within each metric, $p<\AlphaLevel$.}', r'\label{tab:unk}', r'\end{table*}']
(ROOT / 'latex' / 'generated' / 'table_unk.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(t1) + '\n')

# ── Table 2 (main text): decomposition, bold = best per column (raw chars count as 0) ─
T2C = [('MT{}Thousand'.format('Opus'), 'opus-mt'), ('MTNllbThousand', 'NLLB-600M'), ('ZSNllbBig', 'NLLB-3.3B'), ('ZSQwen', 'Qwen2.5-7B')]
T2R = [('Morphemes', 'Morph'), ('SentPiece', 'Sp'), None, ('Radicals', 'Rad'), ('Cangjie', 'Cangjie'), ('Wubi', 'Wubi'), ('Pinyin', 'Pinyin'),
       None, ('Byte', 'Byte'), ('Random index', 'RandIdx'), None, ('Selective rad.', 'SelRad')]
reps2 = [r for r in T2R if r]
b2 = {pre: best_set([pre + R_ for _, R_ in reps2], extra=('RAW', 0.0)) for pre, _ in T2C}
t2 = [r'\begin{table}[!htb]', r'\centering\small', r'\setlength{\tabcolsep}{2.2pt}', r'\begin{tabular}{lrrrr}', r'\toprule',
      r'& opus-mt & NLLB & NLLB & Qwen2.5 \\', r'& & 600M & 3.3B & 7B \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
      r'& \multicolumn{2}{c}{LoRA} & \multicolumn{2}{c}{zero-shot} \\', r'\midrule',
      'Raw (COMET) & ' + ' & '.join(cell(pre + 'Base', False, False) for pre, _ in T2C) + r' \\', r'\midrule']
for r in T2R:
    if r is None:
        t2.append(r'\midrule'); continue
    lab, R_ = r
    t2.append(lab + ' & ' + ' & '.join(cell(pre + R_, False) if (pre + R_) in SSOT else '--' for pre, _ in T2C) + r' \\')
t2 += [r'\bottomrule', r'\end{tabular}',
       r'\caption{$\Delta$COMET vs.\ raw characters on held-out newstest. LoRA columns: \MTMaxSizeWord{} training pairs, mean of \NSeeds{} seeds. '
       r'Byte and random index carry no linguistic information. '
       r'Selective radicals decompose only characters the model maps to \texttt{<unk>} (Qwen has none). '
       r'$^{*}$Holm $p<\AlphaLevel$, over the grid for LoRA columns and within model for zero-shot. All sizes: Appendix Table~\ref{tab:gridnews}.}',
       r'\label{tab:decomp}', r'\end{table}']
(ROOT / 'latex' / 'generated' / 'table_decomp.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(t2) + '\n')

# ── appendix tables (built from macro NAMES, so they inherit the SSOT) ──────
def grid_table(sp, caption, label):
    cols = [(m, n) for m in ['Nllb', 'Opus'] for n in sizes]
    head = ' & '.join(f'{comma(n)}' for _, n in cols)
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{tabular}{l' + 'r' * len(cols) + '}', r'\toprule',
         r'& \multicolumn{%d}{c}{NLLB-600M} & \multicolumn{%d}{c}{opus-mt} \\' % (len(sizes), len(sizes)),
         r'\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}' % (len(sizes) + 1, len(sizes) + 2, 2 * len(sizes) + 1),
         'Training pairs & ' + head + r' \\', r'\midrule',
         'Raw characters (COMET) & ' + ' & '.join(f'\\MT{sp}{m}{SIZE[n]}Base' for m, n in cols) + r' \\', r'\midrule']
    names = {'morphemes': 'Morphemes', 'sentencepiece': 'SentencePiece', 'selective_radicals': 'Selective radicals',
             'radicals': 'Radicals', 'cangjie': 'Cangjie', 'wubi': 'Wubi', 'pinyin': 'Pinyin', 'byte': 'Byte',
             'random_index': 'Random index'}
    for rep in ['morphemes', 'sentencepiece', 'selective_radicals', 'radicals', 'cangjie', 'wubi', 'pinyin', 'byte', 'random_index']:
        L.append(names[rep] + ' & ' + ' & '.join(f'\\MT{sp}{m}{SIZE[n]}{REP[rep]}\\MT{sp}{m}{SIZE[n]}{REP[rep]}Sig' for m, n in cols) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\caption{' + caption + '}', r'\label{' + label + '}', r'\end{table*}']
    return '\n'.join(L)

APP = [grid_table('', r'Full grid, held-out newstest: COMET of raw characters and $\Delta$COMET of each representation (mean of \NSeeds{} seeds; $^{*}$ Holm-corrected $p<\AlphaLevel$). Inputs are truncated at \MaxLen{} source tokens.', 'tab:gridnews')]
jt = [r'\begin{table}[h]', r'\centering\small', r'\setlength{\tabcolsep}{2.5pt}', r'\begin{tabular}{llrrrr}', r'\toprule',
      r'& & \multicolumn{2}{c}{vs.\ SentencePiece} & \multicolumn{2}{c}{vs.\ morphemes} \\', r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
      r'Judge & MT & base:alt & $p$ & base:alt & $p$ \\', r'\midrule']
for J in ['Llama', 'Aya', 'Qwen']:
    for M, ml in [('Nllb', 'NLLB'), ('Opus', 'opus')]:
        jt.append(f'{J} & {ml} & \\Judge{J}{M}SpBase:\\Judge{J}{M}SpRep & \\Judge{J}{M}SpP & \\Judge{J}{M}MorphBase:\\Judge{J}{M}MorphRep & \\Judge{J}{M}MorphP \\\\')
jt += [r'\bottomrule', r'\end{tabular}', r'\caption{Pairwise LLM judgments at \MTMaxSizeWord{} training pairs (wins baseline:alternative; ties and unparsed responses omitted; two-sided sign test). Translation order randomized. Caveats: items pool seeds (fewer distinct sentences than items); Llama-3.1-8B often picks a winner between identical translations.}', r'\label{tab:judges}', r'\end{table}']
pass  # v4 Paper A: pairwise-judge table (tab:judges) dropped as off-topic
APP.append(r'\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{figures/v2_erasure.pdf}\caption{Newstest COMET when one encoder hidden state is projected onto the nullspace of a probe fit at that state: radical probe, probe fit to shuffled radical labels, or a random subspace of equal rank.}\label{fig:erasure}\end{figure*}')
zrows = [r'\begin{table}[h]', r'\centering\small', r'\begin{tabular}{lrrr}', r'\toprule',
         'Training pairs & ' + ' & '.join(comma(n) for n in sorted(zj.train_size.unique())) + r' \\', r'\midrule',
         'Raw characters (COMET) & ' + ' & '.join(f'\\ZJ{SIZE[n]}Base' for n in sorted(zj.train_size.unique())) + r' \\']
for rep, nm in [('morphemes', 'Morphemes'), ('sentencepiece', 'SentencePiece'), ('radicals', 'Radicals')]:
    zrows.append(nm + ' & ' + ' & '.join(f'\\ZJ{SIZE[n]}{REP[rep]}\\ZJ{SIZE[n]}{REP[rep]}Sig' for n in sorted(zj.train_size.unique())) + r' \\')
zrows += [r'\bottomrule', r'\end{tabular}', r'\caption{Zh$\to$Ja, NLLB-600M on FLORES+ (mean of \NSeeds{} seeds; $^{*}$ Holm $p<\AlphaLevel$). The opus-mt Zh$\to$Ja checkpoint was excluded: its released tokenizer lacks the source vocabulary and maps a large share of Chinese input to \texttt{<unk>}.}', r'\label{tab:zhja}', r'\end{table}']
pass  # v4 Paper A: Zh->Ja table (tab:zhja) dropped as off-topic
prow = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{llrrrrrrrrrrr}', r'\toprule',
        r'& & \multicolumn{5}{c}{all characters} & \multicolumn{3}{c}{known characters} & \multicolumn{3}{c}{transfer (known)} \\',
        r'\cmidrule(lr){3-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}',
        r'Enc. & Set & $n$ & \texttt{[UNK]} & acc & maj & shuf. & acc & maj & shuf. & acc & maj & shuf. \\', r'\midrule']
for _, r in cs.iterrows():
    k = f'\\CS{MODEL[r.model]}{PART[r.partition]}'
    tr = f'{k}TrAcc & {k}TrMaj & {k}TrScr' if r.partition != 'Chinese' else '-- & -- & --'
    prow.append(f'{r.model} & {r.partition} & {k}N & {k}Unk & {k}Acc & {k}Maj & {k}Scr & {k}KnownAcc & {k}KnownMaj & {k}KnownScr & {tr} \\\\')
prow += [r'\bottomrule', r'\end{tabular}', r'\caption{Kangxi radical probes (logistic regression, 5-fold CV) on mBERT and XLM-R-large, with majority and shuffled-label baselines. Transfer: probe trained on the Chinese set, tested on known characters of each set. -all: all Japanese/Korean characters in the frequency list; -excl: only those not in the Chinese set (disjoint). \texttt{[UNK]}: share of characters the encoder maps to \texttt{[UNK]}.}', r'\label{tab:probefull}', r'\end{table*}']
pass  # v4 Paper A: mBERT/XLM-R probe table (tab:probefull) dropped as off-topic
order = [f'in{i}' for i in range(1, 13)] + ['final']
pm = [r'\begin{table}[h]', r'\centering\small', r'\begin{tabular}{lrrrr}', r'\toprule',
      r'& \multicolumn{2}{c}{opus-mt} & \multicolumn{2}{c}{NLLB-600M} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
      r'Input to & before & after & before & after \\', r'\midrule']
for pt in order:
    if not any(pt in v for v in CEPTS.values()):
        continue
    lab = 'enc.\\ output' if pt == 'final' else f'layer {pt[2:]}'
    cells = [f'\\CE{M}{PTW[pt]}ProbeBefore & \\CE{M}{PTW[pt]}ProbeAfter' if pt in CEPTS[m] else '-- & --'
             for m, M in [('opus-mt', 'Opus'), ('nllb-600M', 'Nllb')]]
    pm.append(lab + ' & ' + ' & '.join(cells) + r' \\')
pm += [r'\bottomrule', r'\end{tabular}', r'\caption{Kangxi radical probes on MT encoder states (held-out characters), before and after projecting out the probe subspace at that position. Dashes: opus-mt has only \CEOpusNLayers{} encoder layers. Majority baseline: \CEOpusMaj{} (opus-mt), \CENllbMaj{} (NLLB).}', r'\label{tab:probemt}', r'\end{table}']
APP.append('\n'.join(pm))
hyp = [r'\begin{table}[h]', r'\centering\small', r'\begin{tabular}{ll}', r'\toprule',
       r'LoRA rank / $\alpha$ / dropout & \LoraR{} / \LoraAlpha{} / \LoraDropout \\', r'LoRA targets & query, value projections \\',
       r'Learning rate / batch / epochs & \LoraLR{} / \LoraBatch{} / \LoraEpochs \\', r'Max length (tokens) & \MaxLen \\',
       r'Seeds (whole-input grid) & \SeedList \\', r'Test / validation / pool & \NTestSents{} / \NValSents{} / \NPoolSents \\',
       r'\bottomrule', r'\end{tabular}', r'\caption{Fine-tuning and evaluation settings.}', r'\label{tab:hyper}', r'\end{table}']
APP.append('\n'.join(hyp))
W_ = r'>{\raggedright\arraybackslash}p{0.44\columnwidth}'
stat = [r'\begin{table}[h]', r'\centering\small', r'\begin{tabular}{l' + W_ + '}', r'\toprule',
        r'Bootstrap resamples & \NBoot \\', r'\midrule',
        r'$p$-values (coverage) & two-sided, from the bootstrap standard error (normal approximation), so not floored at the bootstrap resolution \\', r'\midrule',
        r'$p$-values (other) & percentile bootstrap \\', r'\midrule',
        r'Holm: remedies & each remedy vs.\ untouched (and stated pairs), all models; COMET, MetricX-24, names, and content words separately \\',
        r'Holm: judge & each system vs.\ untouched, within model, over all/name-only/other subsets (Table~\ref{tab:remedies}, Table~\ref{tab:breadth}) \\',
        r'Holm: initialization & each initialization vs.\ mean, within model and budget (Table~\ref{tab:init}) \\',
        r'Holm: zero data / few pairs & each initialization vs.\ mean at the same budget, within model and split, over subsets \\',
        r'Holm: input grid / erasure & the \NComparisons{} decomposition-grid comparisons; erasure positions within model \\', r'\midrule',
        r'Clustered bootstrap & zero-data and few-pair bounds resample held-out characters (each sentence assigned to its first held-out character); equivalence = 90\% CI within $\pm$\SBMargin{} points \\', r'\midrule',
        r'Probe test split & \CEProbeNTest{} held-out characters; lowest Wilson \CILevel\% lower bound \CEProbeCILoMin \\',
        r'\bottomrule', r'\end{tabular}', r'\caption{Statistical testing.}', r'\label{tab:stats}', r'\end{table}']
APP.append('\n'.join(stat))
jsrc = (ROOT / 'src' / 'llm_word_judge.py').read_text()  # the word judge behind every judged number
sys_prompt = ' '.join(re.findall(r'"([^"]*)"', re.search(r'SYS = \((.*?)\)\n', jsrc, re.S).group(1)))
tmpl = ''.join(re.findall(r'"([^"]*)"', re.search(r'TMPL = \((.*?)\)\n', jsrc, re.S).group(1))).replace('\\n', '\n')
import textwrap
wrap = lambda t: '\n'.join(textwrap.fill(l, 40) if l else '' for l in t.split('\n'))
APP.append(r'\paragraph{Judge prompt.} Below are the system prompt and the user template, copied verbatim from the judge script of our code (\texttt{src/\allowbreak llm\_word\_judge.py}). The unknown characters of the '
           r'source (in zero-data experiments, the held-out ones) are marked with 【】. Each sentence and system takes one forward pass. The score is '
           r'$P(\textit{yes})/(P(\textit{yes})+P(\textit{no}))$ from the next-token distribution (\textit{yes}/\textit{Yes}, \textit{no}/\textit{No} summed), '
           r'and a sentence is judged correct if it exceeds 0.5, so a sentence with several marked characters is correct only if the judge accepts all of them. '
           r'Systems are judged independently. Gemma-2, which has no system role, receives the system text at the start of the user turn.' + '\n' +
           '\n\n' + r'\begin{footnotesize}\begin{verbatim}' + '\n' + wrap(sys_prompt) + '\n\n' + wrap(tmpl) + '\n' + r'\end{verbatim}\end{footnotesize}')
(ROOT / 'latex' / 'generated' / 'appendix_tables.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py — do not edit\n' + '\n\n'.join(APP) + '\n')


# ── v3: content words, initialization sweep, main tables (2026-10-09) ────────
CW_ = pd.read_csv(R / 'content_words.csv')
S = 'content_words.csv'
for m, M in M4.items():
    q = CW_[CW_.model == m]
    if not len(q):
        continue
    a = q[(q.subset == 'all') & (q.cond == 'unk')]
    add(f'CW{M}N', int(a.n_items.iloc[0]), comma(a.n_items.iloc[0]), S); add(f'CW{M}Sents', int(a.n_sents.iloc[0]), comma(a.n_sents.iloc[0]), S)
    for sub, SB in [('all', ''), ('seen', 'Seen'), ('unseen', 'Unseen')]:
        for c, C in C5.items():
            r = q[(q.subset == sub) & (q.cond == c)]
            if len(r):
                add(f'CW{SB}{M}{C}', r.rate.iloc[0], pct(r.rate.iloc[0]), S)
        u = q[(q.subset == sub) & (q.cond == 'unk')]
        if sub != 'all' and len(u):
            add(f'CW{SB}{M}N', int(u.n_items.iloc[0]), comma(u.n_items.iloc[0]), S)
            add(f'CW{SB}{M}Sents', int(u.n_sents.iloc[0]), comma(u.n_sents.iloc[0]), S)
    for pair in [c for c in q.cond.unique() if '-' in c]:
        a_, b_ = pair.split('-')
        r = q[(q.subset == 'all') & (q.cond == pair)]
        if len(r) and a_ in C5 and b_ in C5:
            k = f'CW{M}{C5[a_]}Vs{C5[b_]}'
            add(k, r.rate.iloc[0], sgn(r.rate.iloc[0] * 100, f1) + r'\,pt', S); add(k + 'P', r.p.iloc[0], pval(r.p.iloc[0]), S)
            add(k + 'Sig', r.p.iloc[0], star(r.p.iloc[0]), S)
    tot = q[(q.cond == 'unk') & q.subset.isin(['seen', 'unseen'])].set_index('subset').n_items
    if len(tot) == 2:
        add(f'CW{M}SeenShare', tot['seen'] / tot.sum(), pct(tot['seen'] / tot.sum()), S)
CC_ = pd.read_csv(R / 'content_words_comet.csv')
for m, M in M4.items():
    for c, C in C5.items():
        for sub, SB in [('name_only', 'NameOnly'), ('other', 'Other')]:
            r = CC_[(CC_.model == m) & (CC_.cond == c) & (CC_.subset == sub)]
            if len(r):
                add(f'CC{M}{C}{SB}', r.comet.iloc[0], f3(r.comet.iloc[0]), 'content_words_comet.csv')
    r = CC_[(CC_.model == m) & (CC_.cond == 'unk') & (CC_.subset == 'name_only')]
    if len(r):
        add(f'CC{M}NameOnlyN', int(r.n.iloc[0]), comma(r.n.iloc[0]), 'content_words_comet.csv')
K5_ = pd.read_csv(R / 'k5_stats.csv')
S = 'k5_stats.csv'
ARM = {'lora_unk': 'LoraUnk', 'lora_mean_cjk': 'Mean', 'lora_comp_nbrs': 'Rad', 'lora_pinyin_str': 'Py', 'lora_pinyin_shuf': 'PyShuf',
       'lora_mean_pinyin': 'MeanPy', 'unk': 'Unk'}
MET = {('names', 'all'): 'Names', ('names', 'unseen'): 'Unseen', ('content', 'all'): 'Content', ('comet', 'all'): 'Comet'}
for m, M in M4.items():
    q = K5_[K5_.model == m]
    for (met, sub), MT in MET.items():
        for c, C in ARM.items():
            r = q[(q.metric == met) & (q.subset == sub) & (q.cond == c)]
            if len(r):
                v = r.value.iloc[0]
                add(f'KFive{M}{C}{MT}', v, f3(v) if met == 'comet' else pct(v), S)
        for pair in [c for c in q.cond.unique() if '-' in c]:
            a_, b_ = pair.split('-')
            r = q[(q.metric == met) & (q.subset == sub) & (q.cond == pair)]
            if len(r) and a_ in ARM and b_ in ARM:
                k = f'KFive{M}{ARM[a_]}Vs{ARM[b_]}{MT}'
                v = r.value.iloc[0]
                add(k, v, sgn(v, f3) if met == 'comet' else sgn(v * 100, f1) + r'\,pt', S)
                add(k + 'P', r.p_holm.iloc[0], pval(r.p_holm.iloc[0]), S); add(k + 'Sig', r.p_holm.iloc[0], star(r.p_holm.iloc[0]), S)
    r = q[(q.metric == 'names') & (q.subset == 'unseen') & (q.cond == 'unk')]
    if len(r):
        add(f'KFive{M}UnseenN', int(r.n.iloc[0]), comma(r.n.iloc[0]), S)
add('KFiveSeeds', int(K5_[K5_.cond == 'lora_mean_cjk'].seeds.max()), str(int(K5_[K5_.cond == 'lora_mean_cjk'].seeds.max())), S)
ID_ = pd.read_csv(R / 'init_distance.csv')
for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
    for i, I in [('comp_nbrs', 'Rad'), ('pinyin_str', 'Py')]:
        r = ID_[(ID_.model == m) & (ID_.init == i)]
        add(f'ID{M}{I}CosMean', r.cos_to_mean_median.iloc[0], f2(r.cos_to_mean_median.iloc[0]).replace('-', '$-$'), 'init_distance.csv')
        add(f'ID{M}{I}Pairwise', r.pairwise_cos_mean.iloc[0], f2(r.pairwise_cos_mean.iloc[0]), 'init_distance.csv')

# Table 1 (remedies): rows x (NLLB-3.3B, NLLB-600M) x (names, content words, dCOMET vs untouched)
REM = [('untouched', 'Unk'), ('LoRA alone', 'LoraUnk'), ('pinyin input', 'SelPinyin'), ('pinyin input + LoRA', 'LoraSelPinyin'),
       ('gloss input', 'SelGloss'), ('gloss input + LoRA', 'LoraSelGloss'), ('variant input', 'SelVariant'), ('variant input + LoRA', 'LoraSelVariant'),
       ('decomposed input + LoRA', 'LoraSelRad'), (r'component emb.\ + LoRA', 'LoraCompEmb'), ('new embeddings (frozen)', 'Emb'),
       ('new embeddings + LoRA', 'LoraEmb')]
def remedy_table(models, label, caption, star_ok=True, judge=False):
    w = 4 if judge else 3
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{6pt}', r'\begin{tabular}{l' + 'r' * w * len(models) + '}', r'\toprule',
         '& ' + ' & '.join(r'\multicolumn{%d}{c}{' % w + n + '}' for _, n in models) + r' \\',
         ''.join(r'\cmidrule(lr){%d-%d}' % (2 + w * k, 1 + w * (k + 1)) for k in range(len(models))),
         '& ' + ' & '.join((['names', 'words'] + (['judge'] if judge else []) + [r'$\Delta$COMET']) * len(models)) + r' \\', r'\midrule']
    for lab, C in REM:
        have = lambda M_: SSOT.get(f'NR{M_}{C}', {}).get('raw') is not None and f'CW{M_}{C}' in SSOT
        if not any(have(M) for M, _ in models): continue  # remedy not run for these models
        cells = []
        for M, _ in models:
            v = f'V{M}Held{C}'
            j = f'JM{M}{C}'; js = f'JM{M}{C}VsUnkSig'
            jc = [(f'\\{j}' + (f'\\{js}' if js in SSOT else '')) if j in SSOT else '--'] if judge else []
            if not have(M):
                cells += ['--', '--'] + (['--'] if judge else []) + ['--']; continue
            cells += [f'\\NR{M}{C}', f'\\CW{M}{C}'] + jc + [('0' if C == 'Unk' else f'\\{v}\\{v}Sig' if v in SSOT else '--')]
        L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\midrule', r'\textit{Qwen2.5-7B (no gap), zero-shot} & \NRNllbBigQwen & \CWNllbBigQwen & ' + (('\\JMNllbBigQwen\\JMNllbBigQwenVsUnkSig & ' if 'JMNllbBigQwen' in SSOT else '-- & ') if judge else '') + r'\VNllbBigHeldQwen\VNllbBigHeldQwenSig' + (' &' * w if len(models) > 1 else '') + r' \\'] if models[0][0] == 'NllbBig' else []
    L += [r'\bottomrule', r'\end{tabular}', r'\caption{' + caption + '}', r'\label{' + label + '}', r'\end{table*}']
    return '\n'.join(x for x in L if x)
cap1 = (r'Remedies for out-of-vocabulary characters on the test sentences that contain one. Names: name targets recovered '
        r'(\NRNllbBigTargets{} for NLLB). Words: content-word targets translated (\CWNllbBigN{} for NLLB). Judge: sentences whose unknown words '
        r'the LLM judge accepts, without a dictionary (\JMNllbBigN{} sentences). $\Delta$COMET vs.\ the '
        r'untouched model ($^{*}$paired bootstrap, Holm). LoRA rows are trained on the same mined pairs.')
(ROOT / 'latex' / 'generated' / 'table_remedies.tex').write_text('% AUTO-GENERATED\n' + remedy_table([('NllbBig', 'NLLB-3.3B'), ('Nllb', 'NLLB-600M')], 'tab:remedies', cap1) + '\n')
(ROOT / 'latex' / 'generated' / 'table_remedies_app.tex').write_text('% AUTO-GENERATED\n' + remedy_table([('Opus', 'opus-mt'), ('Mtm', 'M2M-100 1.2B')], 'tab:remedies-app',
    r'Table~\ref{tab:remedies} for opus-mt and M2M-100 (name targets: \NROpusTargets{} and \NRMtmTargets; content words: \CWOpusN{} and \CWMtmN).') + '\n')

# Table 2 (initialization by budget): K=5 (3 seeds) names / unseen / words, K=50 names / words; stars vs mean init (Holm)
INIT = [('LoRA alone (no new rows)', 'LoraUnk', 'LoraUnk'), ('mean', 'Mean', 'LoraEmb'), ('radical (structure)', 'Rad', 'LoraRad'),
        ('pinyin (sound)', 'Py', 'LoraPy'), ('shuffled pinyin', 'PyShuf', 'LoraPyShuf'), ('mean + pinyin', 'MeanPy', 'LoraMeanPy')]
def init_table(models, label, caption):
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{4.5pt}', r'\begin{tabular}{l' + 'rrrrr' * len(models) + '}', r'\toprule',
         '& ' + ' & '.join(r'\multicolumn{5}{c}{' + n + '}' for _, n in models) + r' \\',
         ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 5 * k, 6 + 5 * k) for k in range(len(models))),
         '& ' + ' & '.join([r'\multicolumn{3}{c}{\KLow{} pairs/char}', r'\multicolumn{2}{c}{\MineK{} pairs/char}'] * len(models)) + r' \\',
         ''.join(r'\cmidrule(lr){%d-%d}\cmidrule(lr){%d-%d}' % (2 + 5 * k, 4 + 5 * k, 5 + 5 * k, 6 + 5 * k) for k in range(len(models))),
         '& ' + ' & '.join(['names', 'unseen', 'words', 'names', 'words'] * len(models)) + r' \\', r'\midrule']
    for lab, A, C in INIT:
        cells = []
        for M, _ in models:
            for MT in ['Names', 'Unseen', 'Content']:
                k = f'KFive{M}{A}{MT}'; sk = f'KFive{M}{A}VsMean{MT}Sig'
                cells.append((f'\\{k}' + (f'\\{sk}' if sk in SSOT and A != 'LoraUnk' else '')) if k in SSOT else '--')
            nr = f'NR{M}{C}'; cw = f'CW{M}{C}'
            nsig = f'NR{M}{C}VsLoraEmbSig' if A != 'LoraUnk' else None
            cells.append((f'\\{nr}' + (f'\\{nsig}' if nsig and nsig in SSOT else '')) if nr in SSOT and SSOT[nr]['raw'] is not None else '--')
            cells.append(f'\\{cw}' if cw in SSOT else '--')
        L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\caption{' + caption + '}', r'\label{' + label + '}', r'\end{table*}']
    return '\n'.join(L)
cap2 = (r'Initializing the new embeddings, with LoRA, at two data budgets. \KLow{} pairs per character: mean of \KFiveSeeds{} seeds; '
        r'unseen = names absent from that budget\textquotesingle s training pairs (\KFiveNllbBigUnseenN{} for NLLB). '
        r'$^{*}$differs from mean initialization (paired bootstrap, Holm within model); the LoRA-alone row is a reference and is not tested.')
(ROOT / 'latex' / 'generated' / 'table_init.tex').write_text('% AUTO-GENERATED\n' + init_table([('NllbBig', 'NLLB-3.3B'), ('Nllb', 'NLLB-600M')], 'tab:init', cap2) + '\n')
(ROOT / 'latex' / 'generated' / 'table_init_app.tex').write_text('% AUTO-GENERATED\n' + init_table([('Opus', 'opus-mt'), ('Mtm', 'M2M-100 1.2B')], 'tab:init-app',
    r'Table~\ref{tab:init} for opus-mt and M2M-100.') + '\n')

# ══ v4: judge, breadth, seeds, zero-data, few-shot, neighbor probe, benchmark ══════════════════════════
V4M = {'nllb-600M': 'Nllb', 'nllb-1.3B': 'NllbMid', 'nllb-3.3B': 'NllbBig', 'opus-mt': 'Opus', 'm2m100-1.2B': 'Mtm',
       'madlad-3b': 'Madlad', 'mbart-50': 'Mbart'}
ZI = {'mean': 'Mean', 'radical': 'Rad', 'pred_struct': 'PredStruct', 'pred_struct2': 'PredStructB', 'pred_stroke': 'PredStroke',
      'pred_glyph': 'PredGlyph', 'pinyin': 'Py', 'gloss_mapped': 'GlossMap', 'shuffled_gloss_mapped': 'GlossMapShuf',
      'gloss_mapped_pinyin': 'GlossMapPy', 'gloss_mapped2_pinyin1': 'Weighted', 'perchar': 'PerChar', 'gloss': 'Gloss',
      'gloss_pinyin': 'GlossPy', 'shuffled_gloss': 'GlossShuf', 'pinyin_mapped': 'PyMap', 'pred_sound': 'PredSound',
      'pred_all': 'PredAll', 'shuffled_pinyin': 'PyShuf', 'phon_series': 'PhonSeries', 'phon_comp': 'PhonComp', 'sem_radical': 'SemRad',
      'struct_known': 'StructKnown', 'stroke_known': 'StrokeKnown', 'glyph_known': 'GlyphKnown', 'variant_copy': 'VariantCopy', 'gloss_nbrs': 'GlossNbrs'}
SUB = {'all': 'All', 'name_only': 'Name', 'other': 'Other'}
SPL = {'': '', '_s1': 'SplitB', '_s2': 'SplitC', '_hant': 'Hant'}
NW = {0: 'Zero', 1: 'One', 2: 'Two', 5: 'Five', 10: 'Ten', 20: 'Twenty', 50: 'Fifty'}
def pts(x): return sgn(100 * x, f1)
def p1(x): return pct(x, 1)

# held-out design (zero-data)
for m, M in V4M.items():
    fp = ROOT / 'data' / f'zs_heldout_chars_{m}.json'
    if fp.exists():
        d = json.load(open(fp)); S_ = f'data/{fp.name}'
        add(f'ZsHeld{M}', len(d['heldout_chars']), comma(len(d['heldout_chars'])), S_)
        add(f'ZsTestUnk{M}', d['n_test_unknown_chars'], comma(d['n_test_unknown_chars']), S_)
        add(f'ZsCand{M}', d['n_candidates'], comma(d['n_candidates']), S_)
        add(f'ZsPairsRemoved{M}', d['pairs_before'] - d['pairs_after'], comma(d['pairs_before'] - d['pairs_after']), S_)
d = json.load(open(ROOT / 'data' / 'zs_heldout_chars_nllb-600M.json'))
add('ZsHeldShare', len(d['heldout_chars']) / d['n_candidates'], pct(len(d['heldout_chars']) / d['n_candidates']), 'data/zs_heldout_chars_nllb-600M.json')
fp = ROOT / 'data' / 'zs_heldout_chars_nllb-600M_hant.json'
if fp.exists():
    d = json.load(open(fp)); add('ZsHeldHant', len(d['heldout_chars']), comma(len(d['heldout_chars'])), f'data/{fp.name}')

# LLM judge, main split (NLLB-3.3B: llm_word_judge.csv; NLLB-600M: judge_extra.csv set main600)
JSYS = {'unk': 'Unk', 'lora_unk': 'LoraUnk', 'lora_selpinyin': 'LoraSelPinyin', 'mean_cjk': 'Emb', 'lora_mean_cjk': 'LoraEmb'}
JE = pd.read_csv(R / 'judge_extra.csv')
JSYS.update({'selpinyin': 'SelPinyin', 'lora_selrad': 'LoraSelRad', 'lora_compemb': 'LoraCompEmb', 'qwen': 'Qwen', 'qwen05': 'QwenHalfB', 'qwen15': 'QwenOneHalfB', 'qwen3': 'QwenThreeB', 'selgloss': 'SelGloss', 'lora_selgloss': 'LoraSelGloss', 'selvariant': 'SelVariant', 'lora_selvariant': 'LoraSelVariant'})
JMF = {M: R / f'judge_main_{m}.csv' for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]}
if all(f.exists() for f in JMF.values()):  # one judge run over every Table 1 remedy per model (src/judge_main.py)
    for M, f in JMF.items():
        for _, r in pd.read_csv(f).iterrows():
            sub = SUB[r.subset]; sfx = '' if sub == 'All' else sub
            if r.system.endswith('-unk'):
                k = f'JM{M}{JSYS[r.system[:-4]]}VsUnk{sfx}'
                add(k, r.correct, pts(r.correct), f.name); add(k + 'P', r.p_holm, pval(r.p_holm), f.name); add(k + 'Sig', r.p_holm, star(r.p_holm), f.name)
            else:
                add(f'JM{M}{JSYS[r.system]}{sfx}', r.correct, p1(r.correct), f.name)
                if r.system == 'unk' and sub == 'All': add(f'JM{M}N', int(r.n), comma(r.n), f.name)
else:  # earlier partial runs: llm_word_judge.csv (four NLLB-3.3B systems) and judge_extra.csv (five NLLB-600M systems)
    J0 = pd.read_csv(R / 'llm_word_judge.csv'); J0 = J0[J0.set == 'main']
    for _, r in J0.iterrows():
        sy, sub = r.system, SUB[r.subset]
        if '-' in sy:
            a_ = JSYS[sy.split('-')[0]]; k = f'JMNllbBig{a_}VsUnk' + ('' if sub == 'All' else sub)
            add(k, r.correct, pts(r.correct), 'llm_word_judge.csv'); add(k + 'P', r.p_holm, pval(r.p_holm), 'llm_word_judge.csv'); add(k + 'Sig', r.p_holm, star(r.p_holm), 'llm_word_judge.csv')
        else:
            add(f'JMNllbBig{JSYS[sy]}' + ('' if sub == 'All' else sub), r.correct, p1(r.correct), 'llm_word_judge.csv')
            if sub == 'All' and sy == 'unk': add('JMNllbBigN', int(r.n), comma(r.n), 'llm_word_judge.csv')
    for _, r in JE[JE.set == 'main600'].iterrows():
        if '-' in r.system:
            k = f'JMNllb{JSYS[r.system.split("-")[0]]}VsUnk'
            add(k, r.correct, pts(r.correct), 'judge_extra.csv'); add(k + 'P', r.p_holm, pval(r.p_holm), 'judge_extra.csv'); add(k + 'Sig', r.p_holm, star(r.p_holm), 'judge_extra.csv')
        else:
            add(f'JMNllb{JSYS[r.system]}', r.correct, p1(r.correct), 'judge_extra.csv')
            if r.system == 'unk': add('JMNllbN', int(r.n), comma(r.n), 'judge_extra.csv')

# breadth: Traditional Mandarin / Cantonese (FLORES+ Hant) and WMT24++, judged
JSYS2 = dict(JSYS, lora_comp_nbrs='LoraRad')
for (m, v), g in JE[JE.set.str.startswith('hant_')].groupby(JE.set.str.extract(r'hant_(.+)_(cmn|yue)').apply(tuple, axis=1)):
    M = V4M[m]; Vv = {'cmn': 'Cmn', 'yue': 'Yue'}[v]
    for _, r in g.iterrows():
        if '-' in r.system:
            k = f'JH{M}{Vv}{JSYS2[r.system.split("-")[0]]}VsUnk'
            add(k, r.correct, pts(r.correct), 'judge_extra.csv'); add(k + 'Sig', r.p_holm, star(r.p_holm), 'judge_extra.csv'); add(k + 'P', r.p_holm, pval(r.p_holm), 'judge_extra.csv')
        else:
            add(f'JH{M}{Vv}{JSYS2[r.system]}', r.correct, p1(r.correct), 'judge_extra.csv')
            if r.system == 'unk': add(f'JH{M}{Vv}N', int(r.n), comma(r.n), 'judge_extra.csv')
WS = {'nllb-600M|untouched': 'NllbUnk', 'nllb-600M|new_embeddings': 'NllbEmb', 'nllb-3.3B|untouched': 'NllbBigUnk',
      'nllb-3.3B|new_embeddings': 'NllbBigEmb', 'qwen2.5-7b|zero-shot': 'Qwen'}
for _, r in JE[JE.set == 'wmt24pp'].iterrows():
    if r.system in WS:
        add(f'JW{WS[r.system]}', r.correct, p1(r.correct), 'judge_extra.csv')
for _, r in pd.read_csv(R / 'wmt24pp_judge_stats.csv').iterrows():  # within-model tests (judge_extra compared all to 3.3B untouched)
    a, b = WS[r.a], WS[r.b]; S_ = 'wmt24pp_judge_stats.csv'
    add(f'JW{a}Vs{b}', r.delta, pts(r.delta), S_); add(f'JW{a}Vs{b}Sig', r.p_holm, star(r.p_holm), S_); add(f'JW{a}Vs{b}P', r.p_holm, pval(r.p_holm), S_)
add('JWN', int(JE[JE.set == 'wmt24pp'].n.iloc[0]), comma(JE[JE.set == 'wmt24pp'].n.iloc[0]), 'judge_extra.csv')
W24 = pd.read_csv(R / 'wmt24pp_eval.csv')
for _, r in W24.iterrows():
    k = WS[r.system]; add(f'WC{k}', r.content, p1(r.content), 'wmt24pp_eval.csv'); add(f'WCOMET{k}', r.comet, f3(r.comet), 'wmt24pp_eval.csv')
add('WmtNameTargets', int(W24.name_targets.iloc[0]), str(int(W24.name_targets.iloc[0])), 'wmt24pp_eval.csv')
add('WmtContentN', int(W24.content_items.iloc[0]), comma(W24.content_items.iloc[0]), 'wmt24pp_eval.csv')

# seeds (main remedies, 3 training seeds)
SD = pd.read_csv(R / 'seeds_summary.csv')
add('SdNSeeds', SD.seed.nunique(), str(SD.seed.nunique()), 'seeds_summary.csv')
for mt, Mt in [('names', 'Names'), ('content', 'Content')]:
    v = SD.groupby(['model', 'cond'])[mt].std().max(); add(f'Sd{Mt}SdMax', v, f1(100 * v), 'seeds_summary.csv (max SD over model x remedy, points)')
v = SD.groupby(['model', 'cond']).comet.std().max(); add('SdCometSdMax', v, f3(v), 'seeds_summary.csv')
pv = SD.pivot_table(index=['model', 'seed'], columns='cond', values='content')
add('SdPyBelowLora', int((pv.lora_selpinyin < pv.lora_unk).sum()), str(int((pv.lora_selpinyin < pv.lora_unk).sum())), 'seeds_summary.csv')
add('SdRuns', len(pv), str(len(pv)), 'seeds_summary.csv')
for (m, c), g in SD.groupby(['model', 'cond']):
    for mt, Mt in [('names', 'Names'), ('content', 'Content')]:
        add(f'Sd{V4M[m]}{JSYS[c]}{Mt}', g[mt].mean(), p1(g[mt].mean()), 'seeds_summary.csv')
        add(f'Sd{V4M[m]}{JSYS[c]}{Mt}Sd', g[mt].std(), f1(100 * g[mt].std()), 'seeds_summary.csv')

# zero-data: judge (all splits/models) and dictionary metrics
ZJR = {}
for fp in sorted(R.glob('llm_word_judge_zs_*.csv')):
    if 'gemma' in fp.name: continue  # second-judge files are handled in the v4b section
    mm = re.match(r'llm_word_judge_zs_(.+?)(_s1|_s2|_hant)?\.csv', fp.name); m, sp = mm.group(1), mm.group(2) or ''
    M = V4M[m] + SPL[sp]; Z = pd.read_csv(fp); ZJR[M] = Z
    for _, r in Z.iterrows():
        sub = SUB[r.subset]
        if r.system.endswith('-mean'):
            k = f'ZsJ{M}{ZI[r.system[:-5]]}{sub}Delta'
            add(k, r.correct, pts(r.correct), fp.name); add(k + 'P', r.p_holm, pval(r.p_holm), fp.name); add(k + 'Sig', r.p_holm, star(r.p_holm), fp.name)
        else:
            add(f'ZsJ{M}{ZI[r.system]}{sub}', r.correct, p1(r.correct), fp.name)
            if r.system == 'mean': add(f'ZsJ{M}N{sub}', int(r.n), comma(r.n), fp.name)
for run, newv in [('zsextra', ['phon_series', 'phon_comp', 'sem_radical']), ('zsknown', ['struct_known', 'stroke_known', 'glyph_known', 'variant_copy']), ('zsfocus', ['gloss_nbrs'])]:
    for m in ['nllb-600M', 'nllb-1.3B', 'nllb-3.3B']:
        fp = R / f'llm_word_judge_{run}_{m}.csv'
        if not fp.exists(): continue
        Z = pd.read_csv(fp); M = V4M[m]
        for _, r in Z.iterrows():
            sub = SUB[r.subset]; base_ = r.system[:-5] if r.system.endswith('-mean') else r.system
            if base_ not in newv: continue
            if r.system.endswith('-mean'):
                k = f'ZsJ{M}{ZI[base_]}{sub}Delta'
                add(k, r.correct, pts(r.correct), fp.name); add(k + 'P', r.p_holm, pval(r.p_holm), fp.name); add(k + 'Sig', r.p_holm, star(r.p_holm), fp.name)
            else:
                add(f'ZsJ{M}{ZI[base_]}{sub}', r.correct, p1(r.correct), fp.name)
ROB = ['Nllb', 'NllbSplitB', 'NllbSplitC', 'NllbBig', 'NllbBigSplitB', 'NllbBigSplitC']
for sub in ['All', 'Name', 'Other']:
    n = sum(SSOT[f'ZsJ{M}Weighted{sub}DeltaP']['raw'] < .05 for M in ROB)
    add(f'ZsRobWeighted{sub}', n, str(n), 'llm_word_judge_zs_*.csv (Holm p<.05 count over 3 splits x 2 NLLB)')
add('ZsRobRuns', len(ROB), str(len(ROB)), 'llm_word_judge_zs_*.csv')
STRUCT = ['radical', 'pred_struct', 'pred_struct2', 'pred_stroke', 'pred_glyph']
cells = [(M, i, sub) for M in ['Nllb', 'NllbMid', 'NllbBig'] for i in STRUCT for sub in ['All', 'Name', 'Other']]
cells = [c for c in cells if f'ZsJ{c[0]}{ZI[c[1]]}{c[2]}DeltaP' in SSOT]
nsig = sum(SSOT[f'ZsJ{M}{ZI[i]}{sub}DeltaP']['raw'] < .05 for M, i, sub in cells)
add('ZsStructSig', nsig, str(nsig), 'llm_word_judge_zs_nllb-*.csv'); add('ZsStructCells', len(cells), str(len(cells)), 'llm_word_judge_zs_nllb-*.csv')
for m in ['nllb-600M', 'nllb-1.3B', 'nllb-3.3B']:
    Z = pd.read_csv(R / 'unk_v3_zs' / m / 'zs_eval.csv'); M = V4M[m]; S_ = f'unk_v3_zs/{m}/zs_eval.csv'
    for _, r in Z.iterrows():
        if r.variant.split('-')[0] not in ZI: continue
        mt = {'names': 'Names', 'content': 'Content', 'comet': 'Comet'}[r.metric]; fmt = f3 if mt == 'Comet' else p1
        if r.variant.endswith('-mean'):
            k = f'ZsD{M}{ZI[r.variant[:-5]]}{mt}Delta'
            add(k, r.value, sgn(r.value) if mt == 'Comet' else pts(r.value), S_); add(k + 'P', r.p_holm, pval(r.p_holm), S_); add(k + 'Sig', r.p_holm, star(r.p_holm), S_)
            add(k + 'Praw', r.p, pval(r.p), S_ + ' (uncorrected)')
        else:
            add(f'ZsD{M}{ZI[r.variant]}{mt}', r.value, fmt(r.value), S_)
# raw-gloss circularity: dictionary metric vs judge on the first zero-data judge run (NLLB-3.3B)
J1 = pd.read_csv(R / 'llm_word_judge.csv'); J1 = J1[J1.set == 'zs']
for _, r in J1[J1.system.isin(['gloss-mean', 'gloss_pinyin-mean']) & J1.subset.isin(['other', 'name_only'])].iterrows():
    k = f'ZsCirc{ZI[r.system[:-5]]}Judge' + ('Other' if r.subset == 'other' else 'Name')
    add(k, r.correct, pts(r.correct), 'llm_word_judge.csv'); add(k + 'P', r.p_holm, pval(r.p_holm), 'llm_word_judge.csv')

RV = {'gm_full_ctx': 'FullCtx', 'gm_def_ctx': 'DefCtx', 'gm_full_ctx_py': 'FullCtxPy', 'gm_joint_py_var': 'JointPyVar'} if 'RV' not in globals() else RV  # noqa: F821
def zs_table():
    # (label, macro stem for a given model-subset, or None) ; ZsJ = zero-data runs, ZR = contextual-prior run, FS = 50-pair reference
    zsj = lambda i: (lambda M, sub: f'ZsJ{M}{ZI[i]}{sub}', lambda M, sub: f'ZsJ{M}{ZI[i]}{sub}DeltaSig')
    zr = lambda v: (lambda M, sub: f'ZR{M}{RV[v]}{"" if sub == "All" else sub}', lambda M, sub: f'ZR{M}{RV[v]}{"" if sub == "All" else sub}DeltaSig')
    fs = (lambda M, sub: f'FS{M}MeanFifty{sub}', lambda M, sub: None)
    rows = [('mean (baseline)', zsj('mean')), None,
            ('radical', zsj('radical')), ('phonetic series', zsj('phon_series')), ('components (fit on known chars)', zsj('struct_known')), None,
            ('pinyin (sound)', zsj('pinyin')), None,
            ('static gloss', zsj('gloss_mapped')), ('gloss neighbours (FOCUS-style)', zsj('gloss_nbrs')),
            ('static gloss, shuffled', zsj('shuffled_gloss_mapped')), ('dictionary entry', zr('gm_full_ctx')),
            ("known variant's row", zsj('variant_copy')), None,
            ('dictionary entry + pinyin (recommended)', zr('gm_full_ctx_py')), ('\\quad + LLM definition + variant (stacked)', zr('gm_joint_py_var')), None,
            ('\\textit{reference: all mined pairs}', fs)]
    cols = [('Nllb', 'All'), ('Nllb', 'Name'), ('Nllb', 'Other'), ('NllbMid', 'All'), ('NllbBig', 'All'), ('NllbBig', 'Name'), ('NllbBig', 'Other')]
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{5pt}', r'\begin{tabular}{lrrrrrrr}', r'\toprule',
         r'& \multicolumn{3}{c}{NLLB-600M} & NLLB-1.3B & \multicolumn{3}{c}{NLLB-3.3B} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(lr){6-8}',
         r'initialization & all & names & words & all & all & names & words \\', r'\midrule']
    for row in rows:
        if row is None:
            L.append(r'\addlinespace'); continue
        lab, (fk, fsig) = row; cells = []
        for M, sub in cols:
            k = fk(M, sub); sk = fsig(M, sub)
            cells.append((f'\\{k}' + (f'\\{sk}' if sk and sk in SSOT else '')) if k in SSOT else '--')
        L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}',
          r'\caption{Characters with no training data: held-out characters (\ZsHeldNllb{} of the \ZsCandNllb{} test-set characters with mined pairs) '
          r'have every pair removed and keep their initialization. Sentences judged correct by the Qwen judge on the unknown words '
          r'(\ZsJNllbNAll{} sentences: \ZsJNllbNName{} with only name targets, \ZsJNllbNOther{} others). Structure: three of the eleven structure priors '
          r'(all in Appendix Table~\ref{tab:zsbounds}). The last row trains the held-out characters on every mined pair. '
          r'$^{*}$differs from the mean initialization (paired bootstrap, Holm within model and run).}',
          r'\label{tab:zs}', r'\end{table*}']
    return '\n'.join(L)
(ROOT / 'latex' / 'generated' / 'table_zs.tex').write_text('% AUTO-GENERATED\n' + zs_table() + '\n')

def zs_rob_table():
    rs = [('NLLB-600M, split 1', 'Nllb'), ('NLLB-600M, split 2', 'NllbSplitB'), ('NLLB-600M, split 3', 'NllbSplitC'),
          ('NLLB-1.3B, split 1', 'NllbMid'), ('NLLB-3.3B, split 1', 'NllbBig'), ('NLLB-3.3B, split 2', 'NllbBigSplitB'),
          ('NLLB-3.3B, split 3', 'NllbBigSplitC'), ('NLLB-600M, Traditional', 'NllbHant'), ('NLLB-3.3B, Traditional', 'NllbBigHant'),
          ('opus-mt', 'Opus'), ('M2M-100 1.2B', 'Mtm'), ('MADLAD-400 3B', 'Madlad')]
    L = [r'\begin{table}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}', r'\resizebox{\columnwidth}{!}{%', r'\begin{tabular}{lrrrrr}', r'\toprule',
         r'run & $n$ & mean & \multicolumn{3}{c}{static gloss + pinyin $-$ mean} \\', r'\cmidrule(lr){4-6}', r'& & all & all & names & words \\', r'\midrule']
    for lab, M in rs:
        if f'ZsJ{M}MeanAll' not in SSOT: continue
        c = [f'\\ZsJ{M}NAll', f'\\ZsJ{M}MeanAll'] + [f'\\ZsJ{M}Weighted{s}Delta\\ZsJ{M}Weighted{s}DeltaSig' for s in ['All', 'Name', 'Other']]
        L.append(lab + ' & ' + ' & '.join(c) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}}', r'\caption{Static gloss + pinyin across held-out splits, models, and script. Judged-correct rates (\%) and '
          r'differences in points; $^{*}$Holm $p<0.05$ within run. Traditional: FLORES+ \texttt{cmn\_Hant}/\texttt{yue\_Hant}, almost no name-only sentences.}',
          r'\label{tab:zs-rob}', r'\end{table}']
    return '\n'.join(L)
(ROOT / 'latex' / 'generated' / 'table_zs_rob.tex').write_text('% AUTO-GENERATED\n' + zs_rob_table() + '\n')

def breadth_table():
    sysc = [('Unk', 'untouched'), ('LoraUnk', 'LoRA'), ('LoraSelPinyin', 'pinyin+L'), ('Emb', 'emb.'), ('LoraEmb', 'emb.+L')]
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{2.5pt}', r'\begin{tabular}{ll' + 'r' * len(sysc) + '}', r'\toprule',
         r'test set & model & ' + ' & '.join(n for _, n in sysc) + r' \\', r'\midrule']
    for Vv, vn in [('Cmn', r'Trad.\ Mandarin'), ('Yue', 'Cantonese')]:
        for k, (M, mn) in enumerate([('Nllb', '600M'), ('NllbBig', '3.3B')]):
            cells = []
            for C, _ in sysc:
                key = f'JH{M}{Vv}{C}'; sk = f'JH{M}{Vv}{C}VsUnkSig'
                cells.append(f'\\{key}' + (f'\\{sk}' if sk in SSOT else '') if key in SSOT else '--')
            L.append((vn if k == 0 else '') + f' & {mn} & ' + ' & '.join(cells) + r' \\')
    for k, (M, mn) in enumerate([('Nllb', '600M'), ('NllbBig', '3.3B')]):
        cells = [f'\\JW{M}Unk', '--', '--', f'\\JW{M}Emb\\JW{M}EmbVs{M}UnkSig', '--']
        L.append(('WMT24++' if k == 0 else '') + f' & {mn} & ' + ' & '.join(cells) + r' \\')
    L += [r'& \textit{Qwen2.5-7B} & \multicolumn{%d}{c}{\JWQwen{} (zero-shot)} \\' % len(sysc), r'\bottomrule', r'\end{tabular}',
          r'\caption{Breadth: sentences judged correct (\%). FLORES+ in Traditional script (Mandarin, \JHNllbCmnN{} affected sentences; '
          r'Cantonese, \JHNllbYueN) with fixes trained on WMT19 converted to Traditional, and WMT24++ (\JWN{} affected segments, '
          r'released after Qwen2.5) with the frozen Simplified-script fix. L = with LoRA; emb.\ = new embeddings. '
          r'$^{*}$differs from untouched (paired bootstrap, Holm).}',
          r'\label{tab:breadth}', r'\end{table*}']
    return '\n'.join(L)
(ROOT / 'latex' / 'generated' / 'table_breadth.tex').write_text('% AUTO-GENERATED\n' + breadth_table() + '\n')

# few-shot curve on the judge (each prior vs mean at the same n)
FJ = pd.read_csv(R / 'fewshot_judge.csv')
for _, r in FJ.iterrows():
    if r.n not in NW: continue
    k = f'FS{V4M[r.model]}{ZI[r.init]}{NW[r.n]}{SUB[r.subset]}'
    add(k, r.correct, p1(r.correct), 'fewshot_judge.csv')
    if pd.notna(r.p_holm):
        add(k + 'Delta', r.delta_vs_mean, pts(r.delta_vs_mean), 'fewshot_judge.csv'); add(k + 'Sig', r.p_holm, star(r.p_holm), 'fewshot_judge.csv')
        add(k + 'P', r.p_holm, pval(r.p_holm), 'fewshot_judge.csv')
v = FJ[(FJ.model == 'nllb-600M') & (FJ.init == 'mean') & (FJ.subset == 'name_only') & (FJ.n <= 20)].correct.max()
add('FSNllbMeanNameMaxLeTwenty', v, p1(v), 'fewshot_judge.csv (max over n<=20)')
_fm = FJ[(FJ.init == 'mean') & (FJ.subset == 'all')].set_index(['model', 'n']).correct
for _n, _w in [(5, 'Five'), (10, 'Ten')]:
    _sh = sorted((_fm[m, _n] - _fm[m, 0]) / (_fm[m, 50] - _fm[m, 0]) for m in ['nllb-600M', 'nllb-3.3B'])
    add(f'YReal{_w}Share', _sh, f'{pct(_sh[0])}--{pct(_sh[1])}'.replace('\\%--', '--'),
        f'fewshot_judge.csv: (mean init, n={_n} real pairs - n=0) / (n=50 - n=0), all sentences, Qwen judge, range over the two NLLB sizes')
def jrange_(v):
    v = sorted(v)
    a_, b_ = pct(v[0]), pct(v[-1])
    return a_ if a_ == b_ else f'{a_}--{b_}'


_fp = FJ[(FJ.init == 'gloss_mapped2_pinyin1') & (FJ.subset == 'all')].set_index(['model', 'n']).correct
_sh = sorted((_fp[m, 1] - _fm[m, 0]) / (_fm[m, 50] - _fm[m, 0]) for m in ['nllb-600M', 'nllb-3.3B'])
add('YPriorOnePairShare', _sh, jrange_(_sh), 'fewshot_judge.csv: (static gloss + pinyin prior start, n=1 real pair - mean n=0) / (mean n=50 - mean n=0), Qwen, range over NLLB sizes (descriptive, panel 4 W3)')
_SB_MARGIN = 0.03  # structure_bounds.MARGIN (asserted against SBMargin below)
# Equivalence margin as a share of the reference gain IN THE CELLS TESTED (Qwen; split _s0 from the few-shot curve,
# pilot _s1/_s2 from the information experiment's judge items), not the confirmation cells (panel 4 W4)
_gains = [(_fm[m, 50] - _fm[m, 0]) for m in ['nllb-600M', 'nllb-3.3B']]
for _m in ['nllb-600M', 'nllb-3.3B']:
    for _sp in ['_s1', '_s2']:
        _it = [json.loads(_l) for _l in open(R / f'llm_word_judge_items_zsinfo{_sp}_{_m}.jsonl', encoding='utf-8')]
        _rate = lambda sy: np.mean([_i['p_yes'] > 0.5 for _i in _it if _i['system'] == sy])  # noqa: E731
        _gains.append(_rate('full50') - _rate('mean'))
_ms = sorted(_SB_MARGIN / x for x in _gains)
add('YMarginTestedShare', _ms, jrange_(_ms), 'SBMargin / Qwen reference gain in the cells the equivalence tests used (_s0 NLLB-600M/3.3B, _s1/_s2 x both), range')


def fewshot_table():
    inits = [('mean', 'mean'), ('static gloss + pinyin', 'gloss_mapped2_pinyin1'), ('static gloss + pinyin (1:1)', 'gloss_mapped_pinyin'),
             ('static gloss or pinyin, by character', 'perchar'), ('radical', 'radical'), (r'pred.\ structure', 'pred_struct'), (r'pred.\ glyph', 'pred_glyph')]
    ns = sorted(FJ.n.unique())
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{ll' + 'r' * len(ns) + '}', r'\toprule',
         r'& & \multicolumn{%d}{c}{pairs per held-out character} \\' % len(ns), r'\cmidrule(lr){3-%d}' % (2 + len(ns)),
         'model & initialization & ' + ' & '.join(str(n) for n in ns) + r' \\', r'\midrule']
    for m, mn in [('nllb-600M', 'NLLB-600M'), ('nllb-3.3B', 'NLLB-3.3B')]:
        for sub, sn in [('all', 'all'), ('name_only', 'names'), ('other', 'words')]:
            for k, (lab, i) in enumerate(inits):
                cells = []
                for n in ns:
                    key = f'FS{V4M[m]}{ZI[i]}{NW[n]}{SUB[sub]}'
                    cells.append(f'\\{key}' + (f'\\{key}Sig' if key + 'Sig' in SSOT else '') if key in SSOT else '--')
                L.append((f'{mn}, {sn}' if k == 0 else '') + f' & {lab} & ' + ' & '.join(cells) + r' \\')
            L.append(r'\addlinespace')
    L[-1] = r'\bottomrule'
    L += [r'\end{tabular}', r'\caption{Few-shot curve (Figure~\ref{fig:fewshot}): sentences judged correct (\%) with held-out characters given '
          r'a fixed number of training pairs. $^{*}$differs from the mean initialization at the same budget (paired bootstrap, Holm within model).}',
          r'\label{tab:fewshot}', r'\end{table*}']
    return '\n'.join(L)
(ROOT / 'latex' / 'generated' / 'table_fewshot.tex').write_text('% AUTO-GENERATED\n' + fewshot_table() + '\n')
nl = lambda f: sum(1 for _ in open(ROOT / 'data' / f, encoding='utf-8'))
add('FSFiftyAdded', nl('unk_train_pairs_k50_zs_nllb-600M_few50.jsonl') - nl('unk_train_pairs_k50_zs_nllb-600M.jsonl'),
    comma(nl('unk_train_pairs_k50_zs_nllb-600M_few50.jsonl') - nl('unk_train_pairs_k50_zs_nllb-600M.jsonl')), 'data/unk_train_pairs_k50_zs_nllb-600M_few50.jsonl minus zero-data set')
fs_struct = FJ[FJ.init.isin(['radical', 'pred_struct', 'pred_glyph']) & FJ.p_holm.notna() & (FJ.n > 0)]
add('FSStructSig', int((fs_struct.p_holm < .05).sum()), str(int((fs_struct.p_holm < .05).sum())), 'fewshot_judge.csv (n>0)')
add('FSStructCells', len(fs_struct), str(len(fs_struct)), 'fewshot_judge.csv (n>0)')

# embedding-neighbor probe
NBp = pd.read_csv(R / 'embedding_neighbors.csv')
NG = {('meaning', 'content'): 'Meaning', ('sound', 'all'): 'Sound', ('sound', 'name'): 'SoundName', ('shape', 'semantic_radical'): 'Radical',
      ('shape', 'other_component_only'): 'Component'}
for _, r in NBp.iterrows():
    if (r.probe, r.group) not in NG: continue
    k = f'Nbr{V4M[r.model]}{NG[(r.probe, r.group)]}'
    add(k, r['diff'], f3(r['diff']), 'embedding_neighbors.csv'); add(k + 'Lo', r.ci_lo, f3(r.ci_lo), 'embedding_neighbors.csv'); add(k + 'Hi', r.ci_hi, f3(r.ci_hi), 'embedding_neighbors.csv')
    add(k + 'N', int(r.n), comma(r.n), 'embedding_neighbors.csv')

# Table 1 again, now with the judge column (JM* macros exist only from here on)
(ROOT / 'latex' / 'generated' / 'table_remedies.tex').write_text('% AUTO-GENERATED\n' + remedy_table([('NllbBig', 'NLLB-3.3B'), ('Nllb', 'NLLB-600M')], 'tab:remedies', cap1, judge=True) + '\n')

# released benchmark
B = [json.loads(l) for l in open(ROOT / 'release' / 'oov_benchmark_zh_en.jsonl', encoding='utf-8')]
add('BenchN', len(B), comma(len(B)), 'release/oov_benchmark_zh_en.jsonl')


# ══ v4b (Paper A): second judge, structure bounds, deployment checks ══════════════════════════════════════════
GA = pd.read_csv(R / 'judge_agreement.csv'); GC = pd.read_csv(R / 'judge_compare.csv')
add('GKappaMin', GA.kappa.min(), f2(GA.kappa.min()), 'judge_agreement.csv'); add('GKappaMax', GA.kappa.max(), f2(GA.kappa.max()), 'judge_agreement.csv')
add('GAgreeMin', GA.agreement.min(), pct(GA.agreement.min()), 'judge_agreement.csv'); add('GAgreeMax', GA.agreement.max(), pct(GA.agreement.max()), 'judge_agreement.csv')
r_ = GA[GA.set == 'main']; add('GLenientRatio', (r_.gemma_rate / r_.qwen_rate).mean(), f1((r_.gemma_rate / r_.qwen_rate).mean()), 'judge_agreement.csv (main sets, mean ratio)')
rates = GC[GC.judge.isna()]
for (st, m, sy), r in rates.set_index(['set', 'model', 'system']).iterrows():
    if st == 'main':
        M = V4M[m]; C = JSYS_ALL.get(sy) if 'JSYS_ALL' in globals() else None  # noqa: F821
        C = C or {'unk': 'Unk', 'lora_unk': 'LoraUnk', 'selpinyin': 'SelPinyin', 'lora_selpinyin': 'LoraSelPinyin', 'lora_selrad': 'LoraSelRad',
                  'lora_compemb': 'LoraCompEmb', 'mean_cjk': 'Emb', 'lora_mean_cjk': 'LoraEmb', 'qwen': 'Qwen', 'qwen05': 'QwenHalfB', 'qwen15': 'QwenOneHalfB', 'qwen3': 'QwenThreeB', 'selgloss': 'SelGloss', 'lora_selgloss': 'LoraSelGloss', 'selvariant': 'SelVariant', 'lora_selvariant': 'LoraSelVariant'}[sy]
        add(f'JG{M}{C}', r.gemma, p1(r.gemma), 'judge_compare.csv (Gemma-2-27B)')
    if st == 'wmt24pp':
        add(f'JGW{WS[sy]}', r.gemma, p1(r.gemma), 'judge_compare.csv (Gemma-2-27B)')
T_ = GC[GC.judge.notna()]
def gk(st, m, sy, sub, j):
    q = T_[(T_.set == st) & (T_.model.fillna('') == m) & (T_.system == sy) & (T_.subset == sub) & (T_.judge == j)]; return q.iloc[0]
for j, J_ in [('gemma', 'Gemma'), ('qwen', 'Qwen')]:
    q = gk('wmt24pp', '', 'qwen2.5-7b|zero-shot - nllb-3.3B|new_embeddings', 'all', j)
    add(f'SelfPref{J_}WmtLead', q.delta, pts(q.delta), 'judge_compare.csv')
# how many key comparisons keep their sign and significance under Gemma
keys = T_[T_.set.isin(['main', 'zs', 'wmt24pp'])].pivot_table(index=['set', 'model', 'system', 'subset'], columns='judge', values=['delta', 'p'])
sig_same = int(((keys['p']['gemma'] < .05) == (keys['p']['qwen'] < .05)).sum())
both = (keys['p']['gemma'] < .05) & (keys['p']['qwen'] < .05)
flip = int((both & (np.sign(keys['delta']['gemma']) != np.sign(keys['delta']['qwen']))).sum())
add('GSigAgree', sig_same, str(sig_same), 'judge_compare.csv (same p<.05 status, permutation, uncorrected)'); add('GTests', len(keys), str(len(keys)), 'judge_compare.csv')
add('GSigFlip', flip, str(flip), 'judge_compare.csv (significant under both judges, opposite sign)')
SB = pd.read_csv(R / 'structure_bounds.csv'); STRU = ['radical', 'pred_struct', 'pred_struct2', 'pred_stroke', 'pred_glyph', 'phon_series', 'phon_comp', 'sem_radical', 'struct_known', 'stroke_known', 'glyph_known']
add('SBMargin', 3, '3', 'structure_bounds.py MARGIN')
assert abs(SSOT['SBMargin']['raw'] / 100 - _SB_MARGIN) < 1e-12
z = SB[(SB.judge == 'qwen') & (SB.exp == 'zero-data') & SB.init.isin(STRU) & (SB.subset == 'all')]
add('SBZsCells', len(z), str(len(z)), 'structure_bounds.csv'); add('SBZsEquiv', int(z.equivalent.sum()), str(int(z.equivalent.sum())), 'structure_bounds.csv')
add('SBZsSig', int((z.p_cluster < .05).sum()), str(int((z.p_cluster < .05).sum())), 'structure_bounds.csv')
add('SBZsMaxHi', z.ci95_hi.max(), f1(100 * z.ci95_hi.max()), 'structure_bounds.csv (max upper 95% CI, points)')
add('SBZsMaxHiRound', z.ci95_hi.max(), str(int(np.ceil(100 * z.ci95_hi.max()))), 'structure_bounds.csv (max upper 95% CI, points, rounded up)')
add('SBZsMinLo', z.ci95_lo.min(), sgn(100 * z.ci95_lo.min(), f1), 'structure_bounds.csv')
add('SBZsMdeMed', z.mde.median(), f1(100 * z.mde.median()), 'structure_bounds.csv')
zn = SB[(SB.judge == 'qwen') & (SB.exp == 'zero-data') & SB.init.isin(STRU) & (SB.subset == 'name_only')]
add('SBZsNameMdeMed', zn.mde.median(), f1(100 * zn.mde.median()), 'structure_bounds.csv')
zg = SB[(SB.judge == 'gemma') & (SB.exp == 'zero-data') & SB.init.isin(STRU) & (SB.subset == 'all')]
add('SBZsGemmaSig', int((zg.p_cluster < .05).sum()), str(int((zg.p_cluster < .05).sum())), 'structure_bounds.csv'); add('SBZsGemmaCells', len(zg), str(len(zg)), 'structure_bounds.csv')
f_ = SB[(SB.exp == 'few-shot') & SB.init.isin(STRU)]
add('SBFewCells', len(f_), str(len(f_)), 'structure_bounds.csv'); add('SBFewSigRaw', int((f_.p_cluster < .05).sum()), str(int((f_.p_cluster < .05).sum())), 'structure_bounds.csv (uncorrected)')
fs_ = f_[f_.p_cluster < .05]
add('SBFewSigMax', fs_.delta.max(), f1(100 * fs_.delta.max()), 'structure_bounds.csv'); add('SBFewSigMin', fs_.delta.min(), f1(100 * fs_.delta.min()), 'structure_bounds.csv')
add('SBFewExpected', 0.05 * len(f_), f1(0.05 * len(f_)), 'structure_bounds.csv (alpha x cells)')
add('SBFewSigPositive', int((fs_.delta > 0).sum()), str(int((fs_.delta > 0).sum())), 'structure_bounds.csv')
add('SBClusterSeRatio', float((SB.se_cluster / SB.se_sent).median()), f2(float((SB.se_cluster / SB.se_sent).median())), 'structure_bounds.csv')
def zs_bound_table():
    rows_ = [('radical (components)', 'radical'), ('predicted: components', 'pred_struct'), ('predicted: components, depth 2', 'pred_struct2'),
             ('predicted: strokes', 'pred_stroke'), ('predicted: glyph', 'pred_glyph'), ('phonetic series', 'phon_series'),
             ('phonetic component', 'phon_comp'), ('semantic radical only', 'sem_radical'), ('components (fit on known chars)', 'struct_known'),
             ('known chars: strokes', 'stroke_known'), ('known chars: glyph', 'glyph_known')]
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{lrrr}', r'\toprule',
         r'vs.\ mean init & NLLB-600M & NLLB-1.3B & NLLB-3.3B \\', r'\midrule']
    for lab, i in rows_:
        cells = []
        for m in ['nllb-600M', 'nllb-1.3B', 'nllb-3.3B']:
            q = SB[(SB.judge == 'qwen') & (SB.exp == 'zero-data') & (SB.model == m) & (SB.split == '_s0') & (SB.init == i) & (SB.subset == 'all')]
            if 'run' in SB: q = q.drop_duplicates('init')
            if q.empty: cells.append('--'); continue
            q = q.iloc[0]; k = f'SBT{V4M[m]}{ZI[i]}'
            add(k, q.delta, sgn(100 * q.delta, f1), 'structure_bounds.csv'); add(k + 'Lo', q.ci95_lo, sgn(100 * q.ci95_lo, f1), 'structure_bounds.csv')
            add(k + 'Hi', q.ci95_hi, sgn(100 * q.ci95_hi, f1), 'structure_bounds.csv'); add(k + 'Eq', bool(q.equivalent), r'$^{\dagger}$' if q.equivalent else '', 'structure_bounds.csv')
            cells.append(f'\\{k}{{}} [\\{k}Lo, \\{k}Hi]\\{k}Eq')
        L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\caption{Characters with no training data: change in sentences judged correct (points) when held-out characters start '
          r'from each structure prior instead of the mean, with 95\% CIs from a character-clustered bootstrap (Qwen judge). $^{\dagger}$equivalent to the mean '
          r'within $\pm$\SBMargin{} points (90\% CI inside the margin). The \SBZsCells{} comparisons counted in \S\ref{sec:zerodata} are these cells plus the '
          r'radical prior on the second and third held-out splits of NLLB-600M and NLLB-3.3B.}', r'\label{tab:zsbounds}', r'\end{table*}']
    return '\n'.join(L)
(ROOT / 'latex' / 'generated' / 'table_zsbounds.tex').write_text('% AUTO-GENERATED\n' + zs_bound_table() + '\n')
def gemma_table():
    rows_ = [('untouched', 'Unk'), ('LoRA alone', 'LoraUnk'), ('pinyin input', 'SelPinyin'), ('pinyin input + LoRA', 'LoraSelPinyin'),
             ('gloss input', 'SelGloss'), ('gloss input + LoRA', 'LoraSelGloss'), ('variant input', 'SelVariant'), ('variant input + LoRA', 'LoraSelVariant'),
       ('decomposed input + LoRA', 'LoraSelRad'), (r'component emb.\ + LoRA', 'LoraCompEmb'), ('new embeddings (frozen)', 'Emb'),
             ('new embeddings + LoRA', 'LoraEmb'), (r'\textit{Qwen2.5-7B, zero-shot}', 'Qwen')]
    L = [r'\begin{table}[t]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}', r'\resizebox{\columnwidth}{!}{%', r'\begin{tabular}{lrrrr}', r'\toprule',
         r'& \multicolumn{2}{c}{NLLB-3.3B} & \multicolumn{2}{c}{NLLB-600M} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
         r'& Qwen & Gemma & Qwen & Gemma \\', r'\midrule']
    for lab, C in rows_:
        cells = [f'\\JM{M}{C}' if f'JM{M}{C}' in SSOT else '--' for M in []]
        cells = []
        for M in ['NllbBig', 'Nllb']:
            cells += [f'\\JM{M}{C}' if f'JM{M}{C}' in SSOT else '--', f'\\JG{M}{C}' if f'JG{M}{C}' in SSOT else '--']
        L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}}', r'\caption{Table~\ref{tab:remedies} judged by two LLM judges from different model families: sentences judged '
          r'correct (\%) by Qwen2.5-32B-Instruct and Gemma-2-27B-it. Per-item agreement \GAgreeMin--\GAgreeMax{} ($\kappa$ \GKappaMin--\GKappaMax); '
          r'the two agree on significance in \GSigAgree{} of \GTests{} comparisons, with no significant effect reversed.}', r'\label{tab:gemma}', r'\end{table}']
    return '\n'.join(L)
(ROOT / 'latex' / 'generated' / 'table_gemma.tex').write_text('% AUTO-GENERATED\n' + gemma_table() + '\n')

# compositional structure for characters without data (zero-data split; llm_word_judge_zscomp6_*): frozen vs LoRA, mean vs components
ZCA = {'frozen_mean': 'FrozenMean', 'compemb': 'FrozenComp', 'lora_mean_cjk': 'LoraMean', 'lora_compemb': 'LoraComp'}
for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
    for jt, J_ in [('', ''), ('_gemma-2-27b-it', 'G')]:
        fp = R / f'llm_word_judge_zscomp6_{m}{jt}.csv'
        if not fp.exists(): continue
        Z = pd.read_csv(fp); Z = Z[Z.subset == 'all']
        for _, r in Z.iterrows():
            if '-' in r.system:
                a_ = r.system.split('-')[0]
                if a_ in ZCA:
                    k = f'ZC{J_}{M}{ZCA[a_]}Delta'; add(k, r.correct, pts(r.correct), fp.name); add(k + 'P', r.p_holm, pval(r.p_holm), fp.name)
                    add(k + 'Sig', r.p_holm, star(r.p_holm), fp.name)
            elif r.system in ZCA:
                add(f'ZC{J_}{M}{ZCA[r.system]}', r.correct, p1(r.correct), fp.name)

# few-shot structure across seeds (fewseed_analyze.py): seed-averaged structure-vs-mean at 1-2 pairs
FSD = pd.read_csv(R / 'fewseed.csv')
def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for r_, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r_) * ps[i])); out[i] = run
    return out
for j, J_ in [('qwen', 'Qwen'), ('gemma', 'Gemma')]:
    q = FSD[FSD.judge == j]
    if q.empty: continue
    add(f'FSeed{J_}Max', q.delta_avg.max(), f1(100 * q.delta_avg.max()), 'fewseed.csv'); add(f'FSeed{J_}Cells', len(q), str(len(q)), 'fewseed.csv')
    add(f'FSeed{J_}Seeds', int(q.seeds.max()), str(int(q.seeds.max())), 'fewseed.csv')
    hp = holm(q.p.values); add(f'FSeed{J_}SigHolm', int((hp < .05).sum()), str(int((hp < .05).sum())), 'fewseed.csv (Holm over cells)')
add('FSeedMaxPairs', int(FSD.n_pairs.max()), str(int(FSD.n_pairs.max())), 'fewseed.csv')
_H = lambda sp: set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_nllb-600M{sp}.json'))['heldout_chars'])
_pilot, _conf = _H('_s1') | _H('_s2'), _H('_s3') | _H('_s4')
add('YConfHeldChars', len(_conf), str(len(_conf)), 'data/zs_heldout_chars_nllb-600M_s3/_s4.json')
add('YConfSharedPilot', len(_conf & _pilot), str(len(_conf & _pilot)), 'data/zs_heldout_chars_nllb-600M_s1.._s4.json (confirmation held-out chars also held out in the pilot)')
add('FSeedPositive', int((FSD.delta_avg > 0).sum()), str(int((FSD.delta_avg > 0).sum())), 'fewseed.csv'); add('FSeedAll', len(FSD), str(len(FSD)), 'fewseed.csv')

# generalization: forgetting pilot (forget_pilot.py / forget_analyze.py) and init fidelity (init_fidelity.py)
FPL = pd.read_csv(R / 'forget_pilot.csv'); FPL = FPL[(FPL.judge == 'qwen') & (FPL.subset == 'all')]
FS_ = {'zh-nllb': 'ZhNllb', 'zh-madlad': 'ZhMadlad', 'zh-m2m': 'ZhMtm', 'ja-nllb': 'JaNllb', 'de-nllb': 'DeNllb'}
FI_ = {'mean': 'Mean', 'oracle': 'Oracle', 'radical': 'Rad', 'reading': 'Reading', 'gloss_mapped': 'GlossMap', 'weighted': 'Weighted',
       'shuffled_gloss_mapped': 'GlossMapShuf', 'gloss_mapped_reading': 'GlossMapReading', 'gloss_ctx': 'GlossCtx',
       'gloss_ctx_reading': 'GlossCtxReading', 'pieces': 'Pieces', 'gloss_full_ctx_mapped': 'GlossCtx'}
for _, r in FPL.iterrows():
    if r.init not in FI_: continue
    k = f'FP{FS_[r.setting]}{FI_[r.init]}'
    add(k, r.correct, p1(r.correct), 'forget_pilot.csv')
    if r.init != 'mean':
        add(k + 'Delta', r.delta, pts(r.delta), 'forget_pilot.csv'); add(k + 'Lo', r.ci_lo, sgn(100 * r.ci_lo, f1), 'forget_pilot.csv')
        add(k + 'Hi', r.ci_hi, sgn(100 * r.ci_hi, f1), 'forget_pilot.csv')
        add(k + 'Sig', r.ci_lo > 0 or r.ci_hi < 0, '$^{*}$' if (r.ci_lo > 0 or r.ci_hi < 0) else '', 'forget_pilot.csv (clustered 95% CI excludes 0)')
        if r.init != 'oracle': add(k + 'Gap', r.gap_closed, pct(r.gap_closed), 'forget_pilot.csv (share of mean-to-oracle gap)')
    if pd.notna(r.cos_to_oracle) and r.init != 'oracle': add(k + 'Cos', r.cos_to_oracle, f2(r.cos_to_oracle), 'forget_pilot.csv (mean cosine to the original embedding)')
for st in FS_:
    q = FPL[FPL.setting == st]
    if q.empty: continue
    if len(q):
        add(f'FP{FS_[st]}N', int(q.n.iloc[0]), comma(q.n.iloc[0]), 'forget_pilot.csv'); add(f'FP{FS_[st]}Chars', int(q.n_chars.iloc[0]), str(int(q.n_chars.iloc[0])), 'forget_pilot.csv')
for st in FS_:
    if not (ROOT / 'data' / 'forget' / st / 'meta.json').exists(): continue
    mt = json.load(open(ROOT / 'data' / 'forget' / st / 'meta.json'))
    add(f'FP{FS_[st]}Forgot', len(mt['F']), str(len(mt['F'])), f'data/forget/{st}/meta.json'); add(f'FP{FS_[st]}Held', len(mt['H']), str(len(mt['H'])), f'data/forget/{st}/meta.json')
FPS = pd.read_csv(R / 'forget_pilot.csv'); nm = FPS[(FPS.judge == 'qwen') & (FPS.setting == 'zh-nllb') & (FPS.subset == 'name_only')]
if len(nm): add('FPNameOnlyShare', nm.n.iloc[0] / FPL[FPL.setting == 'zh-nllb'].n.iloc[0], pct(nm.n.iloc[0] / FPL[FPL.setting == 'zh-nllb'].n.iloc[0]), 'forget_pilot.csv')
def forget_table():
    cols = [('struct', 'structure'), ('Reading', 'sound'), ('GlossMap', 'static gloss'), ('GlossCtx', 'dict.\\ entry'), ('GlossMapShuf', 'shuffled')]
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{2.5pt}', r'\begin{tabular}{lrr' + 'r' * len(cols) + 'rr}', r'\toprule',
         r'setting & sentences & mean & ' + ' & '.join(c for _, c in cols) + r' & true emb. & gap closed \\', r'\midrule']
    for st, lab in [('ZhNllb', 'Chinese, NLLB-600M'), ('ZhMadlad', 'Chinese, MADLAD-400 3B'), ('ZhMtm', 'Chinese, M2M-100 1.2B'),
                    ('JaNllb', 'Japanese, NLLB-600M'), ('DeNllb', 'German, NLLB-600M')]:
        if f'FP{st}Mean' not in SSOT: continue
        cells = [f'\\FP{st}N', f'\\FP{st}Mean']
        for c, _ in cols:
            cc = ('Pieces' if st == 'DeNllb' else 'Rad') if c == 'struct' else c
            k = f'FP{st}{cc}Delta'; ks = f'FP{st}{cc}Sig'
            cells.append(f'\\{k}' + (f'\\{ks}' if ks in SSOT else '') if k in SSOT else '--')
        cells += [f'\\FP{st}Oracle', f'\\FP{st}GlossCtxGap' if f'FP{st}GlossCtxGap' in SSOT else '--']
        L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\caption{Generalization by forgetting: \FPZhNllbForgot{} characters (German: words) each model knows are replaced '
          r'by placeholders the model maps to \texttt{<unk>}; \FPZhNllbHeld{} of them get no training data and start from each prior. Mean: sentences judged '
          r'correct (Qwen judge) with the mean initialization; other columns: change in points ($^{*}$character-clustered 95\% CI excludes 0). Structure: radical '
          r'prior (German: the word\textquotesingle s subword pieces); sound: reading (German: none); static gloss / dict.\\ entry: dictionary meaning mapped into the embedding space, '
          r'from static subword embeddings of the first gloss or from the model\textquotesingle s encoder reading the full entry, without pinyin; true emb.: the model\textquotesingle s '
          r'original embedding; gap closed: share of the mean-to-true-embedding gap closed by the dictionary entry.}', r'\label{tab:forget}', r'\end{table*}']
    return '\n'.join(L)
(ROOT / 'latex' / 'generated' / 'table_forget.tex').write_text('% AUTO-GENERATED\n' + forget_table() + '\n')
IFD = pd.read_csv(R / 'init_fidelity_drift.csv')
for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
    q = IFD[IFD.model == m].set_index('init')
    add(f'IF{M}Centroid', q.loc['trained_centroid (control)', 'cos_offset'], f2(q.loc['trained_centroid (control)', 'cos_offset']), 'init_fidelity_drift.csv')
    for i, I in [('pred_struct', 'PredStruct'), ('gloss_mapped', 'GlossMap'), ('radical', 'Rad'), ('shuffled_gloss_mapped', 'GlossMapShuf')]:
        add(f'IF{M}{I}Offset', q.loc[i, 'cos_offset'], f2(q.loc[i, 'cos_offset']), 'init_fidelity_drift.csv')
        add(f'IF{M}{I}Specific', q.loc[i, 'cos_specific'], f2(q.loc[i, 'cos_specific']), 'init_fidelity_drift.csv')

# known-character structure predictors (zs_known_priors.py): cross-validated fit and variant coverage
for m, M in [('nllb-600M', 'Nllb'), ('nllb-1.3B', 'NllbMid'), ('nllb-3.3B', 'NllbBig')]:
    fp = R / 'unk_v3_zs' / m / 'zs_known_priors.json'
    if not fp.exists(): continue
    kp = json.load(open(fp))
    for f_, F_ in [('struct', 'Struct'), ('stroke', 'Stroke'), ('glyph', 'Glyph'), ('gloss', 'Gloss')]:
        add(f'KP{M}{F_}RTwo', kp[f_]['cv_r2'], f'{kp[f_]["cv_r2"]:.3f}'.replace('-', '$-$'), f'unk_v3_zs/{m}/zs_known_priors.json (5-fold CV R^2 on known chars)')
    add(f'KP{M}VariantCov', kp['variant_coverage'], pct(kp['variant_coverage']), f'unk_v3_zs/{m}/zs_known_priors.json')
kpv = [json.load(open(R / 'unk_v3_zs' / m / 'zs_known_priors.json')) for m in ['nllb-600M', 'nllb-1.3B', 'nllb-3.3B'] if (R / 'unk_v3_zs' / m / 'zs_known_priors.json').exists()]
if kpv:
    mx = max(max(k[f]['cv_r2'] for f in ['struct', 'stroke', 'glyph']) for k in kpv)
    add('KPStructRTwoMax', mx, f'{mx:.3f}'.replace('-', '$-$'), 'zs_known_priors.json (max structure CV R^2 over models)')
CB = json.load(open(R / 'cost_benchmark.json'))
for k_, K_ in [('nllb-600M+fix', 'NllbFix'), ('nllb-3.3B+fix', 'NllbBigFix'), ('Qwen2.5-1.5B-Instruct', 'QwenOneHalfB'), ('Qwen2.5-7B-Instruct', 'QwenSevenB')]:
    add(f'Cost{K_}Speed', CB[k_]['sent_per_s'], f1(CB[k_]['sent_per_s']), 'cost_benchmark.json (sentences/s, A100, batch 32)')
    add(f'Cost{K_}Mem', CB[k_]['peak_gib'], f1(CB[k_]['peak_gib']), 'cost_benchmark.json (peak GiB)')
add('CostBatch', CB['batch'], str(CB['batch']), 'cost_benchmark.json'); add('CostGpu', CB['gpu'], CB['gpu'].replace('NVIDIA ', '').replace('-SXM4-80GB', ''), 'cost_benchmark.json')
add('CostSpeedRatio', CB['nllb-600M+fix']['sent_per_s'] / CB['Qwen2.5-1.5B-Instruct']['sent_per_s'], f1(CB['nllb-600M+fix']['sent_per_s'] / CB['Qwen2.5-1.5B-Instruct']['sent_per_s']), 'cost_benchmark.json')

# rich (contextual dictionary) priors on real gaps (zs_rich_priors.py; judged with llm_word_judge --tag _zsrich[_s1|_s2]_<m>)
RV = {'mean': 'Mean', 'gloss_mapped': 'GlossMap', 'gloss_mapped2_pinyin1': 'Weighted', 'gm_first_static': 'FirstStatic', 'gm_full_static': 'FullStatic',
      'gm_first_ctx': 'FirstCtx', 'gm_full_ctx': 'FullCtx', 'gm_full_ctx_mlp': 'FullCtxMlp', 'gm_def_static': 'DefStatic', 'gm_def_ctx': 'DefCtx',
      'gm_joint': 'Joint', 'gm_joint_py': 'JointPy', 'gm_full_ctx_py': 'FullCtxPy', 'gm_joint_py_var': 'JointPyVar', 'comp_meaning_ctx': 'CompMeaning'}
for m in ['nllb-600M', 'nllb-1.3B', 'nllb-3.3B']:
    for sp, SP, tag in [('', '', 'zsrich'), ('_s1', 'SplitB', 'zsrich'), ('_s2', 'SplitC', 'zsrich'), ('', '', 'zscompmean')]:
        for jt, J_ in [('', ''), ('_gemma-2-27b-it', 'G')]:
            fp = R / f'llm_word_judge_{tag}{sp}_{m}{jt}.csv'
            if not fp.exists(): continue
            Z = pd.read_csv(fp); M = V4M[m] + SP
            for _, r in Z.iterrows():
                sx = {'all': '', 'name_only': 'Name', 'other': 'Other'}[r.subset]
                if r.system.endswith('-mean'):
                    v = r.system[:-5]
                    if v in RV and not (tag == 'zscompmean' and v != 'comp_meaning_ctx'):
                        k = f'ZR{J_}{M}{RV[v]}{sx}Delta'; add(k, r.correct, pts(r.correct), fp.name); add(k + 'Sig', r.p_holm, star(r.p_holm), fp.name)
                        add(k + 'P', r.p_holm, pval(r.p_holm), fp.name)
                elif r.system in RV and not (tag == 'zscompmean' and r.system != 'comp_meaning_ctx'):
                    add(f'ZR{J_}{M}{RV[r.system]}{sx}', r.correct, p1(r.correct), fp.name)
    fp = R / 'unk_v3_zs' / m / 'zs_rich_priors.json'
    if fp.exists():
        st_ = json.load(open(fp))
        for v, V in RV.items():
            if v in st_: add(f'ZRFit{V4M[m]}{V}', st_[v]['cv_r2'], (lambda t: '0.000' if t in ('-0.000', '0.000') else t.replace('-', '$-$'))(f'{st_[v]["cv_r2"]:.3f}'), f'unk_v3_zs/{m}/zs_rich_priors.json (CV R^2)')
# confirmation-split range for the pre-specified prior (encoder full entry + pinyin), Qwen judge
_cs = [SSOT[k]['raw'] for k in [f'ZR{M}{S}FullCtxPyDelta' for M in ['Nllb', 'NllbBig'] for S in ['SplitB', 'SplitC']] if k in SSOT]
if _cs:
    add('ZRConfMin', min(_cs), f1(100 * min(_cs)), 'zsrich splits 2-3'); add('ZRConfMax', max(_cs), f1(100 * max(_cs)), 'zsrich splits 2-3')
# share of the full-training gain recovered with zero data (trained reference: matched 50-pair run, same sentences)
for M in ['Nllb', 'NllbBig']:
    for J_ in ['', 'G']:
        b, t = SSOT.get(f'ZR{J_}{M}JointPyVar'), SSOT.get(f'FS{M}MeanFiftyAll')
        mn = SSOT.get(f'ZR{J_}{M}Mean')
        if b and t and mn and J_ == '':
            sh = (b['raw'] - mn['raw']) / (t['raw'] - mn['raw'])
            add(f'ZRRecovered{M}', sh, pct(sh), 'zsrich + fewshot_judge (prior - mean) / (all pairs - mean), Qwen judge')
            b2 = SSOT.get(f'ZR{M}FullCtxPy')
            if b2:
                sh2 = (b2['raw'] - mn['raw']) / (t['raw'] - mn['raw']); add(f'ZRRecoveredPy{M}', sh2, pct(sh2), 'zsrich: encoder full entry + pinyin (pre-specified, no LLM)')
(ROOT / 'latex' / 'generated' / 'table_zs.tex').write_text('% AUTO-GENERATED\n' + zs_table() + '\n')  # again, now that ZR/FS macros exist
# full-training reference on the confirmatory splits: the matched 50-pair run judged alongside mean and the pre-specified
# prior on the same held-out sentences (prep_ref_judge.py; llm_word_judge --tag _zsref<sfx>_<m>)
for J_, jt in [('', ''), ('G', '_gemma-2-27b-it')]:
    _rc, _num, _den = [], 0.0, 0.0
    for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
        for sp, SP in [('_s1', 'SplitB'), ('_s2', 'SplitC')]:
            fp = R / f'llm_word_judge_zsref{sp}_{m}{jt}.csv'
            if not fp.exists(): continue
            Z = pd.read_csv(fp); Z = Z[Z.subset == 'all'].set_index('system').correct
            mn, pr, fu = Z['mean'], Z['gm_full_ctx_py'], Z['full50']
            add(f'ZRRef{J_}{M}{SP}Full', fu, p1(fu), fp.name); add(f'ZRRef{J_}{M}{SP}Mean', mn, p1(mn), fp.name)
            add(f'ZRRef{J_}{M}{SP}Prior', pr, p1(pr), fp.name)
            sh = (pr - mn) / (fu - mn); add(f'ZRRef{J_}{M}{SP}Recovered', sh, pct(sh), fp.name + ' (prior - mean) / (all pairs - mean)')
            _rc.append(sh); _num += pr - mn; _den += fu - mn
    if len(_rc) == 4:
        add(f'ZRRef{J_}RecMin', min(_rc), pct(min(_rc)), 'zsref splits 2-3, both NLLB sizes'); add(f'ZRRef{J_}RecMax', max(_rc), pct(max(_rc)), 'zsref splits 2-3, both NLLB sizes')
        add(f'ZRRef{J_}RecPooled', _num / _den, pct(_num / _den), 'zsref splits 2-3: sum(prior - mean) / sum(all pairs - mean) over the four cells')
# pre-registered trained-row map (notes/prereg_trained_map.md; trmap_analyze.py)
if (R / 'trmap.json').exists():
    TM = json.load(open(R / 'trmap.json')); C_ = TM['cells']
    add('TRCells', len(C_), str(len(C_)), 'trmap.json (model x split x judge cells)')
    add('TRWorse', sum(c['tr_minus_gm'] < 0 for c in C_.values()), str(sum(c['tr_minus_gm'] < 0 for c in C_.values())), 'trmap.json')
    add('TRWorseSig', sum(c['tr_minus_gm'] < 0 and c['p'] < .05 for c in C_.values()), str(sum(c['tr_minus_gm'] < 0 and c['p'] < .05 for c in C_.values())), 'trmap.json (clustered bootstrap, uncorrected)')
    dl = [c['tr_minus_gm'] for c in C_.values()]
    add('TRDeltaMin', min(dl), sgn(100 * min(dl), f1), 'trmap.json'); add('TRDeltaMax', max(dl), sgn(100 * max(dl), f1), 'trmap.json')
    for J, J_ in [('qwen', ''), ('gemma', 'G')]:
        add(f'TR{J_}PooledTr', TM[f'{J}_pooled_tr'], pct(TM[f'{J}_pooled_tr']), 'trmap.json (splits 2-3 pooled recovered share)')
    r2 = [json.load(open(R / f'unk_v3_zs{sp}' / m / 'zs_rich_priors.json'))['tr_full_ctx_py']['cv_r2'] for m in ['nllb-600M', 'nllb-1.3B', 'nllb-3.3B'] for sp in ['', '_s1', '_s2']
          if (R / f'unk_v3_zs{sp}' / m / 'zs_rich_priors.json').exists() and 'tr_full_ctx_py' in json.load(open(R / f'unk_v3_zs{sp}' / m / 'zs_rich_priors.json'))]
    add('TRFitMin', min(r2), f'{min(r2):.2f}', 'zs_rich_priors.json tr_full_ctx_py cv_r2'); add('TRFitMax', max(r2), f'{max(r2):.2f}', 'zs_rich_priors.json tr_full_ctx_py cv_r2')
# equivalence margin relative to the mean-initialized judged-correct rate (zero-data, split 1, three NLLB models)
_mr = [SSOT['SBMargin']['raw'] / 100 / SSOT[f'ZsJ{M}MeanAll']['raw'] for M in ['Nllb', 'NllbMid', 'NllbBig'] if f'ZsJ{M}MeanAll' in SSOT]
add('SBMarginRelMin', min(_mr), pct(min(_mr)), 'SBMargin / ZsJ*MeanAll'); add('SBMarginRelMax', max(_mr), pct(max(_mr)), 'SBMargin / ZsJ*MeanAll')
# confirmatory-splits table: every number behind the headline ranges (ZRConf*, ZRRef*)
def zsconf_table():
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{llrrrrr}', r'\toprule',
         r'model & split & mean & + prior & all pairs & recovered & Gemma rec. \\', r'\midrule']
    for M, lab in [('Nllb', 'NLLB-600M'), ('NllbBig', 'NLLB-3.3B')]:
        L.append(f'{lab} & 1 (selection) & \\ZR{M}Mean & \\ZR{M}FullCtxPyDelta\\ZR{M}FullCtxPyDeltaSig & \\FS{M}MeanFiftyAll & \\ZRRecoveredPy{M} & -- \\\\')
        for SP, n in [('SplitB', '2'), ('SplitC', '3')]:
            L.append(f' & {n} & \\ZR{M}{SP}Mean & \\ZR{M}{SP}FullCtxPyDelta\\ZR{M}{SP}FullCtxPyDeltaSig & \\ZRRef{M}{SP}Full & \\ZRRef{M}{SP}Recovered & \\ZRRefG{M}{SP}Recovered \\\\')
    L += [r'\midrule', r'\multicolumn{5}{l}{splits 2--3, pooled over both models} & \ZRRefRecPooled & \ZRRefGRecPooled \\', r'\bottomrule', r'\end{tabular}',
          r'\caption{The recommended prior (dictionary entry + pinyin) on the split where it was selected and on two splits fixed in advance. '
          r'Mean: judged correct (\%, Qwen judge) with the mean initialization; + prior: change in points ($^{*}$Holm $p<0.05$); all pairs: the same characters '
          r'trained on every mined pair from the mean initialization; recovered: (prior $-$ mean) / (all pairs $-$ mean). Pooled: summed gains over summed '
          r'full-training gains. Split 1 is optimistic because the prior was chosen there.}', r'\label{tab:zsconf}', r'\end{table*}']
    return '\n'.join(L)
(ROOT / 'latex' / 'generated' / 'table_zsconf.tex').write_text('% AUTO-GENERATED\n' + zsconf_table() + '\n')
# MADLAD-400 3B (almost no gap) on the NLLB-affected sentences (madlad_heldout.py; judge_main ONLY_CONDS, OUT_TAG=_madlad)
_mf = R / 'unk_v3' / 'nllb-3.3B' / 'madlad_heldout_affected_step0.json'
if _mf.exists():
    MDJ = json.load(open(_mf)); add('MDComet', float(np.mean(MDJ['comet_scores'])), f3(float(np.mean(MDJ['comet_scores']))), _mf.name)
    add('MDUnkSents', MDJ['n_madlad_unknown_sents'], comma(MDJ['n_madlad_unknown_sents']), _mf.name + ' (NLLB-affected sentences with a char MADLAD cannot read)')
    for ln in open(R / 'madlad_bench_score.txt'):
        k_, *_r = ln.split()
        if k_ in ('names', 'content'):
            v_ = int(_r[0]) / int(_r[2]); add({'names': 'MDNames', 'content': 'MDContent'}[k_], v_, p1(v_), 'madlad_bench_score.txt (release/score.py)')
    for jt, J_ in [('', ''), ('_gemma-2-27b-it', 'G')]:
        fp = R / f'judge_main_nllb-3.3B_madlad{jt}.csv'
        if not fp.exists(): continue
        Z = pd.read_csv(fp); A_ = Z[Z.subset == 'all'].set_index('system')
        add(f'MD{J_}Judge', A_.loc['madlad', 'correct'], p1(A_.loc['madlad', 'correct']), fp.name)
        r_ = A_.loc['madlad-lora_mean_cjk']; add(f'MD{J_}VsFix', r_.correct, pts(r_.correct), fp.name); add(f'MD{J_}VsFixP', r_.p_holm, pval(r_.p_holm), fp.name)
        r_ = A_.loc['madlad-qwen']; add(f'MD{J_}VsQwen', r_.correct, pts(r_.correct), fp.name); add(f'MD{J_}VsQwenP', r_.p_holm, pval(r_.p_holm), fp.name)
# human evaluation (analyze_human_eval.py -> results/human_eval.json; HE_JSON overrides the path for dry runs only)
_hp = Path(os.environ.get('HE_JSON', R / 'human_eval.json'))
if _hp.exists():
    HE = json.load(open(_hp)); src_ = _hp.name
    add('HEKappa', HE['fleiss_kappa'], f2(HE['fleiss_kappa']), src_); add('HEAlpha', HE['kripp_alpha_ordinal'], f2(HE['kripp_alpha_ordinal']), src_)
    add('HENameN', HE['n_name_all'], str(HE['n_name_all']), src_); add('HEContentN', HE['n_content_all'], str(HE['n_content_all']), src_)
    for kind, K in [('name', 'Name'), ('content', 'Content')]:
        for sy, S_ in [('unk', 'Unk'), ('lora_selpinyin', 'Py'), ('lora_mean_cjk', 'Emb'), ('qwen', 'Qwen')]:
            v_ = HE[f'strict_{kind}_all_{sy}']; add(f'HE{K}{S_}', v_, pct(v_), src_ + ' (strict: majority yes)')
        for o, O in [('lora_selpinyin', 'Py'), ('unk', 'Unk')]:
            t_ = HE[f'test_{kind}_lora_mean_cjk_vs_{o}']; add(f'HE{K}EmbVs{O}P', t_['p_holm'], pval(t_['p_holm']), src_ + ' (sign test, Holm)')
            add(f'HE{K}EmbVs{O}Sig', t_['p_holm'], star(t_['p_holm']), src_)
    gaps = {}
    for jn, J_ in [('qwen', 'Q'), ('gemma-2-27b-it', 'G')]:
        for blk, B_ in [('all', ''), ('zerodata', 'Zs')]:
            c_ = HE[f'calib_{jn}_strict_{blk}']
            add(f'HE{B_}Calib{J_}Agree', c_['agreement'], pct(c_['agreement']), src_); add(f'HE{B_}Calib{J_}Kappa', c_['kappa'], f2(c_['kappa']), src_)
        g_ = [HE[f'rate_{jn}_{sy}']['judge'] - HE[f'rate_{jn}_{sy}']['human_strict'] for sy in ['unk', 'lora_selpinyin', 'lora_mean_cjk', 'qwen']]
        add(f'HE{J_}GapMin', min(g_), sgn(100 * min(g_), f1), src_ + ' (judge - human rate, per system, points)'); add(f'HE{J_}GapMax', max(g_), sgn(100 * max(g_), f1), src_)
        sp_ = HE[f'selfpref_{jn}']
        for k_, K_ in [('delta', ''), ('ci_lo', 'Lo'), ('ci_hi', 'Hi')]: add(f'HESelfPref{J_}{K_}', sp_[k_], sgn(100 * sp_[k_], f1), src_ + ' (points)')
        for x, y, X in [('lora_mean_cjk', 'unk', 'FixUnk'), ('lora_mean_cjk', 'lora_selpinyin', 'FixPy'), ('gm_full_ctx_py', 'mean', 'Zs')]:
            d_ = HE.get(f'differr_{jn}_{x}_vs_{y}')
            if d_:
                for k_, K_ in [('delta', ''), ('ci_lo', 'Lo'), ('ci_hi', 'Hi')]: add(f'HEDiff{J_}{X}{K_}', d_[k_], sgn(100 * d_[k_], f1), src_ + ' (differential judge error, points)')
    for sy, S_ in [('mean', 'Mean'), ('gm_full_ctx_py', 'Prior')]:
        if f'zerodata_strict_{sy}' in HE: add(f'HEZs{S_}', HE[f'zerodata_strict_{sy}'], pct(HE[f'zerodata_strict_{sy}']), src_)
# zero/few-pair frequency under smaller parallel corpora (pair_frequency.py)
if (R / 'pair_frequency.json').exists():
    PF = json.load(open(R / 'pair_frequency.json')); _PN = {'10000': 'TenK', '100000': 'HundredK', '1000000': 'OneM', '10000000': 'TenM'}
    add('PFCorpus', PF['corpus_pairs'], comma(PF['corpus_pairs']), 'pair_frequency.json'); add('PFChars', PF['test_unknown_chars'], comma(PF['test_unknown_chars']), 'pair_frequency.json')
    for k, v in PF['sizes'].items():
        K = _PN.get(k, 'Full')
        add(f'PFZero{K}', v['zero_share'], pct(v['zero_share'], 1 if v['zero_share'] < .05 else 0), 'pair_frequency.json'); add(f'PFLtFive{K}', v['lt5_share'], pct(v['lt5_share'], 1 if v['lt5_share'] < .05 else 0), 'pair_frequency.json')
        add(f'PFSentZero{K}', v['sent_with_zero_share'], pct(v['sent_with_zero_share']), 'pair_frequency.json')
# Chinese -> low-resource targets with the rows trained on Chinese-English (lowres_targets.py)
if (R / 'lowres' / 'lowres_stats.json').exists():
    LR = json.load(open(R / 'lowres' / 'lowres_stats.json'))
    LT = {'swh_Latn': ('Swh', 'Swahili'), 'yor_Latn': ('Yor', 'Yoruba'), 'amh_Ethi': ('Amh', 'Amharic'), 'zul_Latn': ('Zul', 'Zulu'), 'lao_Laoo': ('Lao', 'Lao'), 'fra_Latn': ('Fra', 'French (control)')}
    LM = {'nllb-600M': 'Nllb', 'nllb-3.3B': 'NllbBig'}
    cells = [(m, t) for m in LM for t in LT if t in LR.get(m, {})]
    ph = dict(zip(cells, holm([LR[m][t]['fix-untouched_p'] for m, t in cells])))
    for m, M in LM.items():
        if m not in LR: continue
        add(f'LR{M}N', LR[m]['n'], comma(LR[m]['n']), 'lowres_stats.json (affected FLORES+ devtest sentences)')
        for t, (T, _) in LT.items():
            r = LR[m][t]
            for s, S in [('untouched', 'Untouched'), ('fix', 'Fix'), ('qwen7b', 'Qwen')]:
                add(f'LR{M}{T}{S}', r[s], f1(r[s]), 'lowres_stats.json (chrF++)')
                if f'comet_{s}' in r: add(f'LR{M}{T}{S}Comet', r[f'comet_{s}'], f3(r[f'comet_{s}']), 'lowres_stats.json (COMET-22)')
            add(f'LR{M}{T}FixDelta', r['fix-untouched'], sgn(r['fix-untouched'], f1), 'lowres_stats.json'); add(f'LR{M}{T}FixDeltaSig', ph[(m, t)], star(ph[(m, t)]), 'lowres_stats.json (paired bootstrap, Holm over models x targets)')
            add(f'LR{M}{T}QwenDelta', r['fix-qwen7b'], sgn(r['fix-qwen7b'], f1), 'lowres_stats.json')
    lr_d = [LR[m][t]['fix-untouched'] for m, t in cells if t != 'fra_Latn']
    add('LRLowMin', min(lr_d), sgn(min(lr_d), f1), 'lowres_stats.json (fix - untouched, low-resource targets)'); add('LRLowMax', max(lr_d), sgn(max(lr_d), f1), 'lowres_stats.json')
    add('LRLowSig', sum(ph[c] < .05 for c in cells if c[1] != 'fra_Latn'), str(sum(ph[c] < .05 for c in cells if c[1] != 'fra_Latn')), 'lowres_stats.json'); add('LRLowCells', len(lr_d), str(len(lr_d)), 'lowres_stats.json')
    rows = []
    for t, (T, name) in LT.items():
        rows.append(name + ' & ' + ' & '.join(f'\\LR{M}{T}Untouched & \\LR{M}{T}Fix\\LR{M}{T}FixDeltaSig & \\LR{M}{T}Qwen' for M in LM.values()) + r' \\')
    (ROOT / 'latex' / 'generated' / 'table_lowres.tex').write_text('% AUTO-GENERATED\n' + '\n'.join([
        r'\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{lcccccc}', r'\toprule',
        r' & \multicolumn{3}{c}{NLLB-600M (\LRNllbN{} sent.)} & \multicolumn{3}{c}{NLLB-3.3B (\LRNllbBigN{} sent.)} \\',
        r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}', r'Target & untouched & + fix & Qwen-7B & untouched & + fix & Qwen-7B \\', r'\midrule'] + rows + [
        r'\bottomrule', r'\end{tabular}',
        r'\caption{Chinese into other languages: chrF++ on FLORES+ devtest sentences containing a character the model cannot read. The fix\textquotesingle s rows were trained on Chinese--English pairs only and are used unchanged. $^{*}$: + fix differs from untouched (paired bootstrap, Holm over models and targets). Qwen-7B: Qwen2.5-7B-Instruct, zero-shot.}',
        r'\label{tab:lowres}', r'\end{table*}']) + '\n')
CK = json.load(open(R / 'paperA_checks.json'))
add('UnaffectedIdentical', min(CK['unaffected_identical_nllb-600M'], CK['unaffected_identical_nllb-3.3B']), pct(min(CK['unaffected_identical_nllb-600M'], CK['unaffected_identical_nllb-3.3B'])), 'paperA_checks.json')
add('UnaffectedN', CK['newstest_unaffected_n'], comma(CK['newstest_unaffected_n']), 'paperA_checks.json'); add('NewsSampleN', CK['newstest_n'], comma(CK['newstest_n']), 'paperA_checks.json')
add('RowsAdded', CK['rows_added'], comma(CK['rows_added']), 'paperA_checks.json'); add('RowsTrained', CK['rows_trained'], comma(CK['rows_trained']), 'paperA_checks.json')
add('MineMinFreq', 5, '5', 'mine_unk_pairs.py MIN_FREQ')
for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
    add(f'ParamsAdded{M}', CK[f'params_added_{m}'], f"{CK[f'params_added_{m}'] / 1e6:.0f}M", 'paperA_checks.json')
    add(f'ParamsAddedPct{M}', CK[f'params_added_{m}'] / CK[f'params_total_{m}'], pct(CK[f'params_added_{m}'] / CK[f'params_total_{m}'], 1), 'paperA_checks.json (vs nominal size)')
add('YueOnly', CK['hant_yue_only'], str(CK['hant_yue_only']), 'paperA_checks.json'); add('YueOnlyTrained', CK['hant_yue_only_trained'], str(CK['hant_yue_only_trained']), 'paperA_checks.json')
add('YueAffectedByOnly', CK['hant_yue_affected_by_only'], str(CK['hant_yue_affected_by_only']), 'paperA_checks.json'); add('YueUnknown', CK['hant_yue_unknown'], str(CK['hant_yue_unknown']), 'paperA_checks.json')
add('NameFP', CK['name_fp_removed'], str(CK['name_fp_removed']), 'paperA_checks.json'); add('NameEnglishWords', CK['name_targets_english_words'], str(CK['name_targets_english_words']), 'paperA_checks.json')
mx = max(abs(a - b) for a, b in CK['name_rates_with_without_fp'].values())
add('NameFPMaxShift', mx, f1(100 * mx), 'paperA_checks.json (max change in name rate, points)')
add('BenchAnyModel', CK['bench_n'], comma(CK['bench_n']), 'paperA_checks.json'); add('BenchNllb', CK['bench_nllb_affected'], comma(CK['bench_nllb_affected']), 'paperA_checks.json')
add('CWSingleN', CK['content_single_n_nllb-3.3B'], str(CK['content_single_n_nllb-3.3B']), 'paperA_checks.json (content_floor.py)')
for m_, M_ in [('nllb-3.3B', 'NllbBig'), ('nllb-600M', 'Nllb')]:
    for c_, C_ in [('unk', 'Unk'), ('lora_unk', 'LoraUnk'), ('lora_selpinyin', 'LoraSelPinyin'), ('mean_cjk', 'Emb'), ('lora_mean_cjk', 'LoraEmb')]:
        k_ = f'content_single_{m_}_{c_}'
        if k_ in CK: add(f'CWSingle{M_}{C_}', CK[k_], pct(CK[k_]), 'paperA_checks.json (content_floor.py)')
add('VarTestCov', CK['variant_test_covered'] / CK['variant_test_unknown'], pct(CK['variant_test_covered'] / CK['variant_test_unknown']), 'paperA_checks.json (test-pool NLLB-unknown chars with a known Unihan variant)')
add('TierOneSize', CK['tier_sizes']['1'], comma(CK['tier_sizes']['1']), 'paperA_checks.json (kTGH tier 1)')
for m_, M_ in [('nllb-600M', 'Nllb'), ('m2m100-1.2B', 'Mtm'), ('opus-mt', 'Opus'), ('madlad-3b', 'Madlad')]:
    add(f'TierOneUnk{M_}', CK[f'tier_unknown_{m_}']['1'], comma(CK[f'tier_unknown_{m_}']['1']), 'paperA_checks.json (coverage_tiers.py)')
add('TierOneTestUnk', CK['tier_test_unknown_nllb']['1'], comma(CK['tier_test_unknown_nllb']['1']), 'paperA_checks.json (coverage_tiers.py)')
add('BenchNModels', len(CK['bench_models']), str(len(CK['bench_models'])), 'paperA_checks.json')

# ── Framing Y draft ──────────────────────────────────────────────────────────
decision_files = [R / 'pilot_decision.json', R / 'confirmation_decision.json']
if all(path.is_file() for path in decision_files):
    decisions = [json.loads(path.read_text()) for path in decision_files]
    for macro, variant_key in [('DraftUsageRecovery', 'primary'), ('DraftDefinitionRecovery', 'gm_full_ctx_py')]:
        values = {}
        for judge in decisions[0]['pooled']:
            gains, full = [], []
            for decision in decisions:
                variant = decision['primary'] if variant_key == 'primary' else variant_key
                for name, cell in decision['cells'].items():
                    if name.startswith(f'{judge}|'):
                        full.append(cell['full50_gain'])
                        gains.append(cell[f'rate_{variant}'] - cell['rate_mean'])
            values[judge] = sum(gains) / sum(full)
        display = '--'.join(pct(v) for v in sorted(values.values()))
        add(macro, values, display, 'pilot_decision.json + confirmation_decision.json (pooled across cells within judge)')

if (R / 'into_zh_summary.json').is_file():
    writing = json.loads((R / 'into_zh_summary.json').read_text())
    # The initial writing split is reported separately from the reviewer replication.
    for macro, condition, metric in [('DraftWritingRecall', 'synth', 'recall'),
                                    ('DraftWritingPrecision', 'synth', 'precision'),
                                    ('DraftRealWritingRecall', 'few50', 'recall'),
                                    ('DraftRealWritingPrecision', 'few50', 'precision')]:
        values = [cell['heldout_s1'][condition][metric] for cell in writing.values()]
        display = '--'.join(dict.fromkeys(pct(v) for v in sorted(values)))
        add(macro, values, display, f'into_zh_summary.json (_s1, {condition}, {metric})')


# ── Framing Y: reviewer experiments (information matching, writing families, coverage-matched robustness) ──
def jrange(vals, f=pct):
    """Display values as 'min--max' (one value if equal at display precision)."""
    vals = sorted(vals)
    shown = list(dict.fromkeys([f(vals[0]), f(vals[-1])]))
    return '--'.join(shown)


def thin(n):
    """Integer with thin-space digit groups, so it can sit inside a bracketed [lo, hi] range."""
    return f'{n:,}'.replace(',', r'\,')


def cell_range(vals, f, bracket=False):
    vals = [v for v in vals if v is not None]
    if not vals:
        return '--'
    lo, hi = min(vals), max(vals)
    if f(lo) == f(hi):
        return f(lo)
    return f'[{f(lo)}, {f(hi)}]' if bracket else f'{f(lo)}--{f(hi)}'


if (R / 'recipe_baseline.json').is_file():  # h and i (notes/prereg_recipe_baseline.md)
    RB_ = json.loads((R / 'recipe_baseline.json').read_text())
    assert RB_['h1_recipe_safe_to_generate'] and not RB_['i1_recipe_beats_rewrite'] and not RB_['i2_rewrite_beats_recipe']
    for J_, jn in [('Q', 'qwen'), ('G', 'gemma')]:
        rd = RB_['reading'][jn]
        add(f'YRw{J_}', rd['share_rewrite']['point'], pct(rd['share_rewrite']['point']), f'recipe_baseline.json ({jn}, pooled rewrite share)')
        c = rd['synth10_prior-rewrite']
        add(f'YRwDiff{J_}', c['point'], sgn(100 * c['point'], f1), f'recipe_baseline.json ({jn}, synth10_prior - rewrite, points)')
        add(f'YRwDiffCI{J_}', c['ci'], f"{sgn(100 * c['ci'][0], f1)} to {sgn(100 * c['ci'][1], f1)}", f'recipe_baseline.json ({jn}, CI of synth10_prior - rewrite, points)')
        sp_ = RB_['split_descriptive'][jn]
        for sy, mk in [('rewrite', 'Rw'), ('synth10_prior', 'Ten')]:
            for k, mk2 in [('names', 'Names'), ('other', 'Other')]:
                add(f'YSplit{mk}{mk2}{J_}', sp_[sy][k]['rate'], pct(sp_[sy][k]['rate']), f'recipe_baseline.json ({jn}, judged correct, {sy}, {k} sentences, descriptive)')
        for k, mk2 in [('names', 'Names'), ('other', 'Other')]:
            d_ = sp_['recipe_minus_rewrite'][k]
            add(f'YSplitDiff{mk2}{J_}', d_['point'], sgn(100 * d_['point'], lambda x: f'{x:.0f}'), f'recipe_baseline.json ({jn}, synth10_prior - rewrite, {k}, points, descriptive)')
            add(f'YSplitDiffCI{mk2}{J_}', d_['ci'], f"{sgn(100 * d_['ci'][0], lambda x: f'{x:.0f}')} to {sgn(100 * d_['ci'][1], lambda x: f'{x:.0f}')}", f'recipe_baseline.json ({jn}, CI, {k}, character bootstrap)')
    W_ = RB_['writing']
    add('YRecipeBreaks', sum(W_[c]['synth10_prior']['breaks'] for c in W_), str(sum(W_[c]['synth10_prior']['breaks'] for c in W_)), 'recipe_baseline.json (cells where synth10_prior breaks writing)')
    add('YRecipeWriteCells', len(W_), str(len(W_)), 'recipe_baseline.json (writing cells)')
    pr_ = [W_[c]['synth10_prior']['precision'] for c in W_]
    add('YRecipeWritePrec', pr_, jrange(pr_), 'recipe_baseline.json (synth10_prior writing precision, range over cells)')
    fb_ = [v['fallback'] / v['n'] for v in RB_['rewrite_stats'].values()]
    add('YRwFallback', fb_, jrange(fb_), 'recipe_baseline.json (share of sentences the rewrite left unchanged, range over cells)')
    add('YRwTone', RB_['split_descriptive']['rewrite_tone_share'], pct(RB_['split_descriptive']['rewrite_tone_share']), 'recipe_baseline.json (rewrite outputs with a pinyin tone mark)')

if (R / 'seeds.json').is_file():  # s (notes/prereg_seeds.md): seed-averaged estimates over training seeds 0-2
    SD_ = json.loads((R / 'seeds.json').read_text())
    assert SD_['s1_three_quarters'] and SD_['s3_usage_beats_definitions'] and SD_['s4_usage_beats_prior'] and not SD_['s2_ten_beats_twenty']
    add('YSeedN', 3, 'three', 'seeds_analyze.py (SEEDS = 0, 1, 2)')
    pts_ = lambda v: f'{100 * v:.0f}'  # noqa: E731
    _agr, _kap, _gq = [], [], []
    for _m in ['nllb-600M', 'nllb-3.3B']:
        for _sp in ['_s3', '_s4']:
            _v = {}
            for _jt in ['', '_gemma-2-27b-it']:
                for _l in open(R / f'llm_word_judge_items_zsteach{_sp}_{_m}{_jt}.jsonl', encoding='utf-8'):
                    _i = json.loads(_l)
                    _v.setdefault((_i['idx'], _i['system']), {})[_jt] = _i['p_yes'] > 0.5
            _pairs = [(x[''], x['_gemma-2-27b-it']) for x in _v.values() if len(x) == 2]
            _a = np.mean([q == g for q, g in _pairs]); _pq = np.mean([q for q, _ in _pairs]); _pg = np.mean([g for _, g in _pairs])
            _pe = _pq * _pg + (1 - _pq) * (1 - _pg)
            _agr.append(_a); _kap.append((_a - _pe) / (1 - _pe))
            _dis = [(q, g) for q, g in _pairs if q != g]
            _gq.append(np.mean([g and not q for q, g in _dis]))
    add('YJudgeAgree', _agr, jrange(_agr), 'judge items _zsteach_s3/_s4 seed 0 (share of items both judges label alike, range over 4 cells)')
    add('YJudgeKappa', _kap, '--'.join(dict.fromkeys([f'{min(_kap):.2f}', f'{max(_kap):.2f}'])), 'same, Cohen kappa')
    add('YJudgeGemmaYes', _gq, jrange(_gq), 'same, share of disagreements where Gemma accepts and Qwen rejects')
    if (R / 'context_split.json').is_file():
        CX_ = json.loads((R / 'context_split.json').read_text())
        add('YCxSeenN', CX_['counts']['seen'], comma(CX_['counts']['seen']), 'context_split.json'); add('YCxNewN', CX_['counts']['new'], comma(CX_['counts']['new']), 'context_split.json')
        for J_, jn in [('Q', 'qwen'), ('G', 'gemma')]:
            for sub, mk in [('seen', 'Seen'), ('new', 'New'), ('fresh', 'Fresh')]:
                x_ = CX_['judges'][jn][sub]
                add(f'YCx{mk}Ten{J_}', x_['share_synth10_prior']['point'], pct(x_['share_synth10_prior']['point']), f'context_split.json ({jn}, {sub}, ten examples)')
                add(f'YCx{mk}Prior{J_}', x_['share_gm_full_ctx_py']['point'], pct(x_['share_gm_full_ctx_py']['point']), f'context_split.json ({jn}, {sub}, prior)')
                d_ = x_['synth10_prior-gm_full_ctx_py']
                add(f'YCx{mk}Lead{J_}', d_['point'], pts_(d_['point']), f'context_split.json ({jn}, {sub}, ten examples - prior, share points)')
                add(f'YCx{mk}LeadCI{J_}', d_['ci'], f"{sgn(100 * d_['ci'][0], lambda x: f'{x:.0f}')} to {sgn(100 * d_['ci'][1], lambda x: f'{x:.0f}')}", f'context_split.json ({jn}, {sub}, CI)')
            x_ = CX_['judges'][jn]['pilot_new']
            add(f'YCxPilotNewTen{J_}', x_['share_synth10_mean']['point'], pct(x_['share_synth10_mean']['point']), f'context_split.json ({jn}, pilot new, ten examples)')
            add(f'YCxPilotNewDef{J_}', x_['share_def10_mean']['point'], pct(x_['share_def10_mean']['point']), f'context_split.json ({jn}, pilot new, definitions)')
            d_ = x_['synth10_mean-def10_mean']
            add(f'YCxPilotNewLead{J_}', d_['point'], pts_(d_['point']), f'context_split.json ({jn}, pilot new, examples - definitions)')
            add(f'YCxPilotNewLeadCI{J_}', d_['ci'], f"{sgn(100 * d_['ci'][0], lambda x: f'{x:.0f}')} to {sgn(100 * d_['ci'][1], lambda x: f'{x:.0f}')}", f'context_split.json ({jn}, pilot new, CI)')
    for J_, jn in [('Q', 'qwen'), ('G', 'gemma')]:
        c_, p_ = SD_['judges'][jn]['confirmation'], SD_['judges'][jn]['pilot']
        for mk, k in [('Ten', 'share_synth10_prior'), ('Twenty', 'share_synth20_prior'), ('Prior', 'share_gm_full_ctx_py')]:
            add(f'YSeed{mk}{J_}', c_[k]['point'], pct(c_[k]['point']), f'seeds.json ({jn}, confirmation, {k}, mean over seeds)')
            add(f'YSeed{mk}CI{J_}', c_[k]['ci'], f"{pct(c_[k]['ci'][0])}--{pct(c_[k]['ci'][1])}", f'seeds.json ({jn}, confirmation, {k}, seed-aware CI)')
        for mk, k, blk_ in [('TenMinusTwenty', 'synth10_prior-synth20_prior', c_), ('TenMinusPrior', 'synth10_prior-gm_full_ctx_py', c_), ('UseMinusDef', 'synth10_mean-def10_mean', p_)]:
            add(f'YSeed{mk}{J_}', blk_[k]['point'], pts_(blk_[k]['point']), f'seeds.json ({jn}, {k}, share points)')
            add(f'YSeed{mk}CI{J_}', blk_[k]['ci'], f"{sgn(100 * blk_[k]['ci'][0], lambda x: f'{x:.0f}')} to {sgn(100 * blk_[k]['ci'][1], lambda x: f'{x:.0f}')}", f'seeds.json ({jn}, CI of {k}, share points)')

if (R / 'seeds.json').is_file():  # per-seed pooled shares (panel 4 W5)
    SDp_ = json.loads((R / 'seeds.json').read_text())['judges']
    rows = []
    for setn, arms in [('confirmation', [('gm_full_ctx_py', 'Prior'), ('synth10_prior', '10 examples, prior'), ('synth20_prior', '20 examples, prior')]),
                       ('pilot', [('gm_full_ctx_py', 'Prior'), ('synth10_mean', '10 examples, mean'), ('def10_mean', '10 definitions, mean')])]:
        rows.append(r'\multicolumn{7}{l}{\emph{' + ('Confirmation ($s_4,s_5$)' if setn == 'confirmation' else 'Pilot ($s_2,s_3$)') + r'}} \\')
        for v, name in arms:
            vals = [pct(SDp_[j][setn]['per_seed'][k][v]) for j in ['qwen', 'gemma'] for k in range(3)]
            rows.append(f'{name} & ' + ' & '.join(vals) + r' \\')
    T = [r'\begin{table}[t]', r'\centering\small\setlength{\tabcolsep}{2pt}', r'\begin{tabular}{lcccccc}', r'\toprule',
         r' & \multicolumn{3}{c}{Qwen judge} & \multicolumn{3}{c}{Gemma judge} \\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'Condition & seed 0 & 1 & 2 & seed 0 & 1 & 2 \\', r'\midrule', *rows, r'\bottomrule', r'\end{tabular}',
         r'\caption{Recovered share per training seed (pooled over NLLB-600M and NLLB-3.3B and two splits; pre-registered). Seed 0 is the original run. \emph{Prior} is the dictionary prior; \emph{prior} and \emph{mean} after a training set name the initialization. The prior is not trained, so it varies only through the zero-data and reference runs.}',
         r'\label{tab:seeds}', r'\end{table}']
    (ROOT / 'latex' / 'generated' / 'table_seeds.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(T) + '\n')

if (R / 'reviewer_information.json').is_file():
    INFO = json.loads((R / 'reviewer_information.json').read_text())
    for macro, s in [('YSynthMean', 'synth10_mean'), ('YNodictMean', 'nodict10_mean'), ('YDefMean', 'def10_mean'), ('YPriorInfo', 'gm_full_ctx_py')]:
        vals = {j: INFO['pooled'][j][s] for j in INFO['pooled']}
        add(macro, vals, jrange(vals.values()), f'reviewer_information.json (pooled {s}, Qwen/Gemma)')
    for macro, c in [('YDefMinusSynth', 'def10_mean-synth10_mean'), ('YSynthMinusNodict', 'synth10_mean-nodict10_mean'), ('YDefMinusPrior', 'def10_mean-gm_full_ctx_py')]:
        vals = {j: -INFO['contrasts'][j][c] for j in INFO['contrasts']}  # displayed as a positive gap in points
        add(macro, vals, jrange(vals.values(), lambda v: f'{100 * v:.0f}'), f'reviewer_information.json (minus {c}, points)')
    add('YUsageCriterion', INFO['usage_criterion_met'], 'met' if INFO['usage_criterion_met'] else 'not met', 'reviewer_information.json')

if (R / 'coverage_matched.json').is_file():
    CM = json.loads((R / 'coverage_matched.json').read_text())
    judges = [j for j in CM if j != 'covered_chars']
    for macro, sub, c in [('YDefSynthGapMatched', 'matched', 'def10_mean-synth10_mean'), ('YDefPriorGapMatched', 'matched', 'def10_mean-gm_full_ctx_py')]:
        vals = {j: -CM[j][sub]['contrasts'][c]['point'] for j in judges}
        add(macro, vals, jrange(vals.values(), lambda v: f'{100 * v:.0f}'), f'coverage_matched.json ({sub}, minus {c}, points)')
    for macro, sub, s in [('YSynthMatched', 'matched', 'synth10_mean'), ('YNodictMatched', 'matched', 'nodict10_mean'), ('YDefMatched', 'matched', 'def10_mean')]:
        vals = {j: CM[j][sub]['shares'][s]['point'] for j in judges}
        add(macro, vals, jrange(vals.values()), f'coverage_matched.json ({sub} pooled {s})')
    # clustered CI bounds of the definition-minus-usage gap (all sentences), widest over judges, in points
    hi = max(-CM[j]['all']['contrasts']['def10_mean-synth10_mean']['ci'][0] for j in judges)
    lo = min(-CM[j]['all']['contrasts']['def10_mean-synth10_mean']['ci'][1] for j in judges)
    add('YDefSynthGapCILo', lo, f'{100 * lo:.0f}', 'coverage_matched.json (all; lowest lower CI bound of usage-minus-definition gap over judges)')
    add('YDefSynthGapCIHi', hi, f'{100 * hi:.0f}', 'coverage_matched.json (all; highest upper CI bound over judges)')
    sent = sum(v['sentences'] for v in CM[judges[0]]['counts'].values()); kept = sum(v['matched'] for v in CM[judges[0]]['counts'].values())
    add('YMatchedSentShare', kept / sent, pct(kept / sent), 'coverage_matched.json (matched / all judged sentences, 4 cells)')

if (R / 'followup_abc.json').is_file():
    FU = json.loads((R / 'followup_abc.json').read_text())
    JJ = FU['judges']
    def _pts(v): return f'{100 * v:.0f}'
    for macro, k in [('YDefsentMean', 'defsent10_mean'), ('YGsynthMean', 'gsynth10_mean'), ('YLateTen', 'synthlate10_prior'),
                     ('YTenPrior', 'synth10_prior'), ('YTwentyPrior', 'synth20_prior')]:
        vals = {j: JJ[j]['point'][k] for j in JJ}
        add(macro, vals, jrange(vals.values()), f'followup_abc.json (pooled {k}, 4 pilot cells)')
    for macro, k, sub in [('YUsageMinusDefsent', 'synth10_mean-defsent10_mean', None), ('YDefsentMinusDef', 'defsent10_mean-def10_mean', None),
                          ('YDefsentMinusDefMatched', 'defsent10_mean-def10_mean', 'a'), ('YUsageMinusDefsentMatched', 'synth10_mean-defsent10_mean', 'a'),
                          ('YGsynthMinusDef', 'gsynth10_mean-def10_mean', None), ('YGsynthMinusSynth', 'gsynth10_mean-synth10_mean', None),
                          ('YLateDrop', 'synth10_prior-synthlate10_prior', None), ('YTenTwentyGap', 'synth10_prior-synth20_prior', None)]:
        vals = {j: (JJ[j]['matched'][sub]['point'] if sub else JJ[j]['point'])[k] for j in JJ}
        add(macro, vals, jrange(vals.values(), _pts), f'followup_abc.json ({k}{", matched " + sub if sub else ""}, points)')
    for macro, k in [('YUsageMinusDefsentCILo', 'synth10_mean-defsent10_mean'), ('YGsynthMinusSynthCILo', 'gsynth10_mean-synth10_mean'),
                     ('YDefsentMinusDefCILo', 'defsent10_mean-def10_mean')]:
        lo = min(JJ[j]['ci'][k][0] for j in JJ)
        add(macro, lo, f'{100 * lo:.1f}', f'followup_abc.json (lowest lower CI bound of {k} over judges, points)')
    hi = max(max(JJ[j]['ci'][k][1] for j in JJ) for k in ['synth10_prior-synthlate10_prior', 'synth10_prior-synth20_prior'])
    lo = min(min(JJ[j]['ci'][k][0] for j in JJ) for k in ['synth10_prior-synthlate10_prior', 'synth10_prior-synth20_prior'])
    add('YLateCILo', lo, sgn(100 * lo, lambda v: f'{v:.0f}'), 'followup_abc.json (lowest lower CI bound, 10-vs-late and 10-vs-20 contrasts)')
    add('YLateCIHi', hi, sgn(100 * hi, lambda v: f'{v:.0f}'), 'followup_abc.json (highest upper CI bound, same contrasts)')
    add('YLateReading', FU['c_reading'], {'mixed': 'split between the judges', 'quantity': 'quantity', 'later examples worse': 'later examples worse'}[FU['c_reading']], 'followup_abc.json (pre-stated g/2 rule)')
    add('YFollowAudit', FU['audit']['all_verdicts_equal'], str(len(FU['audit']['rows'])), 'followup_abc.json (re-judged arm-cells, all verdicts equal)')
    assert FU['audit']['all_verdicts_equal']

if (R / 'followup_a2.json').is_file():
    A2 = json.loads((R / 'followup_a2.json').read_text())
    JA = A2['judges']
    vals = {j: JA[j]['point']['defsentnp10_mean'] for j in JA}
    add('YDefsentNpMean', vals, jrange(vals.values()), 'followup_a2.json (pooled defsentnp10_mean, 4 pilot cells)')
    for macro, k in [('YUsageMinusDefsentNp', 'synth10_mean-defsentnp10_mean'), ('YDefsentNpMinusDef', 'defsentnp10_mean-def10_mean'),
                     ]:
        vals = {j: JA[j]['point'][k] for j in JA}
        add(macro, vals, jrange(vals.values(), lambda v: f'{100 * v:.0f}'), f'followup_a2.json ({k}, points)')
        lo, hi = min(JA[j]['ci'][k][0] for j in JA), max(JA[j]['ci'][k][1] for j in JA)
        add(macro + 'CILo', lo, sgn(100 * lo, lambda v: f'{v:.0f}'), f'followup_a2.json (lowest lower CI bound of {k} over judges, points)')
        add(macro + 'CIHi', hi, sgn(100 * hi, lambda v: f'{v:.0f}'), f'followup_a2.json (highest upper CI bound of {k} over judges, points)')
    k = 'defsentnp10_mean-defsent10_mean'
    mx = max(abs(JA[j]['point'][k]) for j in JA)
    add('YDefsentNpVsDefsentMax', mx, f'{100 * mx:.0f}', f'followup_a2.json (largest |{k}| over judges, points)')
    lo, hi = min(JA[j]['ci'][k][0] for j in JA), max(JA[j]['ci'][k][1] for j in JA)
    add('YDefsentNpVsDefsentCILo', lo, sgn(100 * lo, lambda v: f'{v:.0f}'), f'followup_a2.json (lowest lower CI bound of {k})')
    add('YDefsentNpVsDefsentCIHi', hi, sgn(100 * hi, lambda v: f'{v:.0f}'), f'followup_a2.json (highest upper CI bound of {k})')
    assert A2['usage_beats_defsentnp_both'] and A2['audit_all_verdicts_equal']
    def _cov(f, sp):
        H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_nllb-600M{sp}.json'))['heldout_chars'])
        return len({json.loads(l)['char'] for l in open(ROOT / 'data' / f, encoding='utf-8')} & H)
    for macro, f in [('YCovDefsentNp', 'llm_teacher_defsentnp_pairs.jsonl'), ('YCovDefsent', 'llm_teacher_defsent_pairs.jsonl')]:
        cv = [_cov(f, sp) for sp in ['_s1', '_s2']]
        add(macro, cv, f'{min(cv)}' if min(cv) == max(cv) else f'{min(cv)}--{max(cv)}', f'data/{f} (held-out characters with >= 1 pair, per pilot split)')

if (R / 'followup_focus.json').is_file():
    FF = json.loads((R / 'followup_focus.json').read_text())
    JF = FF['judges']
    vals = {j: JF[j]['point']['focus_bert'] for j in JF}
    add('YFocusMean', vals, jrange(vals.values()), 'followup_focus.json (pooled focus_bert, 4 pilot cells)')
    for macro, k in [('YUsageMinusFocus', 'synth10_mean-focus_bert'), ('YPriorMinusFocus', 'gm_full_ctx_py-focus_bert')]:
        vals = {j: JF[j]['point'][k] for j in JF}
        add(macro, vals, jrange(vals.values(), lambda v: f'{100 * v:.0f}'), f'followup_focus.json ({k}, points)')
        lo, hi = min(JF[j]['ci'][k][0] for j in JF), max(JF[j]['ci'][k][1] for j in JF)
        add(macro + 'CILo', lo, sgn(100 * lo, lambda v: f'{v:.0f}'), f'followup_focus.json (lowest lower CI bound of {k})')
        add(macro + 'CIHi', hi, sgn(100 * hi, lambda v: f'{v:.0f}'), f'followup_focus.json (highest upper CI bound of {k})')
    lo = min(JF[j]['ci']['focus_bert'][0] for j in JF)
    add('YFocusCILo', lo, pct(lo), 'followup_focus.json (lowest lower CI bound of focus_bert)')
    cv = min(FF['coverage'].values())
    add('YFocusCoverage', cv, pct(cv), 'followup_focus.json (held-out characters with a bert-base-chinese token)')
    assert FF['focus_helps'] and FF['usage_beats_focus'] and FF['audit_all_verdicts_equal']

if (R / 'chuvash' / 'analysis.json').is_file():
    CA = json.loads((R / 'chuvash' / 'analysis.json').read_text())
    CM_ = CA['models']; CMS = {'nllb-600M': 'Small', 'nllb-3.3B': 'Big'}
    CARMS = [('unk', 'no fix'), ('strip', 'strip diacritics'), ('mean', 'mean row'), ('parts', 'base letter'),
             ('usage10_mean', 'usage, 10 LLM pairs'), ('usage10_parts', '\\quad base letter start'), ('real10_mean', '10 real pairs'), ('full', 'every real pair')]
    for m, M_ in CMS.items():
        for a_, _ in CARMS:
            add(f'YChv{M_}{a_.replace("_", "").replace("10", "Ten").title()}', CM_[m]['chrf'][a_], f1(CM_[m]['chrf'][a_]), f'chuvash/analysis.json ({m} {a_} chrF++)')
        for k, K in [('parts-mean', 'PartsDelta'), ('usage10_mean-mean', 'UsageDelta'), ('full-mean', 'FullDelta')]:
            v = CM_[m]['diff'][k]
            add(f'YChv{M_}{K}', v['point'], sgn(v['point'], f1), f'chuvash/analysis.json ({m} {k}, chrF++ points)')
            add(f'YChv{M_}{K}CI', v['ci'], f"{sgn(v['ci'][0], f1)} to {sgn(v['ci'][1], f1)}", f'chuvash/analysis.json ({m} {k} 95% CI)')
    US = json.loads((R / 'chuvash' / 'usage_stats.json').read_text())
    add('YChvUsageForms', sum(v['kept'] > 0 for v in US.values()), str(sum(v['kept'] > 0 for v in US.values())), 'chuvash/usage_stats.json (letter forms with usable teacher pairs)')
    add('YChvForms', len(US), str(len(US)), 'chuvash/usage_stats.json (letter forms)')
    PR = json.loads((R / 'chuvash' / 'prep.json').read_text())
    add('YChvTrainPairs', PR['train'], comma(PR['train']), 'chuvash/prep.json')
    for k in ['parts_help', 'usage_helps', 'combine']:
        add(f'YChvReading{k.replace("_", " ").title().replace(" ", "")}', CA[k], 'holds' if CA[k] else 'fails', 'chuvash/analysis.json (pre-registered reading)')
    rows = []
    for a_, name in CARMS:
        rows.append(f'{name} & ' + ' & '.join(f"{f1(CM_[m]['chrf'][a_])} & {CM_[m]['comet'][a_]:.3f}" for m in CMS) + r' \\')
    T = [r'\begin{table}[t]', r'\centering\small\setlength{\tabcolsep}{2pt}', r'\begin{tabular}{lcccc}', r'\toprule',
         r' & \multicolumn{2}{c}{NLLB-600M} & \multicolumn{2}{c}{NLLB-3.3B} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
         r'Row & chrF++ & COMET & chrF++ & COMET \\', r'\midrule', *rows, r'\bottomrule', r'\end{tabular}',
         r'\caption{Chuvash letters NLLB cannot read (pre-registered; FLORES+ devtest, Chuvash$\to$English). Every row except the last two uses no Chuvash parallel data.}',
         r'\label{tab:chuvash}', r'\end{table}']
    (ROOT / 'latex' / 'generated' / 'table_chuvash.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(T) + '\n')

if (R / 'pinyin_naming.json').is_file():
    PN = json.loads((R / 'pinyin_naming.json').read_text())
    add('YDefsentPinyin', PN['defsent']['share'], pct(PN['defsent']['share']), 'pinyin_naming.json (definitional pairs naming the character by pinyin)')
    u = [PN['usage_qwen']['share'], PN['usage_gemma']['share']]
    add('YUsagePinyin', u, jrange(u), 'pinyin_naming.json (usage pairs, both teachers)')
    if 'defsentnp' in PN:
        add('YDefsentNpPinyin', PN['defsentnp']['share'], pct(PN['defsentnp']['share'], 1), 'pinyin_naming.json (pinyin-free definitional pairs)')

if (R / 'llm_newtok.json').is_file():
    LN = json.loads((R / 'llm_newtok.json').read_text())
    RD, WR_ = LN['reading'], LN['all6']['writing']  # reading: the pre-registered Qwen cells; writing: all six cells
    A6 = LN['all6']['reading']
    for macro, k in [('YLlmAllSynth', 'synth10'), ('YLlmAllDef', 'def10')]:
        vals = {j: A6[j]['point'][k] for j in A6}
        add(macro, vals, jrange(vals.values()), f'llm_newtok.json all6 (pooled reading share {k}, 6 cells incl. Llama-3.1-8B, descriptive)')
    vals = {j: A6[j]['point']['synth10-def10'] for j in A6}
    add('YLlmAllSynthMinusDef', vals, jrange(vals.values(), lambda v: f'{100 * v:.0f}'), 'llm_newtok.json all6 (synth10 - def10, points)')
    lo = min(A6[j]['ci']['synth10-def10'][0] for j in A6)
    add('YLlmAllSynthMinusDefCILo', lo, f'{100 * lo:.0f}', 'llm_newtok.json all6 (lowest lower CI bound of synth10 - def10, points)')
    for macro, k in [('YLlmGloss', 'gloss'), ('YLlmDef', 'def10'), ('YLlmSynth', 'synth10'), ('YLlmGlossSynth', 'gloss_synth10')]:
        vals = {j: RD[j]['point'][k] for j in RD}
        add(macro, vals, jrange(vals.values()), f'llm_newtok.json (pooled reading share {k}, 4 cells)')
    vals = {j: RD[j]['point']['synth10-def10'] for j in RD}
    add('YLlmSynthMinusDef', vals, jrange(vals.values(), lambda v: f'{100 * v:.0f}'), 'llm_newtok.json (synth10 - def10, points)')
    vals = {j: RD[j]['real50_minus_mean']['point'] for j in RD}
    add('YLlmGate', vals, jrange(vals.values(), lambda v: f'{100 * v:.0f}'), 'llm_newtok.json (real50 - mean judged-correct rate, points)')
    vals = {j: RD[j]['point']['native'] for j in RD}
    add('YLlmNativeRatio', vals, jrange(vals.values(), f1), 'llm_newtok.json (native share: own-token reading gain / real50 gain)')
    def wr(arm, key): return [c[arm][key] for c in WR_.values()]
    for macro, arm, key, f in [('YLlmDefPrec', 'def10', 'precision', lambda v: pct(v, 1)), ('YLlmSynthPrec', 'synth10', 'precision', lambda v: pct(v, 1)),
                               ('YLlmRealPrec', 'real50', 'precision', pct), ('YLlmSynthRecall', 'synth10', 'recall', pct),
                               ('YLlmRealRecall', 'real50', 'recall', pct), ('YLlmDefRecall', 'def10', 'recall', pct)]:
        add(macro, wr(arm, key), jrange(wr(arm, key), f), f'llm_newtok.json (writing {key}, {arm}, 4 cells)')
    for macro, arm in [('YLlmDefChrfDrop', 'def10'), ('YLlmSynthChrfDrop', 'synth10'), ('YLlmRealChrfDrop', 'real50')]:
        vals = [c['mean']['chrf'] - c[arm]['chrf'] for c in WR_.values()]
        add(macro, vals, jrange(vals, f1), f'llm_newtok.json (chrF of mean minus {arm}, points)')
    em = wr('gloss', 'emissions')
    add('YLlmGlossEmissions', em, str(max(em)), 'llm_newtok.json (most new-token emissions of the gloss start in any cell)')
    for arm, macro in [('gloss', 'YLlmBrokenGloss'), ('synth10', 'YLlmBrokenSynth'), ('real50', 'YLlmBrokenReal'), ('def10', 'YLlmBrokenDef')]:
        add(macro, LN['all6']['breaks_in_cells'][arm], str(LN['all6']['breaks_in_cells'][arm]), f'llm_newtok.json all6 (cells where {arm} breaks generation)')
    add('YLlmCells', len(WR_), str(len(WR_)), 'llm_newtok.json')
    assert LN['validity_gate']
    rows = []
    for arm, name in [('gloss', r'Definition start (gloss), no training'), ('def10', r'Definitions: 10 pairs'), ('synth10', r'10 LLM examples'),
                      ('gloss_synth10', r'Definition start + 10 LLM examples'), ('real50', r'Every real pair (reference)')]:
        rd = ' & '.join('--' if arm == 'real50' else f"{pct(RD[j]['point'][arm])} {{\\scriptsize({pct(RD[j]['ci'][arm][0])}--{pct(RD[j]['ci'][arm][1])})}}" for j in ['qwen', 'gemma'])
        rec = cell_range(wr(arm, 'recall'), pct, bracket=True)
        pr = [x for x in wr(arm, 'precision') if x is not None]
        prec = cell_range(pr, lambda v: pct(v, 1), bracket=True) if pr else 'n/a'
        dc = cell_range([c[arm]['chrf'] - c['mean']['chrf'] for c in WR_.values()], lambda v: sgn(v, f1), bracket=True)
        rows.append(f'{name} & {rd} & {rec} & {prec} & {dc} \\\\')
    T = [r'\begin{table*}[t]', r'\centering\small\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lccccc}', r'\toprule',
         r' & \multicolumn{2}{c}{Reading: recovered share} & \multicolumn{3}{c}{Writing (range over cells)} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}',
         r'New-token row & Qwen & Gemma & recall & precision & chrF vs.\ mean \\', r'\midrule', *rows, r'\bottomrule', r'\end{tabular}',
         r'\caption{New tokens in a decoder-only LLM (Qwen2.5-1.5B- and Qwen2.5-7B-Instruct, pre-registered; Llama-3.1-8B-Instruct added in the rerun, descriptive; NLLB held-out characters of two splits, all weights frozen except the new rows). Reading: pooled share of the reference gain over the four Qwen cells, with character-clustered 95\% CIs. Writing, as [min, max] over all six cells: recall and precision of the new tokens in English$\to$Chinese output and chrF change against the untrained mean row; n/a = never emitted.}',
         r'\label{tab:llm}', r'\end{table*}']
    (ROOT / 'latex' / 'generated' / 'table_llm.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(T) + '\n')

if (R / 'llm_newtok_calib.json').is_file():
    GC = json.loads((R / 'llm_newtok_calib.json').read_text())
    GW = GC['writing']
    CAL = {c: json.loads((R / 'llm_newtok' / c.rsplit('_', 1)[0] / c.rsplit('_', 1)[1] / 'calib.json').read_text())['arms'] for c in GW}
    def gw(arm, key): return [GW[c][arm][key] for c in GW]
    add('YCalCells', len(GW), str(len(GW)), 'llm_newtok_calib.json (cells)')
    add('YCalBrokenSynth', GC['breaks_in_cells']['synth10_cal'], str(GC['breaks_in_cells']['synth10_cal']), 'llm_newtok_calib.json (cells where calibrated usage still breaks generation)')
    v = [CAL[c]['synth10']['calib_f1_raw'] for c in GW]
    add('YCalSynthCalibFone', v, jrange(v, lambda x: f'{x:.2f}'), 'calib.json (teacher-forced F1 of uncalibrated usage rows on held-out teacher examples)')
    v = [abs(GW[c]['bias']['synth10']) for c in GW]
    add('YCalSynthBias', v, jrange(v, lambda x: f'{x:g}'), 'llm_newtok_calib.json (|b*| of usage rows, logits)')
    big = [c for c in GW if not c.startswith('qwen2.5-1.5b')]
    v = [abs(GW[c]['bias']['def10']) for c in big]
    add('YCalDefBias', v, jrange(v, lambda x: f'{x:g}'), 'llm_newtok_calib.json (|b*| of definition rows, 7B and 8B models)')
    v = [GW[c]['def10_cal']['chrf'] - GW[c]['def10_raw']['chrf'] for c in big]
    add('YCalDefChrfGain', v, jrange(v, lambda x: f'{x:.0f}'), 'llm_newtok_calib.json (chrF gain of calibrated definition rows, 7B and 8B models)')
    for arm, M_ in [('synth10_raw', 'YCalSynthPrecRaw'), ('synth10_cal', 'YCalSynthPrecCal')]:
        add(M_, gw(arm, 'precision'), jrange(gw(arm, 'precision')), f'llm_newtok_calib.json (writing precision, {arm})')
    d = {j: GC['reading'][j]['synth10_cal-synth10_raw'] for j in GC['reading']}
    lo = min(x['ci'][0] for x in d.values()); hi = max(x['ci'][1] for x in d.values())
    add('YCalReadDiffCI', [lo, hi], f"{sgn(100 * lo, f1)} to {sgn(100 * hi, f1)}", 'llm_newtok_calib.json (synth10_cal - synth10_raw judged-correct rate, widest 95% CI over judges, points)')
    for k in ['fixes_writing', 'usage_written_best', 'keeps_reading']:
        add(f'YCalReading{k.replace("_", " ").title().replace(" ", "")}', GC[k], 'holds' if GC[k] else 'fails', 'llm_newtok_calib.json (pre-registered reading)')

if (R / 'llm_newtok_monocal.json').is_file():
    MC_ = json.loads((R / 'llm_newtok_monocal.json').read_text())
    MW = MC_['writing']
    add('YMonoBrokenSynth', MC_['breaks_in_cells']['synth10_mono'], str(MC_['breaks_in_cells']['synth10_mono']), 'llm_newtok_monocal.json (cells where Wikipedia-calibrated usage still breaks generation)')
    v = [abs(MW[c]['bias']['synth10']) for c in MW]
    add('YMonoSynthBias', v, jrange(v, lambda x: f'{x:g}'), 'llm_newtok_monocal.json (|b*| of usage rows, logits)')
    for arm, M_ in [('synth10_raw', 'YMonoSynthPrecRaw'), ('synth10_mono', 'YMonoSynthPrecMono'), ('synth10_raw', 'YMonoSynthFoneRaw'), ('synth10_mono', 'YMonoSynthFoneMono')]:
        key = 'precision' if 'Prec' in M_ else 'f1'
        v = [MW[c][arm][key] for c in MW]
        add(M_, v, jrange(v, lambda x: f'{x:.2f}') if key == 'f1' else jrange(v), f'llm_newtok_monocal.json (writing {key}, {arm})')
    v = [MW[c]['mean']['chrf'] - MW[c]['synth10_mono']['chrf'] for c in MW if MW[c]['synth10_mono']['breaks']]
    add('YMonoBreakChrfDrop', v, jrange(v, lambda x: f'{x:.1f}'), 'llm_newtok_monocal.json (chrF below the mean arm, cells where calibrated usage breaks)')
    d = {j: MC_['reading'][j]['synth10_mono-synth10_raw'] for j in MC_['reading']}
    lo = min(x['ci'][0] for x in d.values()); hi = max(x['ci'][1] for x in d.values())
    add('YMonoReadDiffCI', [lo, hi], f"{sgn(100 * lo, f1)} to {sgn(100 * hi, f1)}", 'llm_newtok_monocal.json (synth10_mono - synth10_raw judged-correct rate, widest 95% CI over judges, points)')
    for k in ['fixes_writing', 'usage_written_best', 'keeps_reading']:
        add(f'YMonoReading{k.replace("_", " ").title().replace(" ", "")}', MC_[k], 'holds' if MC_[k] else 'fails', 'llm_newtok_monocal.json (pre-registered reading)')

if (R / 'cluster_sensitivity.json').is_file():
    CS = json.loads((R / 'cluster_sensitivity.json').read_text())
    shifts, flips = [], 0
    for v in CS.values():
        for k in v['first']:
            a, b = v['first'][k], v['component'][k]
            shifts += [abs(a[0] - b[0]), abs(a[1] - b[1])]
            flips += (a[0] > 0 or a[1] < 0) != (b[0] > 0 or b[1] < 0)
    largest = max(c['component']['largest'] for v in CS.values() for c in v['sizes'].values())
    add('YClusterMaxShift', max(shifts), f'{100 * max(shifts):.0f}', 'cluster_sensitivity.json (largest CI endpoint shift, points, component vs first-character clustering)')
    add('YClusterFlips', flips, str(flips), 'cluster_sensitivity.json (CIs whose exclusion of zero changes)')
    pil = CS['info|pilot|qwen']['sizes'].values()
    multi = sum(c['multi'] for c in pil) / sum(c['sentences'] for c in pil)
    add('YMultiCharShare', multi, pct(multi), 'cluster_sensitivity.json (judged pilot sentences with more than one held-out character)')
    add('YClusterLargest', largest, comma(largest), 'cluster_sensitivity.json (largest connected component, sentences, any cell)')

if (R / 'reviewer_writing.json').is_file():
    WR = json.loads((R / 'reviewer_writing.json').read_text())['cells']
    fams = ['radical', 'pred_struct', 'pred_glyph', 'pinyin', 'gloss', 'gloss_mapped', 'prior']
    broken = [f for f in fams if all(WR[c][f]['low_precision'] or WR[c][f]['chrf_drop'] for c in WR)]
    silent = [f for f in fams if all(WR[c][f]['emissions'] == 0 for c in WR)]
    add('YFamiliesTested', len(fams), str(len(fams)), 'reviewer_writing.json')
    add('YFamiliesBroken', len(broken), str(len(broken)), 'reviewer_writing.json (break generation in every cell)')
    add('YWritingCells', len(WR), str(len(WR)), 'reviewer_writing.json')
    worst = max(WR[c][f]['precision'] for c in WR for f in broken)
    add('YBrokenMaxPrecision', worst, pct(worst, 1), 'reviewer_writing.json (highest precision of any broken family in any cell)')
    em = [WR[c][f]['emissions'] for c in WR for f in broken]
    add('YBrokenMinEmissions', min(em), comma(min(em)), 'reviewer_writing.json'); add('YBrokenMaxEmissions', max(em), comma(max(em)), 'reviewer_writing.json')
    add('YSilentFamilies', len(silent), str(len(silent)), 'reviewer_writing.json (families with zero emissions in every cell)')
    for macro, sys_, met in [('YWriteSynthRecall', 'synth', 'recall'), ('YWriteSynthPrecision', 'synth', 'precision'),
                             ('YWriteRealRecall', 'few50', 'recall'), ('YWriteRealPrecision', 'few50', 'precision')]:
        vals = [WR[c][sys_][met] for c in WR]
        add(macro, vals, jrange(vals), f'reviewer_writing.json ({sys_} {met}, range over {len(WR)} cells)')
    sh = [(WR[c]['synth']['recall'] - WR[c]['mean']['recall']) / (WR[c]['few50']['recall'] - WR[c]['mean']['recall']) for c in WR]
    add('YWriteRecovered', sh, jrange(sh), 'reviewer_writing.json (synth recall / few50 recall, range over cells)')


if (R / 'writing_trained.json').is_file():
    WT = json.loads((R / 'writing_trained.json').read_text())
    C_ = WT['cells']
    add('YTrBreaks', sum(WT['breaks_in_cells'].values()), str(sum(WT['breaks_in_cells'].values())), 'writing_trained.json (arm-cells breaking generation)')
    add('YTrArmCells', len(C_) * len(WT['breaks_in_cells']), str(len(C_) * len(WT['breaks_in_cells'])), 'writing_trained.json (arm-cells)')
    for macro, arms in [('YTrDefRecall', ['def10']), ('YTrDefsentRecall', ['defsent10', 'defsentnp10']), ('YTrUsageRecall', ['synth10', 'nodict10', 'gsynth10'])]:
        v = [C_[c][a]['recall'] for c in C_ for a in arms]
        add(macro, v, jrange(v), f'writing_trained.json ({"/".join(arms)} recall, range over cells)')
    v = [C_[c][a]['precision'] for c in C_ for a in WT['breaks_in_cells'] if C_[c][a]['precision'] is not None]
    add('YTrMinPrecision', min(v), pct(min(v)), 'writing_trained.json (lowest precision of any trained arm-cell)')
    v = [C_[c]['def10']['emissions'] for c in C_]
    add('YTrDefEmissions', v, f'{min(v)}--{max(v)}', 'writing_trained.json (def10 emissions per cell)')
    add('YTrReadingHolds', WT['reading_holds'], 'holds' if WT['reading_holds'] else 'fails', 'writing_trained.json (pre-registered reading)')

# ── Framing Y: teacher data, pilot/confirmation, CIs, contamination, full writing fix, Cantonese, breadth ──
J2 = {'qwen': 'Q', 'gemma': 'G'}
if (R / 'llm_teacher_stats.json').is_file():
    TS = json.loads((R / 'llm_teacher_stats.json').read_text())
    add('YTeachChars', TS['chars'], comma(TS['chars']), 'llm_teacher_stats.json')
    add('YTeachKept', TS['kept_pairs'], comma(TS['kept_pairs']), 'llm_teacher_stats.json')
    add('YTeachParsed', TS['parsed_pairs'], comma(TS['parsed_pairs']), 'llm_teacher_stats.json')
    add('YTeachNoCharShare', TS['drops']['no_char'] / TS['parsed_pairs'], pct(TS['drops']['no_char'] / TS['parsed_pairs']), 'llm_teacher_stats.json (pairs dropped: character missing)')
    add('YTeachRequested', TS['n_requested'], str(TS['n_requested']), 'llm_teacher_stats.json')
    add('YTeachFullChars', TS['chars_with_n_kept'], comma(TS['chars_with_n_kept']), 'llm_teacher_stats.json (characters with all requested pairs kept)')
    add('YLeakN', TS['leak_ngram'], str(TS['leak_ngram']), 'llm_teacher_stats.json (leak-guard n-gram length)')
for run, fname in [('Pilot', 'pilot_decision.json'), ('Conf', 'confirmation_decision.json')]:
    if (R / fname).is_file():
        DEC = json.loads((R / fname).read_text())
        for j, J in J2.items():
            for v, V in [('synth10_prior', 'SynthTen'), ('synth20_prior', 'SynthTwenty'), ('gm_full_ctx_py', 'Prior')]:
                if v in DEC['pooled'][j]:
                    x_ = DEC['pooled'][j][v]
                    # 0.7999 must not print as the 80% bar it missed (panel 4 W6b): two decimals when rounding would reach a bar
                    add(f'Y{run}{V}{J}', x_, pct(x_, 2) if pct(x_) != pct(x_, 2).replace('.00', '') and round(100 * x_) % 10 == 0 else pct(x_), f'{fname} (pooled {v}, {j})')
        add(f'Y{run}Verdict', DEC['verdict'], DEC['verdict'], fname)
        add(f'Y{run}Primary', DEC['primary'], {'synth10_prior': 'ten', 'synth20_prior': 'twenty'}[DEC['primary']], fname)
        beats = {j: sum(c[f"rate_{DEC['primary']}"] > c['rate_gm_full_ctx_py'] for k, c in DEC['cells'].items() if k.startswith(j + '|')) for j in J2}
        add(f'Y{run}BeatsPrior', beats, str(min(beats.values())), f'{fname} (cells where the primary beats the prior, min over judges)')
        add(f'Y{run}Cells', DEC['n_cells'], str(DEC['n_cells']), fname)
# pre-registered bars (src/pilot_decision.py, notes/prereg_llm_teacher.md); design constants, recorded for traceability
add('YBarQ', 0.80, pct(0.80), 'pilot_decision.py GO bar (Qwen judge)'); add('YBarG', 0.70, pct(0.70), 'pilot_decision.py GO bar (Gemma judge)')
if (R / 'recovered_ci.json').is_file():
    RC = json.loads((R / 'recovered_ci.json').read_text())
    for j, J_ in [('qwen', 'Q'), ('gemma', 'G')]:
        mr = RC[f'confirmation|{j}'].get('mean_rates', {})
        for s_, S_ in [('mean', 'Mean'), ('full50', 'Full'), ('synth10_prior', 'Ten'), ('gm_full_ctx_py', 'Prior')]:
            if s_ in mr:
                add(f'YAbsConf{S_}{J_}', mr[s_], pct(mr[s_]), f'recovered_ci.json (confirmation, {j}, judged-correct rate of {s_}, mean over 4 cells)')
        if 'mean' in mr and 'full50' in mr:  # the +-3-point equivalence margin as a share of the reference gain
            g_ = 100 * (mr['full50'] - mr['mean'])
            add(f'YAbsConfGain{J_}', g_, f'{g_:.0f}', f'recovered_ci.json (confirmation, {j}, full50 - mean judged-correct rate, points)')
            add(f'YMarginRefShare{J_}', SSOT['SBMargin']['raw'] / g_, pct(SSOT['SBMargin']['raw'] / g_), f'SBMargin / YAbsConfGain{J_}')
    for run, RR in [('confirmation', 'Conf'), ('all8', 'All')]:
        for j, J in J2.items():
            for v, V in [('synth10_prior', 'SynthTen'), ('gm_full_ctx_py', 'Prior')]:
                lo, hi = RC[f'{run}|{j}']['pooled_ci'][v]
                add(f'Y{RR}CI{V}{J}', [lo, hi], f'{pct(lo)}--{pct(hi)}', f'recovered_ci.json ({run}, {j}, {v}, character-clustered 95% CI)')
_dp = {}
for _l in open(ROOT / 'data' / 'definition_pairs.jsonl', encoding='utf-8'):
    _p = json.loads(_l)
    if _p['rank'] < 10:
        _dp.setdefault(_p['char'], set()).add(_p['en'])
_ns = [len(v) for v in _dp.values()]
add('YDefSensesMedian', float(np.median(_ns)), f'{np.median(_ns):g}', 'data/definition_pairs.jsonl (distinct senses among the ten def10 pairs, median over characters)')
add('YDefOneSense', sum(n == 1 for n in _ns) / len(_ns), pct(sum(n == 1 for n in _ns) / len(_ns)), 'data/definition_pairs.jsonl (share of characters whose ten pairs repeat one sense)')
if (R / 'contamination_check.json').is_file():
    CC = json.loads((R / 'contamination_check.json').read_text())
    s = CC['similarity']
    add('YContamSents', s['sentences'], comma(s['sentences']), 'contamination_check.json')
    nd = round(s['near_duplicate_share'] * s['sentences'])
    add('YContamNearDup', nd, str(nd), 'contamination_check.json (near-duplicate sentences)')
    add('YContamLcsMax', s['lcs_percentiles']['100'], f"{s['lcs_percentiles']['100']:.0f}", 'contamination_check.json (max longest common substring, characters)')
    add('YContamLcsMed', s['lcs_percentiles']['50'], f"{s['lcs_percentiles']['50']:.0f}", 'contamination_check.json')
    add('YContamChrfMax', s['chrf_percentiles']['100'], f"{s['chrf_percentiles']['100']:.0f}", 'contamination_check.json')
    add('YContamLcsMin', CC['thresholds']['lcs_min'], str(CC['thresholds']['lcs_min']), 'contamination_check.json (threshold)')
    add('YContamChrfMin', CC['thresholds']['chrf_min'], f"{CC['thresholds']['chrf_min']:.0f}", 'contamination_check.json (threshold)')
    if CC.get('other_teachers'):
        OT = CC['other_teachers']
        nd = sum(v['near_duplicates'] for v in OT.values())
        add('YContamOtherFiles', len(OT), str(len(OT)), 'contamination_check.json other_teachers (files checked)')
        add('YContamOtherNearDup', nd, str(nd), 'contamination_check.json other_teachers (near-duplicate sentences, summed over files)')
        add('YContamOtherSents', max(v['sentences'] for v in OT.values()), comma(max(v['sentences'] for v in OT.values())), 'contamination_check.json other_teachers')
    sh = max(abs(CC['pooled'][f'{j}|all'][v] - CC['pooled'][f'{j}|clean'][v]) for j in J2 for v in ('synth10_prior', 'synth20_prior', 'gm_full_ctx_py'))
    add('YContamMaxShift', sh, f'{100 * sh:.1f}', 'contamination_check.json (max change in pooled share when near-duplicates are dropped, points)')
    for j, J in J2.items():
        for v, V in [('synth10_prior', 'SynthTen'), ('synth20_prior', 'SynthTwenty'), ('gm_full_ctx_py', 'Prior')]:
            add(f'YAll{V}{J}', CC['pooled'][f'{j}|all'][v], pct(CC['pooled'][f'{j}|all'][v]), f'contamination_check.json (all 8 cells pooled, {v}, {j}; descriptive)')
if (R / 'into_zh_summary.json').is_file():
    IZ = json.loads((R / 'into_zh_summary.json').read_text())
    for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
        a = IZ[m]['all_affected']
        add(f'YIzN{M}', a['n'], comma(a['n']), 'into_zh_summary.json')
        add(f'YIzFullRecall{M}', a['full']['recall'], pct(a['full']['recall']), 'into_zh_summary.json (all affected, full fix)')
        add(f'YIzFullPrecision{M}', a['full']['precision'], pct(a['full']['precision']), 'into_zh_summary.json')
        add(f'YIzUntouchedChrf{M}', a['untouched']['chrf'], f1(a['untouched']['chrf']), 'into_zh_summary.json'); add(f'YIzFullChrf{M}', a['full']['chrf'], f1(a['full']['chrf']), 'into_zh_summary.json')
        add(f'YIzRefOcc{M}', a['full']['ref_occurrences'], comma(a['full']['ref_occurrences']), 'into_zh_summary.json')
CANT = R / 'cantonese'
if (CANT / 'teacher_stats.json').is_file():
    CT = json.loads((CANT / 'teacher_stats.json').read_text())
    add('YYueZeroChars', CT['chars'], str(CT['chars']), 'cantonese/teacher_stats.json')
    add('YYueTeachChars', CT['chars_with_pairs'], str(CT['chars_with_pairs']), 'cantonese/teacher_stats.json')
    add('YYueRegister', CT['cantonese_register_share'], pct(CT['cantonese_register_share']), 'cantonese/teacher_stats.json')
    for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
        for jf, J in [('judge.json', 'Q'), ('judge_gemma-2-27b-it.json', 'G')]:
            if (CANT / m / jf).is_file():
                CJ = json.loads((CANT / m / jf).read_text())
                if m == 'nllb-3.3B' and J == 'G':
                    add('YYueN', CJ['n'], str(CJ['n']), f'cantonese/{m}/{jf}')
                for k, K in [('mean', 'Mean'), ('prior', 'Prior'), ('teacher', 'Teacher')]:
                    add(f'YYue{M}{J}{K}', CJ['rates'][k], pct(CJ['rates'][k]), f'cantonese/{m}/{jf}')
                for k, K in [('prior-mean', 'PriorDelta'), ('teacher-mean', 'TeacherDelta')]:
                    tt = CJ['tests'][k]
                    add(f'YYue{M}{J}{K}', tt['diff'], sgn(100 * tt['diff'], lambda x: f'{x:.0f}'), f'cantonese/{m}/{jf}')
                    add(f'YYue{M}{J}{K}P', tt['p'], pval(tt['p']), f'cantonese/{m}/{jf}')
if (R / 'unk_audit.json').is_file():
    UA = json.loads((R / 'unk_audit.json').read_text())['nllb-200']
    add('YAuditSupported', UA['n_supported'], str(UA['n_supported']), 'unk_audit.json')
    add('YAuditFivePct', UA['supported_letters_ge_5pct'], str(UA['supported_letters_ge_5pct']), 'unk_audit.json (supported varieties with >= 5% of sentences containing an unreadable letter)')
    w = {x['lang']: x for x in UA['supported_worst']}
    for lang, L in [('yue_Hant', 'Yue'), ('cmn_Hant', 'CmnHant'), ('cmn_Hans', 'CmnHans')]:
        add(f'YAudit{L}', w[lang]['letter_affected_share'], pct(w[lang]['letter_affected_share']), f'unk_audit.json ({lang})')
    chinese = sum(1 for x in UA['supported_worst'][:UA['supported_letters_ge_5pct']] if x['lang'] in ('yue_Hant', 'cmn_Hant', 'cmn_Hans'))
    add('YAuditFivePctChinese', chinese, str(chinese), 'unk_audit.json (of those, Chinese varieties)')


# ── Framing Y tables ──
if all((R / f).is_file() for f in ['pilot_decision.json', 'confirmation_decision.json', 'contamination_check.json', 'recovered_ci.json']):
    P_, C_ = [json.loads((R / f).read_text())['pooled'] for f in ['pilot_decision.json', 'confirmation_decision.json']]
    A_ = json.loads((R / 'contamination_check.json').read_text())['pooled']
    RC_ = json.loads((R / 'recovered_ci.json').read_text())
    rows = []
    for v, name in [('gm_full_ctx_py', 'Dictionary prior (no examples)'), ('synth10_prior', '10 LLM examples'), ('synth20_prior', '20 LLM examples')]:
        cells = [pct(P_[j][v]) for j in J2] + [pct(C_[j][v]) for j in J2] + [pct(A_[f'{j}|all'][v]) for j in J2]
        ci_ = [f"{pct(RC_[f'all8|{j}']['pooled_ci'][v][0])}--{pct(RC_[f'all8|{j}']['pooled_ci'][v][1])}" if v in RC_[f'all8|{j}']['pooled_ci'] else '--' for j in J2]
        rows.append(f'{name} & ' + ' & '.join(cells) + ' & ' + ' & '.join(ci_) + r' \\')
    if (R / 'seeds.json').is_file():  # seed-averaged confirmation rows (panel 4 W6a)
        SDc_ = {j: json.loads((R / 'seeds.json').read_text())['judges'][j]['confirmation'] for j in J2}
        rows.append(r'\midrule')
        rows.append(r'\multicolumn{9}{l}{\emph{Mean over three training seeds (confirmation; CI for a single training run)}} \\')
        for v, name in [('gm_full_ctx_py', 'Dictionary prior (no examples)'), ('synth10_prior', '10 LLM examples'), ('synth20_prior', '20 LLM examples')]:
            pp_ = [pct(SDc_[j][f'share_{v}']['point']) for j in J2]
            cc_ = [f"{pct(SDc_[j][f'share_{v}']['ci'][0])}--{pct(SDc_[j][f'share_{v}']['ci'][1])}" for j in J2]
            rows.append(f'{name} & -- & -- & ' + ' & '.join(pp_) + ' & -- & -- & ' + ' & '.join(cc_) + r' \\')
    T = [r'\begin{table*}[t]', r'\centering\small\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lcccccccc}', r'\toprule',
         r' & \multicolumn{2}{c}{Pilot ($s_2,s_3$)} & \multicolumn{2}{c}{Confirmation ($s_4,s_5$)} & \multicolumn{2}{c}{All 8 cells} & \multicolumn{2}{c}{95\% CI} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}', r'Start + training & Qwen & Gemma & Qwen & Gemma & Qwen & Gemma & Qwen & Gemma \\', r'\midrule',
         *rows, r'\bottomrule', r'\end{tabular}',
         r'\caption{Characters with no parallel data: share of the gain from training on every real pair that each condition recovers, pooled over NLLB-600M and NLLB-3.3B and two held-out splits per run, under each judge. Example rows start from the dictionary prior and train on LLM-written example pairs. CIs resample characters. The all-8 pooling was not pre-registered and is descriptive; its CIs are in the upper rows, and the lower rows give the confirmation CIs over seeds and characters.}',
         r'\label{tab:usage}', r'\end{table*}']
    (ROOT / 'latex' / 'generated' / 'table_usage.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(T) + '\n')

if (R / 'coverage_matched.json').is_file():
    CM_ = json.loads((R / 'coverage_matched.json').read_text())
    rows = []
    for v, name in [('gm_full_ctx_py', r'Dictionary prior (initialized, no training)'), ('def10_mean', r'Definitions: 10 pairs (character $\to$ sense)'),
                    ('synth10_mean', r'10 LLM examples, dictionary in prompt'), ('nodict10_mean', r'10 LLM examples, no dictionary')]:
        cells = []
        for sub in ['all', 'matched']:
            for j in J2:
                x = CM_[j][sub]['shares'][v]
                cells.append(f"{pct(x['point'])} {{\\scriptsize({pct(x['ci'][0])}--{pct(x['ci'][1])})}}")
        rows.append(f'{name} & ' + ' & '.join(cells) + r' \\')
    if (R / 'followup_abc.json').is_file():
        FU_ = json.loads((R / 'followup_abc.json').read_text())['judges']
        rows.append(r'\midrule')
        for v, name in [('defsent10_mean', r'Definitional sentences: 10 LLM pairs$^{\dagger}$'), ('gsynth10_mean', r'10 LLM examples, Gemma-4 teacher$^{\dagger}$')]:
            cells = [f"{pct(FU_[j]['point'][v])} {{\\scriptsize({pct(FU_[j]['ci'][v][0])}--{pct(FU_[j]['ci'][v][1])})}}" for j in J2]
            rows.append(f'{name} & ' + ' & '.join(cells) + r' & -- & -- \\')
            if v == 'gsynth10_mean' and (R / 'followup_focus.json').is_file():
                F_ = json.loads((R / 'followup_focus.json').read_text())['judges']
                cells = [f"{pct(F_[j]['point']['focus_bert'])} {{\\scriptsize({pct(F_[j]['ci']['focus_bert'][0])}--{pct(F_[j]['ci']['focus_bert'][1])})}}" for j in J2]
                rows.append(r'FOCUS-style monolingual prior$^{\dagger}$ & ' + ' & '.join(cells) + r' & -- & -- \\')
            if v == 'defsent10_mean' and (R / 'followup_a2.json').is_file():
                A2_ = json.loads((R / 'followup_a2.json').read_text())['judges']
                cells = [f"{pct(A2_[j]['point']['defsentnp10_mean'])} {{\\scriptsize({pct(A2_[j]['ci']['defsentnp10_mean'][0])}--{pct(A2_[j]['ci']['defsentnp10_mean'][1])})}}" for j in J2]
                rows.append(r'\quad the same, pinyin forbidden$^{\dagger}$ & ' + ' & '.join(cells) + r' & -- & -- \\')
    T = [r'\begin{table*}[t]', r'\centering\small\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lcccc}', r'\toprule',
         r' & \multicolumn{2}{c}{All sentences} & \multicolumn{2}{c}{Coverage-matched} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
         r'Information, training path & Qwen & Gemma & Qwen & Gemma \\', r'\midrule', *rows, r'\bottomrule', r'\end{tabular}',
         r'\caption{Matching information and mechanism (pre-registered; pilot splits, both models). Recovered share of the full-data gain, with character-clustered 95\% CIs. The three trained conditions start from the mean embedding and train on ten pairs per held-out character. Coverage-matched: sentences whose held-out characters have pairs in all three conditions (descriptive, added after the results). $^{\dagger}$Follow-up conditions, pre-registered separately and judged in a separate run of the same judges; their coverage-matched values are in the text.}',
         r'\label{tab:info}', r'\end{table*}']
    (ROOT / 'latex' / 'generated' / 'table_info.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(T) + '\n')

if (R / 'reviewer_writing.json').is_file():
    WR_ = json.loads((R / 'reviewer_writing.json').read_text())['cells']
    cs = list(WR_)
    rows, groups = [], [('Mean', [('mean', 'mean (no information)')]),
                         ('Form', [('radical', 'radical prior'), ('pred_struct', 'components'), ('pred_glyph', 'glyph')]),
                         ('Sound', [('pinyin', 'pinyin')]),
                         ('Definition', [('gloss', 'gloss (raw)'), ('gloss_mapped', 'gloss (mapped)'), ('prior', 'dictionary prior')]),
                         ('Use', [('synth', '20 LLM examples, prior start')]), ('Real data', [('few50', 'every real pair')])]
    for g, items in groups:
        for k, (s, name) in enumerate(items):
            rec = cell_range([WR_[c][s]['recall'] for c in cs], pct, bracket=True)
            pre = cell_range([WR_[c][s]['precision'] for c in cs], lambda x: pct(x, 2) if x < 0.01 else (pct(x, 1) if x < 0.1 else pct(x)), bracket=True)
            em = cell_range([WR_[c][s]['emissions'] for c in cs], thin, bracket=True)
            dch = cell_range([WR_[c][s]['chrf'] - WR_[c]['mean']['chrf'] for c in cs], lambda x: sgn(x, f1), bracket=True)
            rows.append(f"{g if k == 0 else ''} & {name} & {rec} & {pre} & {em} & {dch} \\\\")
        rows.append(r'\addlinespace[2pt]')
    if (R / 'writing_trained.json').is_file():
        WT_ = json.loads((R / 'writing_trained.json').read_text())['cells']
        rows[-1] = r'\midrule'
        rows.append(r'\multicolumn{6}{l}{\emph{Trained into Chinese from the mean row on ten pairs per character (follow-up, pre-registered)}} \\')
        for g, s_, name in [('Definition', 'def10', 'dictionary senses'), ('', 'defsent10', 'definitional sentences'),
                            ('', 'defsentnp10', 'the same, pinyin forbidden'), ('Use', 'synth10', 'LLM examples'),
                            ('', 'nodict10', 'the same, no dictionary'), ('', 'gsynth10', 'Gemma-4 examples')]:
            rec = cell_range([WT_[c][s_]['recall'] for c in WT_], pct, bracket=True)
            pre = cell_range([WT_[c][s_]['precision'] for c in WT_], pct, bracket=True)
            em = cell_range([WT_[c][s_]['emissions'] for c in WT_], thin, bracket=True)
            dch = cell_range([-WT_[c][s_]['chrf_drop'] for c in WT_], lambda x: sgn(x, f1), bracket=True)
            rows.append(f"{g} & {name} & {rec} & {pre} & {em} & {dch} \\\\")
        rows.append(r'\addlinespace[2pt]')
    T = [r'\begin{table*}[t]', r'\centering\small', r'\begin{tabular}{llcccc}', r'\toprule',
         r'Family & Row & Recall & Precision & Emissions & $\Delta$chrF vs.\ mean \\', r'\midrule', *rows[:-1], r'\bottomrule', r'\end{tabular}',
         r'\caption{Writing characters with no parallel data (English$\to$Chinese, pre-registered). Recall and precision of the held-out characters in the output, number of held-out characters emitted, and chrF change against the mean row; ranges [min, max] over NLLB-600M and NLLB-3.3B on two held-out splits. In the upper block every row except the examples and real data is swapped into the same trained model; in the lower block every row is trained, and $\Delta$chrF is against the mean row of the same model and split.}',
         r'\label{tab:writing}', r'\end{table*}']
    (ROOT / 'latex' / 'generated' / 'table_writing.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(T) + '\n')


# ── Framing Y: held-out character coverage of each information arm (pilot splits, both models) ──
ARM_SRC = {'Synth': 'llm_teacher_pairs.jsonl', 'Nodict': 'llm_teacher_nodict_pairs.jsonl', 'Def': 'definition_pairs.jsonl'}
if all((ROOT / 'data' / f).is_file() for f in ARM_SRC.values()):
    for A, f in ARM_SRC.items():
        have = {json.loads(l)['char'] for l in open(ROOT / 'data' / f, encoding='utf-8') if json.loads(l)['rank'] < 10}
        cov, size = [], set()
        for m in ['nllb-600M', 'nllb-3.3B']:
            for sp in ['_s1', '_s2']:
                H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
                cov.append(len(H & have)); size.add(len(H))
        add(f'YCov{A}', cov, cell_range(cov, str), f'data/{f} (held-out characters with >= 1 pair of rank < 10, range over 4 cells)')
    add('YHeldPerSplit', sorted(size), cell_range(list(size), str), 'data/zs_heldout_chars_*_s{1,2}.json')
if (R / 'llm_teacher_nodict_stats.json').is_file():
    TN = json.loads((R / 'llm_teacher_nodict_stats.json').read_text())
    add('YNodictChars', TN['chars'], comma(TN['chars']), 'llm_teacher_nodict_stats.json')

# ── write ────────────────────────────────────────────────────────────────────
json.dump(SSOT, open(R / 'ssot.json', 'w'), indent=1, ensure_ascii=False)
(ROOT / 'latex' / 'generated' / 'macros.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py — do not edit\n' + '\n'.join(MACROS) + '\n')
print(f'{len(MACROS)} macros written')
