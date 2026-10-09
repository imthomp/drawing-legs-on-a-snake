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
      'lora_pinyin_shuf': 'LoraPyShuf', 'lora_mean_pinyin': 'LoraMeanPy'}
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
                            ('lora_pinyin_str', 'unk'), ('lora_pinyin_shuf', 'unk'), ('lora_mean_pinyin', 'unk')]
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
          (r'\textit{$\Delta$COMET on affected held-out sentences, vs.\ untouched}', lambda M, C: f'V{M}Held{C}', T1R[1:], True, False),
          (r'\textit{$\Delta$MetricX-24 error reduction on the same sentences, vs.\ untouched (positive = fewer errors)}',
           lambda M, C: f'W{M}{C}', T1R[1:], True, False)]
for title, nm, rows, sig, bold in blocks:  # bold only where the block is a ranking (name recovery)
    t1 += [r'\midrule', r'\multicolumn{5}{l}{' + title + r'} \\']
    bests = {M: best_set([nm(M, C) for _, C in rows]) if bold else set() for M, _ in T1M}
    for lab, C in rows:
        t1.append(lab + ' & ' + ' & '.join(cell(nm(M, C), nm(M, C) in bests[M], sig) for M, _ in T1M) + r' \\')
t1 += [r'\bottomrule', r'\end{tabular}',
       r'\caption{The coverage fix on held-out WMT20/21 + FLORES+ sentences that contain a character the model maps to \texttt{<unk>} ('
       + ', '.join(f'\\V{M}HeldN' for M, _ in T1M) + r'{} sentences, in column order). '
       r'Unknown chars $\to$ radicals: each \texttt{<unk>}-mapped character is replaced by its components, at inference only \citep{saunders-etal-2020-inference} or also in LoRA training on the mined data. '
       r'Name recovery counts reference words that romanize the unknown character and are reproduced exactly (\NRNllbBigTargets{} targets for NLLB). '
       r'MetricX-24 is an error score (lower is better), so its differences are negated: untouched minus system. Bold: best name recovery per model. Differences are computed before rounding. '
       r'$^{*}$paired bootstrap, Holm-corrected within each metric, $p<\AlphaLevel$.}', r'\label{tab:unk}', r'\end{table*}']
(ROOT / 'latex' / 'table_unk.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(t1) + '\n')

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
(ROOT / 'latex' / 'table_decomp.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py\n' + '\n'.join(t2) + '\n')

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
APP.append('\n'.join(jt))
APP.append(r'\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{figures/v2_erasure.pdf}\caption{Newstest COMET when one encoder hidden state is projected onto the nullspace of a probe fit at that state: radical probe, probe fit to shuffled radical labels, or a random subspace of equal rank.}\label{fig:erasure}\end{figure*}')
zrows = [r'\begin{table}[h]', r'\centering\small', r'\begin{tabular}{lrrr}', r'\toprule',
         'Training pairs & ' + ' & '.join(comma(n) for n in sorted(zj.train_size.unique())) + r' \\', r'\midrule',
         'Raw characters (COMET) & ' + ' & '.join(f'\\ZJ{SIZE[n]}Base' for n in sorted(zj.train_size.unique())) + r' \\']
for rep, nm in [('morphemes', 'Morphemes'), ('sentencepiece', 'SentencePiece'), ('radicals', 'Radicals')]:
    zrows.append(nm + ' & ' + ' & '.join(f'\\ZJ{SIZE[n]}{REP[rep]}\\ZJ{SIZE[n]}{REP[rep]}Sig' for n in sorted(zj.train_size.unique())) + r' \\')
zrows += [r'\bottomrule', r'\end{tabular}', r'\caption{Zh$\to$Ja, NLLB-600M on FLORES+ (mean of \NSeeds{} seeds; $^{*}$ Holm $p<\AlphaLevel$). The opus-mt Zh$\to$Ja checkpoint was excluded: its released tokenizer lacks the source vocabulary and maps a large share of Chinese input to \texttt{<unk>}.}', r'\label{tab:zhja}', r'\end{table}']
APP.append('\n'.join(zrows))
prow = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{llrrrrrrrrrrr}', r'\toprule',
        r'& & \multicolumn{5}{c}{all characters} & \multicolumn{3}{c}{known characters} & \multicolumn{3}{c}{transfer (known)} \\',
        r'\cmidrule(lr){3-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}',
        r'Enc. & Set & $n$ & \texttt{[UNK]} & acc & maj & shuf. & acc & maj & shuf. & acc & maj & shuf. \\', r'\midrule']
for _, r in cs.iterrows():
    k = f'\\CS{MODEL[r.model]}{PART[r.partition]}'
    tr = f'{k}TrAcc & {k}TrMaj & {k}TrScr' if r.partition != 'Chinese' else '-- & -- & --'
    prow.append(f'{r.model} & {r.partition} & {k}N & {k}Unk & {k}Acc & {k}Maj & {k}Scr & {k}KnownAcc & {k}KnownMaj & {k}KnownScr & {tr} \\\\')
prow += [r'\bottomrule', r'\end{tabular}', r'\caption{Kangxi radical probes (logistic regression, 5-fold CV) on mBERT and XLM-R-large, with majority and shuffled-label baselines. Transfer: probe trained on the Chinese set, tested on known characters of each set. -all: all Japanese/Korean characters in the frequency list; -excl: only those not in the Chinese set (disjoint). \texttt{[UNK]}: share of characters the encoder maps to \texttt{[UNK]}.}', r'\label{tab:probefull}', r'\end{table*}']
APP.append('\n'.join(prow))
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
       r'Seeds & \SeedList \\', r'Test / validation / pool & \NTestSents{} / \NValSents{} / \NPoolSents \\',
       r'\bottomrule', r'\end{tabular}', r'\caption{Fine-tuning and evaluation settings.}', r'\label{tab:hyper}', r'\end{table}']
APP.append('\n'.join(hyp))
W_ = r'>{\raggedright\arraybackslash}p{0.52\columnwidth}'
stat = [r'\begin{table}[h]', r'\centering\small', r'\begin{tabular}{l' + W_ + '}', r'\toprule',
        r'Bootstrap resamples & \NBoot \\', r'\midrule',
        r'$p$-values (coverage) & two-sided, from the bootstrap standard error (normal approximation), so not floored at the bootstrap resolution \\', r'\midrule',
        r'$p$-values (other) & percentile bootstrap \\', r'\midrule',
        r'Holm family 1 & the \NComparisons{} decomposition-grid comparisons \\',
        r'Holm family 2 & zero-shot comparisons, within each model \\',
        r'Holm family 3 & coverage-fix contrasts, all models; COMET, MetricX-24, and name recovery separately \\',
        r'Holm family 4 & erasure tests across positions, within each model \\', r'\midrule',
        r'Probe test split & \CEProbeNTest{} held-out characters; lowest Wilson \CILevel\% lower bound \CEProbeCILoMin \\',
        r'\bottomrule', r'\end{tabular}', r'\caption{Statistical testing.}', r'\label{tab:stats}', r'\end{table}']
APP.append('\n'.join(stat))
jsrc = (ROOT / 'src' / 'llm_eval_v2.py').read_text()
sys_prompt = re.search(r'JUDGE_SYSTEM = """(.*?)"""', jsrc, re.S).group(1)
tmpl = re.search(r'JUDGE_TEMPLATE = """(.*?)"""', jsrc, re.S).group(1)
import textwrap
sys_prompt = '\n'.join(textwrap.fill(l, 40, subsequent_indent='  ') if l else '' for l in sys_prompt.split('\n'))
APP.append(r'\paragraph{Judge prompt.} System prompt and user template, verbatim from \texttt{src/llm\_eval\_v2.py}; greedy decoding; the baseline is shown as A or B at random (seeded).' + '\n' +
           r'\begin{footnotesize}\begin{verbatim}' + '\n' + sys_prompt + '\n\n' + tmpl + '\n' + r'\end{verbatim}\end{footnotesize}')
(ROOT / 'latex' / 'appendix_tables.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py — do not edit\n' + '\n\n'.join(APP) + '\n')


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
        add(f'ID{M}{I}CosMean', r.cos_to_mean_median.iloc[0], f2(r.cos_to_mean_median.iloc[0]), 'init_distance.csv')
        add(f'ID{M}{I}Pairwise', r.pairwise_cos_mean.iloc[0], f2(r.pairwise_cos_mean.iloc[0]), 'init_distance.csv')

# Table 1 (remedies): rows x (NLLB-3.3B, NLLB-600M) x (names, content words, dCOMET vs untouched)
REM = [('untouched', 'Unk'), ('LoRA alone', 'LoraUnk'), ('pinyin input', 'SelPinyin'), ('pinyin input + LoRA', 'LoraSelPinyin'),
       ('decomposed input + LoRA', 'LoraSelRad'), ('component emb.\ + LoRA', 'LoraCompEmb'), ('new embeddings (frozen)', 'Emb'),
       ('new embeddings + LoRA', 'LoraEmb')]
def remedy_table(models, label, caption, star_ok=True):
    L = [r'\begin{table*}[t]', r'\centering\small', r'\setlength{\tabcolsep}{6pt}', r'\begin{tabular}{l' + 'rrr' * len(models) + '}', r'\toprule',
         '& ' + ' & '.join(r'\multicolumn{3}{c}{' + n + '}' for _, n in models) + r' \\',
         ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 3 * k, 4 + 3 * k) for k in range(len(models))),
         '& ' + ' & '.join(['names', 'words', r'$\Delta$COMET'] * len(models)) + r' \\', r'\midrule']
    for lab, C in REM:
        cells = []
        for M, _ in models:
            v = f'V{M}Held{C}'
            cells += [f'\\NR{M}{C}', f'\\CW{M}{C}', ('0' if C == 'Unk' else f'\\{v}\\{v}Sig' if v in SSOT else '--')]
        L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\midrule', r'\textit{Qwen2.5-7B (no gap), zero-shot} & \NRNllbBigQwen & \CWNllbBigQwen & \VNllbBigHeldQwen\VNllbBigHeldQwenSig' + (' & & & ' if len(models) > 1 else '') + r' \\'] if models[0][0] == 'NllbBig' else [r'\midrule']
    L += [r'\bottomrule', r'\end{tabular}', r'\caption{' + caption + '}', r'\label{' + label + '}', r'\end{table*}']
    return '\n'.join(x for x in L if x)
cap1 = (r'Remedies for out-of-vocabulary characters on held-out sentences that contain one. Names: name targets recovered '
        r'(\NRNllbBigTargets{} for NLLB). Words: content-word targets translated (\CWNllbBigN{} for NLLB). $\Delta$COMET vs.\ the '
        r'untouched model ($^{*}$paired bootstrap, Holm). LoRA rows are trained on the same mined pairs.')
(ROOT / 'latex' / 'table_remedies.tex').write_text('% AUTO-GENERATED\n' + remedy_table([('NllbBig', 'NLLB-3.3B'), ('Nllb', 'NLLB-600M')], 'tab:remedies', cap1) + '\n')
(ROOT / 'latex' / 'table_remedies_app.tex').write_text('% AUTO-GENERATED\n' + remedy_table([('Opus', 'opus-mt'), ('Mtm', 'M2M-100 1.2B')], 'tab:remedies-app',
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
                cells.append((f'\\{k}' + (f'\\{sk}' if sk in SSOT else '')) if k in SSOT else '--')
            nr = f'NR{M}{C}'; cw = f'CW{M}{C}'
            nsig = f'NR{M}{C}VsLoraEmbSig'
            cells.append((f'\\{nr}' + (f'\\{nsig}' if nsig in SSOT else '')) if nr in SSOT and SSOT[nr]['raw'] is not None else '--')
            cells.append(f'\\{cw}' if cw in SSOT else '--')
        L.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\caption{' + caption + '}', r'\label{' + label + '}', r'\end{table*}']
    return '\n'.join(L)
cap2 = (r'Initializing the new embeddings, with LoRA, at two data budgets. \KLow{} pairs per character: mean of \KFiveSeeds{} seeds; '
        r'unseen = names absent from that budget\textquotesingle s training pairs (\KFiveNllbBigUnseenN{} for NLLB). '
        r'$^{*}$differs from mean initialization (paired bootstrap, Holm within model).')
(ROOT / 'latex' / 'table_init.tex').write_text('% AUTO-GENERATED\n' + init_table([('NllbBig', 'NLLB-3.3B'), ('Nllb', 'NLLB-600M')], 'tab:init', cap2) + '\n')
(ROOT / 'latex' / 'table_init_app.tex').write_text('% AUTO-GENERATED\n' + init_table([('Opus', 'opus-mt'), ('Mtm', 'M2M-100 1.2B')], 'tab:init-app',
    r'Table~\ref{tab:init} for opus-mt and M2M-100.') + '\n')

# ── write ────────────────────────────────────────────────────────────────────
json.dump(SSOT, open(R / 'ssot.json', 'w'), indent=1, ensure_ascii=False)
(ROOT / 'latex' / 'macros.tex').write_text('% AUTO-GENERATED by scripts/generate_macros_v2.py — do not edit\n' + '\n'.join(MACROS) + '\n')
print(f'{len(MACROS)} macros written')
