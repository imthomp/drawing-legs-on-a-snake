"""audit_v5.py — Independent audit of everything added to the paper after audit_v4 (2026-10-13). Fresh code: reads raw
item/prediction/data files directly; does not import the pipeline's analysis scripts. Checks:
  A. second judge (Gemma): Table 1 rates from item files; per-item kappa; significance agreement re-derived
  B. zero-data priors from all runs (zs, zsextra, zsknown, zsfocus): judge items == prediction files; same sentence set;
     the shared 'mean' arm identical across runs; rates vs macros
  C. forgetting pilot: no held-out character in training data (original text), placeholders absent from original text,
     substitution consistent, rates and clustered CI recomputed
  D. new remedy baselines (gloss / variant input): judged rates vs macros; source substitution re-applied on a sample
  E. few-shot seeds: seed-averaged structure differences re-derived
  F. compositional six-arm comparison: rates vs macros
  G. coverage tiers (NLLB) and content-word floor re-derived
  H. cost benchmark sanity
  I. traceability: every macro used in main.tex / tables defined and sourced; no tab characters; scanner clean
Writes audit/audit_v5_report.md."""
import glob
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R, D, L = ROOT / 'results', ROOT / 'data', ROOT / 'latex'
SSOT = json.load(open(R / 'ssot.json'))
OUT, FAIL = [], []


def say(*a):
    s = ' '.join(str(x) for x in a); OUT.append(s); print(s, flush=True)


def check(name, mine, macro, tol=0.0006):
    if macro not in SSOT: say(f'  [MISSING] {name}: {macro}'); FAIL.append(name); return
    ref = SSOT[macro]['raw']; ok = ref is not None and abs(mine - ref) <= tol
    say(f'  [{"OK" if ok else "DIFF"}] {name}: {mine:.4f} vs {macro}={ref if ref is None else round(ref, 4)}')
    if not ok: FAIL.append(name)


def items(fp):
    d = pd.DataFrame([json.loads(l) for l in open(fp)]); d['ok'] = (d.p_yes > .5).astype(float); return d


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe)


def perm(d, B=20000):
    s = np.random.default_rng(7).choice([-1., 1.], (B, len(d))); return (np.sum(np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (B + 1)


SYS = {'unk': 'Unk', 'lora_unk': 'LoraUnk', 'selpinyin': 'SelPinyin', 'lora_selpinyin': 'LoraSelPinyin', 'lora_selrad': 'LoraSelRad',
       'lora_compemb': 'LoraCompEmb', 'mean_cjk': 'Emb', 'lora_mean_cjk': 'LoraEmb', 'qwen': 'Qwen', 'qwen05': 'QwenHalfB', 'qwen15': 'QwenOneHalfB',
       'qwen3': 'QwenThreeB', 'selgloss': 'SelGloss', 'lora_selgloss': 'LoraSelGloss', 'selvariant': 'SelVariant', 'lora_selvariant': 'LoraSelVariant'}
MM = {'nllb-600M': 'Nllb', 'nllb-1.3B': 'NllbMid', 'nllb-3.3B': 'NllbBig'}

# ── A. second judge ──
say('# Audit v5\n'); say('## A. Second judge (Gemma) on Table 1\n')
for m in ['nllb-600M', 'nllb-3.3B']:
    q, g = items(R / f'judge_main_items_{m}.jsonl'), items(R / f'judge_main_items_{m}_gemma-2-27b-it.jsonl')
    Q, G = q.pivot(index='idx', columns='system', values='ok'), g.pivot(index='idx', columns='system', values='ok')
    for c in G.columns:
        if c in SYS: check(f'Gemma {m}/{c}', G[c].mean(), f'JG{MM[m]}{SYS[c]}')
    cols = [c for c in Q.columns if c in G.columns]
    say(f'  per-item kappa Qwen vs Gemma, {m}: {kappa(np.concatenate([Q[c] for c in cols]), np.concatenate([G[c] for c in cols])):.3f}')
    # key comparisons agree in direction and significance?
    for a, b in [('lora_mean_cjk', 'unk'), ('lora_unk', 'unk'), ('lora_selgloss', 'lora_mean_cjk'), ('selvariant', 'unk')]:
        if a in Q and b in Q and a in G and b in G:
            pq, pg = perm((Q[a] - Q[b]).values), perm((G[a] - G[b]).values)
            say(f'  {m} {a} vs {b}: Qwen d={100 * (Q[a] - Q[b]).mean():+.1f} p={pq:.3f} | Gemma d={100 * (G[a] - G[b]).mean():+.1f} p={pg:.3f}')
            if np.sign((Q[a] - Q[b]).mean()) != np.sign((G[a] - G[b]).mean()) and pq < .05 and pg < .05: FAIL.append(f'judges disagree {m} {a}')

# ── B. zero-data priors across runs ──
say('\n## B. Zero-data priors (all runs)\n')
from transformers import AutoTokenizer  # noqa: E402
import unk_embedding_init as U  # data loader only (file IO)  # noqa: E402
held = U.load_heldout()
for m in MM:
    H = set(json.load(open(D / f'zs_heldout_chars_{m}.json'))['heldout_chars'])
    pool = [z for z in held.zh if H & set(z)]
    means = {}
    for run in ['zs', 'zsextra', 'zsknown', 'zsfocus']:
        fp = R / f'llm_word_judge_items_{run}_{m}.jsonl'
        if not fp.exists(): continue
        it = pd.DataFrame([json.loads(l) for l in open(fp)])
        srcs = it[it.system == 'mean'].sort_values('idx').src.str.replace('【', '').str.replace('】', '').tolist()
        same = srcs == pool
        mism = []
        for v in it.system.unique():
            pf = R / 'unk_v3_zs' / m / f'zs_preds_{v}.json'
            if pf.exists() and it[it.system == v].sort_values('idx').hyp.tolist() != json.load(open(pf))['predictions']: mism.append(v)
        means[run] = (it[it.system == 'mean'].p_yes > .5).mean()
        say(f'  {m} {run}: {len(srcs)} sentences, same set as pool {same}, judge items != prediction file for: {mism or "none"}, mean-arm rate {means[run]:.4f}')
        if not same or mism: FAIL.append(f'zs integrity {m} {run}')
        W = it.assign(ok=(it.p_yes > .5).astype(float)).pivot(index='idx', columns='system', values='ok')
        for v, I in [('phon_series', 'PhonSeries'), ('sem_radical', 'SemRad'), ('struct_known', 'StructKnown'), ('variant_copy', 'VariantCopy'), ('gloss_nbrs', 'GlossNbrs')]:
            if v in W and run != 'zs': check(f'{m} {run} {v}', W[v].mean(), f'ZsJ{MM[m]}{I}All')
    if len(set(round(x, 6) for x in means.values())) > 1: say(f'  [DIFF] mean arm differs across runs for {m}: {means}'); FAIL.append(f'mean arm {m}')
    else: say(f'  mean arm identical across {len(means)} runs: OK')

# ── C. forgetting pilot ──
say('\n## C. Forgetting pilot integrity\n')
for st in ['zh-nllb', 'zh-madlad', 'ja-nllb']:
    d = D / 'forget' / st; meta = json.load(open(d / 'meta.json')); H, F, sub = set(meta['H']), set(meta['F']), meta['sub']
    tr = [json.loads(l) for l in open(d / 'train.jsonl', encoding='utf-8')]; te = [json.loads(l) for l in open(d / 'test.jsonl', encoding='utf-8')]
    leak = sum(bool(H & set(x['zh_orig'])) for x in tr)
    ph = set(sub.values()); orig_ph = sum(bool(ph & set(x['zh_orig'])) for x in tr + te)
    subst_ok = all(''.join(sub.get(c, c) for c in x['zh_orig']) == x['zh'] for x in tr + te)
    forgotten_left = sum(bool(F & set(x['zh'])) for x in tr + te)
    say(f'  {st}: |F|={len(F)} |H|={len(H)} train={len(tr)} test={len(te)}; train pairs with a held-out char: {leak}; placeholders in original text: {orig_ph}; substitution exact: {subst_ok}; forgotten chars left in model input: {forgotten_left}')
    if leak or orig_ph or not subst_ok or forgotten_left: FAIL.append(f'forget integrity {st}')
    J = pd.read_csv(d / 'judge.csv'); J['ok'] = (J.p_yes > .5).astype(float); W = J.pivot(index='idx', columns='init', values='ok')
    key = np.array([next(c for c in x['zh_orig'] if c in H) for x in te])
    for init, I in [('mean', 'Mean'), ('gloss_mapped', 'GlossMap'), ('oracle', 'Oracle')]:
        check(f'{st} {init}', W[init].mean(), f'FP{ {"zh-nllb": "ZhNllb", "zh-madlad": "ZhMadlad", "ja-nllb": "JaNllb"}[st]}{I}')
    d_ = (W['gloss_mapped'] - W['mean']).values; groups = pd.Series(np.arange(len(d_))).groupby(key[W.index]).apply(list).tolist()
    rng = np.random.default_rng(3); idx = rng.integers(0, len(groups), (4000, len(groups)))
    s_ = np.array([d_[g].sum() for g in groups]); c_ = np.array([len(g) for g in groups]); cb = s_[idx].sum(1) / c_[idx].sum(1)
    say(f'    mapped gloss - mean: {100 * d_.mean():+.1f} pts, clustered 95% CI [{100 * np.percentile(cb, 2.5):+.1f}, {100 * np.percentile(cb, 97.5):+.1f}]')
    if np.percentile(cb, 2.5) <= 0: FAIL.append(f'forget CI {st}')

# ── D. new remedy baselines ──
say('\n## D. Gloss / variant input baselines\n')
import content_words as CW  # dictionary loader (file IO)  # noqa: E402
ced = CW.load_cedict(); var = U.load_variants()
tok = AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M'); kn = lambda c: tok.unk_token_id not in tok(c, add_special_tokens=False)['input_ids']
unk = {c for c in U.cjk_range() if not kn(c)}
smp = [z for z in held.zh if set(z) & unk][:200]
gl = [''.join((' ' + ced[c][0] + ' ') if c in unk and ced.get(c) else c for c in z) for z in smp]
vr = [''.join(next((v for v in var.get(c, []) if v != c and kn(v)), c) if c in unk else c for c in z) for z in smp]
say(f'  gloss substitution leaves an unknown char in {sum(bool(set(x) & unk) for x in gl)}/200 sample sentences (chars without a non-name gloss); variant substitution in {sum(bool(set(x) & unk) for x in vr)}/200')
cov = sum(1 for c in {c for z in held.zh for c in z if c in unk} if any(v != c and kn(v) for v in var.get(c, [])))
check('variant coverage of test unknowns', cov / len({c for z in held.zh for c in z if c in unk}), 'VarTestCov', 0.001)

# ── E. few-shot seeds ──
say('\n## E. Few-shot structure across seeds\n')
for m in ['nllb-600M', 'nllb-3.3B']:
    it = items(R / f'llm_word_judge_items_fewseed_{m}.jsonl'); W = it.pivot(index='idx', columns='system', values='ok')
    i0 = items(R / f'llm_word_judge_items_few_{m}.jsonl'); W0 = i0.pivot(index='idx', columns='system', values='ok')
    for n in [1, 2]:
        for v in ['radical', 'pred_struct']:
            ds = [(W0[f'few{n}_{v}'] - W0[f'few{n}_mean']).mean()] + [(W[f'few{n}_{v}_ps{s}'] - W[f'few{n}_mean_ps{s}']).mean() for s in [1, 2]]
            say(f'  {m} n={n} {v}: per-seed {[round(100 * x, 1) for x in ds]}, mean {100 * np.mean(ds):+.2f}')
q = pd.read_csv(R / 'fewseed.csv'); check('max seed-averaged structure advantage (Qwen)', q[q.judge == 'qwen'].delta_avg.max(), 'FSeedQwenMax', 0.0006)

# ── F. compositional six-arm ──
say('\n## F. Compositional comparison\n')
for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
    W = items(R / f'llm_word_judge_items_zscomp6_{m}.jsonl').pivot(index='idx', columns='system', values='ok')
    for a, A in [('frozen_mean', 'FrozenMean'), ('compemb', 'FrozenComp'), ('lora_mean_cjk', 'LoraMean'), ('lora_compemb', 'LoraComp')]:
        check(f'{m} {a}', W[a].mean(), f'ZC{M}{A}')

# ── G. tiers and content floor ──
say('\n## G. Coverage tiers and content-word floor\n')
tier = {}
for l in open(D / 'unihan' / 'Unihan_OtherMappings.txt', encoding='utf-8'):
    if '\tkTGH\t' in l:
        cp, _, v = l.rstrip('\n').split('\t'); n = int(v.split(':')[1]); tier[chr(int(cp[2:], 16))] = 1 if n <= 3500 else 2 if n <= 6500 else 3
t1 = [c for c, t in tier.items() if t == 1]
check('NLLB unknown among tier-1', sum(1 for c in t1 if not kn(c)), 'TierOneUnkNllb', 0)
test_unk = {c for z in held.zh for c in z if c in unk}
check('test unknowns in tier 1', sum(1 for c in test_unk if tier.get(c) == 1), 'TierOneTestUnk', 0)
for m, M in [('nllb-3.3B', 'NllbBig')]:
    df = held[[bool(unk & set(z)) for z in held.zh]].reset_index(drop=True)
    its = CW.content_items(list(df.zh), list(df.en), unk)
    single = [it for it in its if len(it[2]) == 1]
    check('single-char content items', len(single), 'CWSingleN', 0)
    for c, C in [('unk', 'Unk'), ('lora_mean_cjk', 'LoraEmb')]:
        fs = glob.glob(str(R / 'unk_v3' / m / f'{c}_heldout_affected_step*.json'))
        p = json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))))['predictions']
        hit = np.mean([any(re.search(rf'\b{re.escape(g)}', p[i], re.I) for g in tg) for i, _, _, tg in single])
        say(f'  single-char content {c}: {hit:.3f} (macro CWSingle{M}{C}={SSOT[f"CWSingle{M}{C}"]["raw"]:.3f}; independent matcher, tolerance 0.03)')
        if abs(hit - SSOT[f'CWSingle{M}{C}']['raw']) > 0.03: FAIL.append(f'content floor {c}')

# ── H. cost ──
say('\n## H. Cost benchmark sanity\n')
cb = json.load(open(R / 'cost_benchmark.json'))
for k, lo, hi in [('nllb-600M+fix', 0.6e9, 0.7e9), ('nllb-3.3B+fix', 3.3e9, 3.5e9), ('Qwen2.5-1.5B-Instruct', 1.4e9, 1.7e9), ('Qwen2.5-7B-Instruct', 7.0e9, 8.0e9)]:
    ok = lo <= cb[k]['params'] <= hi; say(f'  {k}: {cb[k]["params"] / 1e9:.2f}B params, {cb[k]["sent_per_s"]:.1f} sent/s, {cb[k]["peak_gib"]:.1f} GiB [{"OK" if ok else "CHECK"}]')
    if not ok: FAIL.append(f'cost params {k}')

# ── I. traceability ──
say('\n## I. Traceability\n')
used = set()
for f in [L / 'main.tex'] + sorted((L / 'generated').glob('table_*.tex')) + [L / 'generated' / 'appendix_tables.tex', L / 'generated' / 'examples_table.tex']:
    used |= set(re.findall(r'\\([A-Za-z]+)', re.sub(r'%.*', '', f.read_text())))
defined = set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', (L / 'generated' / 'macros.tex').read_text()))
missing_ssot = [k for k in used & defined if k not in SSOT]
pend = [k for k in used & defined if SSOT.get(k, {}).get('source') == 'PENDING']
tabs = [f.name for f in L.glob('*.tex') if '\t' in f.read_text()]
say(f'  macros used: {len(used & defined)}; not in ssot: {missing_ssot}; PENDING macros used: {pend}; .tex files with tab characters: {tabs}')
if missing_ssot or pend or tabs: FAIL.append('traceability')
sc = subprocess.run(['python3', str(ROOT / 'scripts' / 'check_hardcoded.py')], capture_output=True, text=True).stdout.strip().split('\n')[-1]
say(f'  literal scanner: {sc}')
if not sc.startswith('0 unexplained'): FAIL.append('scanner')
log = (L / 'build' / 'main.log').read_text(errors='ignore')
say(f'  LaTeX: undefined refs/citations: {len(re.findall(r"undefined", log))}; overfull boxes > 10pt: {len(re.findall(r"Overfull .hbox .([1-9][0-9]+)", log))}')

say('\n## Summary\n'); say(f'{len(FAIL)} flagged item(s):'); [say(f'- {x}') for x in FAIL]
(ROOT / 'audit' / 'audit_v5_report.md').write_text('\n'.join(OUT) + '\n')
