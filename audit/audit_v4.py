"""audit_v4.py — Independent audit of the v4 paper's headline numbers (2026-10-13).
Fresh code: reads raw files (test sets, mined pairs, prediction JSONs, judge item files, CC-CEDICT) directly and does NOT
import the pipeline's metric code (name_recovery, content_words, analyze_*, generate_macros_v2). Re-derives:
  A. data integrity: test pool size/affected count, test/train leakage, zero-data leakage, few-shot pair counts,
     seed runs actually differ, prediction<->sentence alignment
  B. metrics: name / content-word recovery reimplemented from the paper's definitions (Table 1), COMET means, judged
     rates from item files (Table 1 judge, zero-data, few-shot, breadth), significance re-tested with a different test
     (paired sign-flip permutation instead of the pipeline's bootstrap-SE)
  C. traceability: every macro used in main.tex / generated tables exists in ssot.json and its source file exists
Writes audit/audit_v4_report.md. Usage: HF_HUB_OFFLINE=1 python audit/audit_v4.py"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D, R, L = ROOT / 'data', ROOT / 'results', ROOT / 'latex'
SSOT = json.load(open(R / 'ssot.json'))
OUT = []
FAIL = []


def say(*a):
    s = ' '.join(str(x) for x in a); OUT.append(s); print(s, flush=True)


def check(name, mine, macro, tol, scale=1.0):
    """Compare a recomputed value with an SSOT macro's raw value."""
    if macro not in SSOT:
        say(f'  [MISSING] {name}: macro {macro} not in ssot'); FAIL.append(name); return
    ref = SSOT[macro]['raw']
    ok = ref is not None and abs(mine * scale - ref * scale) <= tol
    say(f'  [{"OK" if ok else "DIFF"}] {name}: recomputed {mine:.4f} vs {macro}={ref if ref is None else round(ref, 4)}')
    if not ok: FAIL.append(name)


def last(pattern):
    fs = glob.glob(str(pattern))
    return json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1))))) if fs else None


def perm_p(a, b, mask=None, B=20000, seed=1):
    """Paired sign-flip permutation test on per-sentence differences (independent of the pipeline's bootstrap-SE)."""
    d = (np.asarray(a, float) - np.asarray(b, float))
    if mask is not None: d = d[mask]
    obs = d.mean(); rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=(B, len(d)))
    null = (s * d).mean(1)
    return obs, (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (B + 1)


# ───────────────────────── A. data integrity ─────────────────────────
say('# Independent audit v4\n'); say('## A. Data integrity\n')
from datasets import load_dataset
from transformers import AutoTokenizer

zh, en, src = [], [], []
for t in ['wmt20', 'wmt21']:
    a = open(D / f'{t}.zh-en.zh', encoding='utf-8').read().split('\n'); b = open(D / f'{t}.zh-en.en', encoding='utf-8').read().split('\n')
    a, b = (a[:-1], b[:-1]) if a[-1] == '' else (a, b)
    assert len(a) == len(b); zh += a; en += b; src += [t] * len(a)
for sp in ['dev', 'devtest']:
    a = load_dataset('openlanguagedata/flores_plus', 'cmn_Hans', split=sp)['text']; b = load_dataset('openlanguagedata/flores_plus', 'eng_Latn', split=sp)['text']
    zh += a; en += b; src += [f'flores_{sp}'] * len(a)
seen, pool = set(), []
bad = {l.rstrip('\n') for l in open(D / 'heldout_in_wmt19_train.txt', encoding='utf-8')}
for z, e, s in zip(zh, en, src):
    if z in seen: continue
    seen.add(z)
    if z.strip() in bad: continue
    pool.append((z, e, s))
say(f'test pool: {len(pool)} sentences (raw {len(zh)}, in-WMT19 list {len(bad)})')
check('test pool size', len(pool), 'CovNllbBigHeldN', 0)

tok = AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M')
UNK = tok.unk_token_id
def is_cjk(c): return 0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF
cjk_chars = {c for z, _, _ in pool for c in z if is_cjk(c)}
unknown = {c for c in cjk_chars if UNK in tok(c, add_special_tokens=False)['input_ids']}
aff = [(z, e, s) for z, e, s in pool if set(z) & unknown]
say(f'NLLB-unknown chars in test pool: {len(unknown)}; affected sentences: {len(aff)} ({100 * len(aff) / len(pool):.1f}%)')
check('affected sentences', len(aff), 'CovNllbBigHeldAffected', 0)
check('test-pool unknown chars', len(unknown), 'ZsTestUnkNllb', 0)
known_all = sum(1 for cp in list(range(0x4E00, 0xA000)) if UNK not in tok(chr(cp), add_special_tokens=False)['input_ids'])
say(f'NLLB single-token CJK (U+4E00–9FFF): {known_all}  (paper CovNllbKnown={SSOT["CovNllbKnown"]["raw"]}; may include Ext-A)')

# leakage: test sources in mined training pairs
def pairs(fn): return [json.loads(l) for l in open(D / fn, encoding='utf-8')]
P50 = pairs('unk_train_pairs_k50.jsonl')
tz = {z.strip() for z, _, _ in pool}
leak = sum(p['zh'].strip() in tz for p in P50)
say(f'test sentences found verbatim in unk_train_pairs_k50 ({len(P50)} pairs): {leak}')
if leak: FAIL.append('test/train leakage')
sub = 0
long_test = [z.strip() for z, _, _ in aff if len(z.strip()) >= 25]
idx = defaultdict(list)
for k, p in enumerate(P50): idx[p['zh'][:12]].append(k)
for z in long_test:
    for k in idx.get(z[:12], []):
        if z in P50[k]['zh'] or P50[k]['zh'] in z: sub += 1; break
say(f'affected test sentences (>=25 chars) contained in / containing a training zh with same 12-char prefix: {sub}')

# zero-data leakage
for m, sfx in [('nllb-600M', ''), ('nllb-3.3B', ''), ('nllb-1.3B', ''), ('nllb-600M', '_s1'), ('nllb-600M', '_s2'), ('nllb-3.3B', '_s1'),
               ('nllb-3.3B', '_s2'), ('nllb-600M', '_hant'), ('nllb-3.3B', '_hant')]:
    H = set(json.load(open(D / f'zs_heldout_chars_{m}{sfx}.json'))['heldout_chars'])
    fn = f'unk_train_pairs_k50_zs_{m}{sfx}.jsonl'
    Z = pairs(fn); n = sum(bool(H & set(p['zh'])) for p in Z)
    say(f'zero-data {m}{sfx}: {len(H)} held-out chars, {len(Z)} training pairs, pairs containing a held-out char: {n}')
    if n: FAIL.append(f'zs leakage {m}{sfx}')
H6 = set(json.load(open(D / 'zs_heldout_chars_nllb-600M.json'))['heldout_chars'])
H3 = set(json.load(open(D / 'zs_heldout_chars_nllb-3.3B.json'))['heldout_chars'])
say(f'600M and 3.3B use the same held-out set: {H6 == H3}; held-out chars all NLLB-unknown in test: {H6 <= unknown}')
check('held-out chars', len(H6), 'ZsHeldNllb', 0)

# few-shot sets
base = pairs('unk_train_pairs_k50_zs_nllb-600M.jsonl'); bz = {p['zh'] for p in base}
for n in [1, 2, 5, 10, 20, 50]:
    F = pairs(f'unk_train_pairs_k50_zs_nllb-600M_few{n}.jsonl')
    added = [p for p in F[len(base):]]
    assert all(p['zh'] == q['zh'] for p, q in zip(F[:len(base)], base)), 'few-shot base prefix differs'
    cnt = defaultdict(int)
    for p in added:
        for c in set(p['zh']) & H6: cnt[c] += 1
    v = np.array([cnt[c] for c in H6])
    avail = defaultdict(int)
    for p in P50:
        for c in set(p['zh']) & H6: avail[c] += 1
    under = sum(cnt[c] < min(n, avail[c]) for c in H6)
    say(f'few{n}: +{len(added)} pairs; pairs per held-out char min {v.min()} median {np.median(v):.0f} max {v.max()}; chars below min(n, available): {under}')
    if under: FAIL.append(f'few{n} under-filled')
check('few50 added pairs', len(added), 'FSFiftyAdded', 0)
inc = sum(bool(H6 & set(p['zh'])) for p in P50)
say(f'pairs in main k50 data containing a held-out char: {inc} (removed for zero-data: {SSOT["ZsPairsRemovedNllb"]["raw"]})')

# alignment of predictions with sentences: chrF-like char-3gram overlap with own vs shifted reference
def grams(s): s = re.sub(r'\s+', ' ', s.lower()); return {s[i:i + 3] for i in range(len(s) - 2)}
def overlap(h, r): g, q = grams(h), grams(r); return len(g & q) / max(1, len(q))
aff_en = [e for _, e, _ in aff]
for m in ['nllb-600M', 'nllb-3.3B']:
    for c in ['unk', 'lora_mean_cjk', 'qwen']:
        d = last(R / 'unk_v3' / m / f'{c}_heldout_affected_step*.json')
        if d is None: say(f'alignment {m}/{c}: no prediction file'); continue
        p = d['predictions']
        assert len(p) == len(aff), (m, c, len(p), len(aff))
        own = np.mean([overlap(h, r) for h, r in zip(p, aff_en)]); sh = np.mean([overlap(h, r) for h, r in zip(p, aff_en[1:] + aff_en[:1])])
        say(f'alignment {m}/{c}: n={len(p)} overlap own {own:.3f} vs shifted-by-one {sh:.3f}')
        if own < 2 * sh: FAIL.append(f'alignment {m}/{c}')

# seeds differ
for m in ['nllb-600M', 'nllb-3.3B']:
    for c in ['lora_unk', 'lora_selpinyin', 'mean_cjk', 'lora_mean_cjk']:
        ps = [last(R / 'unk_v3' / m / f'{c}{s}_heldout_affected_step*.json')['predictions'] for s in ['', '_s1', '_s2']]
        same = [np.mean([a == b for a, b in zip(ps[0], q)]) for q in ps[1:]]
        say(f'seeds {m}/{c}: identical outputs vs seed0: {same[0]:.3f}, {same[1]:.3f}')
        if max(same) > 0.995: FAIL.append(f'seeds identical {m}/{c}')

# ───────────────────────── B. metrics ─────────────────────────
say('\n## B. Metrics recomputed from raw outputs\n')
from pypinyin import Style, pinyin

ced = defaultdict(list)  # simplified headword -> list of (pinyin, glosses)
for l in open(D / 'cedict_ts.u8', encoding='utf-8'):
    if l.startswith('#'): continue
    mm = re.match(r'(\S+) (\S+) \[([^\]]*)\] /(.*)/', l.rstrip('\n'))
    if mm: ced[mm.group(2)].append((mm.group(3), mm.group(4).split('/')))
SYL = set()
for v in ced.values():
    for py, _ in v:
        for s in py.split():
            s = re.sub(r'[0-9]', '', s.lower()).replace('u:', 'v')
            if re.fullmatch(r'[a-z]+', s): SYL.add(s)
SYL |= {'lv', 'nv', 'lue', 'nue'}

def segments(w):
    """All segmentations of w into pinyin syllables (memoized DP)."""
    memo = {}
    def go(i):
        if i == len(w): return [[]]
        if i in memo: return memo[i]
        out = []
        for j in range(i + 1, min(len(w), i + 6) + 1):
            if w[i:j] in SYL:
                out += [[w[i:j]] + r for r in go(j)]
        memo[i] = out[:50]; return memo[i]
    return go(0)

def readings(c): return {re.sub(r'[^a-z]', '', r.replace('ü', 'v')) for r in pinyin(c, style=Style.NORMAL, heteronym=True)[0]}

def name_targets(z, e, unk):
    rs = set().union(*[readings(c) for c in set(z) & unk]) if set(z) & unk else set()
    out = []
    for w in dict.fromkeys(re.findall(r'\b[A-Z][a-z]+\b', e)):
        segs = segments(w.lower())
        if any(set(sg) & rs for sg in segs): out.append(w)
    return out

def is_name_entry(py, gl):
    return py[:1].isupper() or all(re.match(r'(surname|variant of|old variant|used in|see )', g) for g in gl)

def content_items(z, e, unk, names):
    """Per unknown char outside names: longest non-name CC-CEDICT entry in z containing it; glosses found in e."""
    name_syl = {s for w in names for sg in segments(w.lower()) for s in sg}
    items = []
    for i, c in enumerate(z):
        if c not in unk or readings(c) & name_syl: continue
        best = None
        for a in range(max(0, i - 3), i + 1):
            for b in range(i + 1, min(len(z), a + 4) + 1):
                hw = z[a:b]
                for py, gl in ced.get(hw, []):
                    if is_name_entry(py, gl): continue
                    if best is None or len(hw) > len(best[0]): best = (hw, gl)
        if best is None: continue
        gls = set()
        for g in best[1]:
            g = re.sub(r'\([^)]*\)', '', g).strip(); g = re.sub(r'^to ', '', g)
            if re.fullmatch(r"[A-Za-z][A-Za-z' -]*", g) and re.search(rf'\b{re.escape(g.lower())}', e.lower()): gls.add(g.lower())
        if gls: items.append((i, gls))
    return items

def gloss_hit(g, h):
    h = h.lower()
    return bool(re.search(rf'\b{re.escape(g)}\w{{0,3}}\b' if ' ' not in g else rf'\b{re.escape(g)}\b', h))

AZ = [z for z, _, _ in aff]
NT = [name_targets(z, e, unknown) for z, e in zip(AZ, aff_en)]
CI = [content_items(z, e, unknown, n) for z, e, n in zip(AZ, aff_en, NT)]
say(f'reimplemented targets: names {sum(map(len, NT))} (paper {SSOT["NRNllbBigTargets"]["raw"]}); content items {sum(map(len, CI))} (paper {SSOT["CWNllbBigN"]["raw"]})')

COND = {'unk': 'Unk', 'lora_unk': 'LoraUnk', 'selpinyin': 'SelPinyin', 'lora_selpinyin': 'LoraSelPinyin', 'lora_selrad': 'LoraSelRad',
        'lora_compemb': 'LoraCompEmb', 'mean_cjk': 'Emb', 'lora_mean_cjk': 'LoraEmb', 'qwen': 'Qwen'}
rows = []
for m, M in [('nllb-3.3B', 'NllbBig'), ('nllb-600M', 'Nllb')]:
    base_comet = None
    for c, C in COND.items():
        d = last(R / 'unk_v3' / m / f'{c}_heldout_affected_step*.json')
        if d is None: continue
        p = d['predictions']
        nr = sum(bool(re.search(rf'\b{re.escape(w)}\b', p[k])) for k in range(len(p)) for w in NT[k]) / sum(map(len, NT))
        cw = np.mean([any(gloss_hit(g, p[k]) for g in gl) for k in range(len(p)) for _, gl in CI[k]])
        cm = float(np.mean(d['comet_scores'])); base_comet = cm if c == 'unk' else base_comet
        rows.append(dict(model=m, cond=c, names=nr, content=cw, comet=cm,
                         names_paper=SSOT.get(f'NR{M}{C}', {}).get('raw'), content_paper=SSOT.get(f'CW{M}{C}', {}).get('raw')))
        if f'V{M}Held{C}' in SSOT and c != 'unk':
            check(f'dCOMET {m}/{c}', cm - base_comet, f'V{M}Held{C}', 0.0015)
T1 = pd.DataFrame(rows); T1.to_csv(ROOT / 'audit' / 'audit_table1_reimpl.csv', index=False)
say('\nTable 1 reimplementation (names / content: mine vs paper):')
say(T1.round(3).to_string(index=False))
for m in ['nllb-3.3B', 'nllb-600M']:
    t = T1[T1.model == m].set_index('cond')
    claims = {
        'LoRA alone ~ untouched (names, |d|<.03)': abs(t.names['lora_unk'] - t.names['unk']) < .03,
        'LoRA alone ~ untouched (content, |d|<.03)': abs(t.content['lora_unk'] - t.content['unk']) < .03,
        'emb+LoRA >> LoRA alone (names, >+.2)': t.names['lora_mean_cjk'] - t.names['lora_unk'] > .2,
        'emb+LoRA >> LoRA alone (content, >+.15)': t.content['lora_mean_cjk'] - t.content['lora_unk'] > .15,
        'pinyin+LoRA ~ emb+LoRA on names (|d|<.06)': abs(t.names['lora_selpinyin'] - t.names['lora_mean_cjk']) < .06,
        'pinyin+LoRA << emb+LoRA on content (<-.15)': t.content['lora_selpinyin'] - t.content['lora_mean_cjk'] < -.15,
        'component emb < char emb on names': t.names['lora_compemb'] < t.names['lora_mean_cjk'],
    }
    if 'qwen' in t.index:
        claims['Qwen > every remedy (names and content)'] = t.names['qwen'] >= t.names.drop('qwen').max() and t.content['qwen'] >= t.content.drop('qwen').max()
    for k, v in claims.items():
        say(f'  [{"OK" if v else "CLAIM FAILS"}] {m}: {k}')
        if not v: FAIL.append(f'claim {m}: {k}')

# judge: Table 1
say('\nJudge (Table 1) from item files, permutation re-test:')
for m, M in [('nllb-3.3B', 'NllbBig'), ('nllb-600M', 'Nllb')]:
    it = pd.DataFrame([json.loads(l) for l in open(R / f'judge_main_items_{m}.jsonl')]); it['ok'] = (it.p_yes > .5).astype(float)
    W = it.pivot(index='idx', columns='system', values='ok'); no = it.drop_duplicates('idx').set_index('idx').name_only.loc[W.index].values
    assert len(W) == len(aff), (len(W), len(aff))
    for c, C in COND.items():
        if c not in W: continue
        check(f'judge {m}/{c}', W[c].mean(), f'JM{M}{C}', 0.0006)
    for c, sub, mk in [('lora_unk', 'All', None), ('lora_mean_cjk', 'All', None), ('mean_cjk', 'All', None), ('lora_selpinyin', 'Name', no),
                       ('lora_selpinyin', 'Other', ~no), ('lora_mean_cjk', 'Other', ~no)]:
        obs, p = perm_p(W[c], W['unk'], mk); k = f'JM{M}{COND[c]}VsUnk' + ('' if sub == 'All' else sub)
        star = SSOT.get(k + 'Sig', {}).get('display', '?')
        say(f'  {m} {c} vs unk [{sub}]: d={100 * obs:+.1f} pts, permutation p={p:.4f}; paper star: {"*" if "*" in str(star) else "none"}')
        if (p < .01) != ('*' in str(star)) and not (.01 <= p <= .1): FAIL.append(f'judge sig {m} {c} {sub}')
    # the emb vs pinyin comparison on non-name sentences (a key claim, not in the paper's family)
    obs, p = perm_p(W['lora_mean_cjk'], W['lora_selpinyin'], ~no)
    say(f'  {m} emb+LoRA vs pinyin+LoRA [other]: d={100 * obs:+.1f}, permutation p={p:.4f}')
    obs, p = perm_p(W['lora_mean_cjk'], W['lora_selpinyin'], no)
    say(f'  {m} emb+LoRA vs pinyin+LoRA [name-only]: d={100 * obs:+.1f}, permutation p={p:.4f}')

# name-only flag recomputed independently
NO = []
for z, e in zip(AZ, aff_en):
    uc = set(z) & unknown; syl = {s for w in name_targets(z, e, unknown) for sg in segments(w.lower()) for s in sg}
    NO.append(bool(uc) and all(readings(c) & syl for c in uc))
it6 = pd.DataFrame([json.loads(l) for l in open(R / 'judge_main_items_nllb-3.3B.jsonl')]).drop_duplicates('idx').sort_values('idx')
agree = np.mean(np.array(NO) == it6.name_only.values)
say(f'name-only flag: mine {sum(NO)} vs pipeline {int(it6.name_only.sum())}; per-sentence agreement {agree:.3f}')

# zero-data: judged rates and permutation re-test for the weighted prior
say('\nZero-data judge (weighted 2:1 vs mean), permutation re-test:')
SPL = {'': '', '_s1': 'SplitB', '_s2': 'SplitC', '_hant': 'Hant'}
MM = {'nllb-600M': 'Nllb', 'nllb-1.3B': 'NllbMid', 'nllb-3.3B': 'NllbBig'}
nsig = 0
for m in MM:
    for sp in SPL:
        fp = R / f'llm_word_judge_items_zs_{m}{sp}.jsonl'
        if not fp.exists(): continue
        it = pd.DataFrame([json.loads(l) for l in open(fp)]); it['ok'] = (it.p_yes > .5).astype(float)
        W = it.pivot(index='idx', columns='system', values='ok'); no = it.drop_duplicates('idx').set_index('idx').name_only.loc[W.index].values
        M = MM[m] + SPL[sp]
        check(f'zs mean {m}{sp}', W['mean'].mean(), f'ZsJ{M}MeanAll', 0.0006)
        check(f'zs weighted {m}{sp}', W['gloss_mapped2_pinyin1'].mean(), f'ZsJ{M}WeightedAll', 0.0006)
        obs, p = perm_p(W['gloss_mapped2_pinyin1'], W['mean'])
        star = '*' in SSOT[f'ZsJ{M}WeightedAllDeltaSig']['display']
        say(f'  {m}{sp}: weighted-mean {100 * obs:+.1f} pts, permutation p={p:.4f} (uncorrected); paper star {star}')
        nsig += (p < .05) and sp in ['', '_s1', '_s2'] and m != 'nllb-1.3B'
        # does the held-out split's judge item text match the predictions file? (alignment for zs)
        pz = json.load(open(R / f'unk_v3_zs{sp}' / m / 'zs_preds_gloss_mapped2_pinyin1.json'))['predictions']
        hy = it[it.system == 'gloss_mapped2_pinyin1'].sort_values('idx').hyp.tolist() if 'hyp' in it else None
        if hy is not None:
            say(f'    judge items == prediction file: {hy == pz}')
            if hy != pz: FAIL.append(f'zs items mismatch {m}{sp}')
say(f'weighted prior significant (uncorrected permutation) on {nsig} of 6 NLLB-600M/3.3B splits (paper ZsRobWeightedAll={SSOT["ZsRobWeightedAll"]["raw"]}, Holm)')
# zs judge items src corresponds to held-out-char sentences of the pool, in order
it = pd.DataFrame([json.loads(l) for l in open(R / 'llm_word_judge_items_zs_nllb-3.3B.jsonl')])
srcs = it[it.system == 'mean'].sort_values('idx').src.str.replace('【', '').str.replace('】', '').tolist()
mine = [z for z in [z for z, _, _ in pool] if H6 & set(z)]
say(f'zs sentence set: judge {len(srcs)} vs held-out-char sentences in pool {len(mine)}; same order/content: {srcs == mine}')
if srcs != mine: FAIL.append('zs sentence set mismatch')

# few-shot
say('\nFew-shot (judge) from item files:')
for m, M in [('nllb-600M', 'Nllb'), ('nllb-3.3B', 'NllbBig')]:
    it = pd.concat([pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_few_{m}.jsonl')]).query("system != 'few50_mean'"),
                    pd.DataFrame([json.loads(l) for l in open(R / f'llm_word_judge_items_few50_{m}.jsonl')])])
    it['ok'] = (it.p_yes > .5).astype(float)
    W = it.pivot(index='idx', columns='system', values='ok'); no = it.drop_duplicates('idx').set_index('idx').name_only.loc[W.index].values
    for sysn, key in [('few0_mean', 'MeanZero'), ('few2_gloss_mapped2_pinyin1', 'WeightedTwo'), ('few50_mean', 'MeanFifty'), ('few50_gloss_mapped2_pinyin1', 'WeightedFifty')]:
        check(f'few {m} {sysn} all', W[sysn].mean(), f'FS{M}{key}All', 0.0006)
    obs, p = perm_p(W['few50_gloss_mapped2_pinyin1'], W['few50_mean'], no)
    say(f'  {m} n=50 weighted vs mean [name-only]: {100 * obs:+.1f} pts, permutation p={p:.4f}')
    # few50 runs really used the few50 data (step count vs few20)
    for n in [20, 50]:
        f = glob.glob(str(R / 'unk_v3_few' / m / f'mean_cjk_few{n}_heldout_affected_step*.json'))
        say(f'  {m} few{n} final step: {re.search(r"step(\d+)", f[0]).group(1) if f else "missing"}')

# breadth
say('\nBreadth (judge) from item files:')
it = pd.DataFrame([json.loads(l) for l in open(R / 'judge_extra_items.jsonl')]); it['ok'] = (it.p_yes > .5).astype(float)
for st, M, V in [('hant_nllb-600M_cmn', 'Nllb', 'Cmn'), ('hant_nllb-600M_yue', 'Nllb', 'Yue'), ('hant_nllb-3.3B_cmn', 'NllbBig', 'Cmn'), ('hant_nllb-3.3B_yue', 'NllbBig', 'Yue')]:
    W = it[it.set == st].pivot(index='idx', columns='system', values='ok')
    for c, C in [('unk', 'Unk'), ('lora_mean_cjk', 'LoraEmb')]:
        check(f'{st} {c}', W[c].mean(), f'JH{M}{V}{C}', 0.0006)
W = it[it.set == 'wmt24pp'].pivot(index='idx', columns='system', values='ok')
for c, k in [('nllb-600M|untouched', 'JWNllbUnk'), ('nllb-3.3B|new_embeddings', 'JWNllbBigEmb'), ('qwen2.5-7b|zero-shot', 'JWQwen')]:
    check(f'wmt24pp {c}', W[c].mean(), k, 0.0006)
obs, p = perm_p(W['nllb-600M|new_embeddings'], W['nllb-600M|untouched']); say(f'  wmt24pp 600M fix vs untouched: {100 * obs:+.1f}, permutation p={p:.4f}')
# WMT24++ / FLORES Hant leakage into the training data
w = json.load(open(R / 'wmt24pp_preds.json'))
wz = {z.strip() for z in w['zh']}
say(f'WMT24++ sources in unk_train_pairs_k50: {sum(p["zh"].strip() in wz for p in P50)}')
PH = pairs('unk_train_pairs_hant_k50.jsonl')
hz = set()
for v in ['cmn', 'yue']:
    for sp in ['dev', 'devtest']:
        hz |= {z.strip() for z in load_dataset('openlanguagedata/flores_plus', f'{v}_Hant', split=sp)['text']}
say(f'FLORES+ Hant sentences in Traditional training pairs: {sum(p["zh"].strip() in hz for p in PH)}')

# ───────────────────────── C. traceability ─────────────────────────
say('\n## C. Traceability\n')
used = set()
for f in [L / 'main.tex'] + sorted((L / 'generated').glob('table_*.tex')):
    used |= set(re.findall(r'\\([A-Za-z]+)', re.sub(r'%.*', '', f.read_text())))
defined = set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', (L / 'generated' / 'macros.tex').read_text()))
mac_used = used & defined
miss_src = []
for k in mac_used:
    srcf = SSOT[k]['source'].split(' ')[0]
    cands = [R / srcf, ROOT / srcf, R / srcf.split('/')[-1]]
    if not any(Path(str(c).split('(')[0]).exists() or glob.glob(str(c)) for c in cands): miss_src.append((k, srcf))
say(f'macros used in main.tex + tables: {len(mac_used)}; all in ssot: {all(k in SSOT for k in mac_used)}; with unresolvable source file: {len(miss_src)}')
for k, s in sorted(miss_src)[:30]: say(f'  {k}: {s}')
stale = [f.name for f in (L / 'generated').glob('table_*.tex') if f.name.replace('.tex', '') not in (L / 'main.tex').read_text()]
say(f'table files not \\input by main.tex: {stale}')

say('\n## Summary\n')
say(f'{len(FAIL)} flagged item(s):'); [say(f'- {x}') for x in FAIL]
(ROOT / 'audit' / 'audit_v4_report.md').write_text('\n'.join(OUT) + '\n')
