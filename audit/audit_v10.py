"""audit_v10.py — Independent audit of follow-up experiments a-e (notes/prereg_followup_experiments.md), fresh code over
raw data, prediction and judge-item files. Imports none of the modules it checks (followup_analysis, llm_newtok_analyze,
llm_newtok, teacher_train_data, llm_teacher_data, cluster_sensitivity, coverage_matched, recovered_ci).
  A. training data of defsent10 / gsynth10 / synthlate10: zero-data prefix identical and free of held-out characters;
     every added pair comes from its source for a held-out character with the right ranks (0-9, or 10-19 for late)
  B. judge items == prediction files for the new arms; pooled shares recomputed vs results/followup_abc.json
  C. LLM: judge items == zs_preds files; pooled reading shares and the validity gate vs results/llm_newtok.json;
     writing recall / precision / emissions recomputed from the raw outputs (placeholder strings) vs the same file;
     no placeholder of a non-held-out character; reading inputs never contained the held-out character (checked on the
     training pairs: every held-out occurrence is replaced)
  D. a2 (pinyin-free definitional sentences): judge items == prediction files; pooled shares vs results/followup_a2.json
  E. e (writing with trained rows): each run trained on its arm's file (pair count); recall / precision / emissions /
     chrF drop recomputed from the raw outputs vs results/writing_trained.json; break counts
  F. f (FOCUS-style prior): judge items == prediction files; pooled shares vs results/followup_focus.json
  G. g (output calibration, notes/prereg_llm_calibration.md): b* re-chosen from the stored F1 curve and re-derived from
     its (tp, fp, fn); writing recall / precision / chrF / breaks recomputed from the raw outputs vs
     results/llm_newtok_calib.json; judge items == prediction files; pooled synth10_cal - synth10_raw; readings;
     reproduction of the d outputs by the raw arms (descriptive)
  H. g2 (calibration on Wikipedia text, notes/prereg_llm_monocal.md): calibration sentences contain their character and
     share no 8-gram with the test sentences; b* re-chosen from the stored curve; writing metrics, breaks, judge items,
     pooled synth10_mono - synth10_raw and readings recomputed vs results/llm_newtok_monocal.json
Writes audit/audit_v10_report.md."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R, D = ROOT / 'results', ROOT / 'data'
OUT, FAIL = [], []
MODELS, SPLITS = ['nllb-600M', 'nllb-3.3B'], ['_s1', '_s2']
JUDGES = {'qwen': '', 'gemma': '_gemma-2-27b-it'}


def say(*a):
    s = ' '.join(str(x) for x in a); OUT.append(s); print(s, flush=True)


def check(name, mine, ref, tol=1e-9):
    ok = ref is not None and abs(mine - ref) <= tol
    say(f'  [{"OK" if ok else "DIFF"}] {name}: {mine:.6f} vs {ref}')
    if not ok:
        FAIL.append(name)


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')]


def heldout(m, sp):
    return set(json.load(open(D / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])


say('# Audit v10 (follow-up experiments a-d)\n'); say('## A. Training data\n')
ARMS = {'defsent': ('llm_teacher_defsent_pairs.jsonl', 0), 'defsentnp': ('llm_teacher_defsentnp_pairs.jsonl', 0), 'gsynth': ('llm_teacher_gemma_pairs.jsonl', 0), 'synthlate': ('llm_teacher_pairs.jsonl', 10)}
for m in MODELS:
    for sp in SPLITS:
        H = heldout(m, sp)
        base = jl(D / f'unk_train_pairs_k50_zs_{m}{sp}.jsonl')
        leak = sum(bool(H & set(p['zh'])) for p in base)
        for a, (f, lo) in ARMS.items():
            src = jl(D / f)
            got = jl(D / f'unk_train_pairs_k50_zs_{m}{sp}_{a}10.jsonl')
            head, extra = got[:len(base)], got[len(base):]
            allowed = Counter((p['zh'], p['en']) for p in src if p['char'] in H and lo <= p['rank'] < lo + 10)
            used = Counter((p['zh'], p['en']) for p in extra)
            bad = sum(v for k, v in used.items() if v > allowed[k])
            say(f'  {m}{sp} {a}10: base leak {leak}; prefix identical {head == base}; extra {len(extra)} (expected '
                f'{sum(allowed.values())}); not from source {bad}')
            if leak or head != base or bad or len(extra) != sum(allowed.values()):
                FAIL.append(f'training data {m}{sp} {a}')

say('\n## B. Judge items and pooled shares (NLLB)\n')
ref = json.load(open(R / 'followup_abc.json'))['judges']
NEW = {'defsent10_mean': 'unk_v3_info', 'gsynth10_mean': 'unk_v3_info', 'synthlate10_prior': 'unk_v3_synth'}
SYS = ['mean', 'full50', 'synth10_mean', 'def10_mean', 'synth10_prior', 'synth20_prior', *NEW]
for j, jt in JUDGES.items():
    gain, full = defaultdict(float), 0.0
    for m in MODELS:
        for sp in SPLITS:
            by = defaultdict(dict)
            for it in jl(R / f'llm_word_judge_items_zsfollow{sp}_{m}{jt}.jsonl'):
                by[it['system']][it['idx']] = it
            for s in NEW:
                preds = json.load(open(R / f'unk_v3_zs{sp}' / m / f'zs_preds_{s}.json'))['predictions']
                if [by[s][i]['hyp'] for i in sorted(by[s])] != preds:
                    FAIL.append(f'items != preds {m}{sp}{jt} {s}')
            rate = {s: sum(v['p_yes'] > .5 for v in by[s].values()) / len(by[s]) for s in SYS}
            full += rate['full50'] - rate['mean']
            for s in SYS:
                gain[s] += rate[s] - rate['mean']
    for s in SYS[2:]:
        check(f'{j} pooled {s}', gain[s] / full, ref[j]['point'][s])

say('\n## C. LLM new tokens\n')
LN = json.load(open(R / 'llm_newtok.json'))
LLMS = ['qwen2.5-1.5b', 'qwen2.5-7b', 'llama3.1-8b']
ARMS_L = ['native', 'mean', 'gloss', 'def10', 'synth10', 'gloss_synth10', 'real50']
PH = re.compile(r'<\|newzh_([0-9a-f]+)\|>')
for pool, llms, ref_ in [('qwen', LLMS[:2], LN['reading']), ('all6', LLMS, LN['all6']['reading'])]:
  for j, jt in JUDGES.items():
    gain, full, gate = defaultdict(float), 0.0, []
    for llm in llms:
        for sp in SPLITS:
            d = R / 'llm_newtok' / llm / sp.lstrip('_')
            by = defaultdict(dict)
            for it in jl(R / f'llm_word_judge_items_newtok{sp}_{llm}{jt}.jsonl'):
                by[it['system']][it['idx']] = it
            for a in ARMS_L:
                if [by[a][i]['hyp'] for i in sorted(by[a])] != json.load(open(d / f'zs_preds_{a}.json'))['predictions']:
                    FAIL.append(f'llm items != preds {llm}{sp}{jt} {a}')
            rate = {a: sum(v['p_yes'] > .5 for v in by[a].values()) / len(by[a]) for a in ARMS_L}
            full += rate['real50'] - rate['mean']; gate.append(rate['real50'] - rate['mean'])
            for a in ARMS_L:
                gain[a] += rate[a] - rate['mean']
    for a in ['native', 'gloss', 'def10', 'synth10', 'gloss_synth10']:
        check(f'{pool} {j} LLM reading share {a}', gain[a] / full, ref_[j]['point'][a])
    check(f'{pool} {j} LLM gate (mean real50 - mean)', sum(gate) / len(gate), ref_[j]['real50_minus_mean']['point'])
for llm in LLMS:
    for sp in SPLITS:
        d = R / 'llm_newtok' / llm / sp.lstrip('_')
        H = heldout('nllb-600M', sp)
        for a in ARMS_L:
            w = json.load(open(d / f'write_{a}.json', encoding='utf-8'))
            mt = rn = em = foreign = 0
            for ref_z, raw in zip(w['ref_zh'], w['raw']):
                chars = [chr(int(h, 16)) for h in PH.findall(raw)]
                foreign += sum(c not in H for c in chars)
                rc, ec = Counter(c for c in ref_z if c in H), Counter(chars)
                mt += sum(min(v, ec[k]) for k, v in rc.items()); rn += sum(rc.values()); em += len(chars)
            x = LN['all6']['writing'][f'{llm}{sp}'][a]
            ok = abs(mt / rn - x['recall']) < 1e-12 and em == x['emissions'] and foreign == 0 and \
                ((x['precision'] is None) == (em == 0)) and (em == 0 or abs(mt / em - x['precision']) < 1e-12)
            say(f'  [{"OK" if ok else "DIFF"}] {llm}{sp} {a:13s} recall {mt / rn:.3f} precision '
                f'{"n/a" if not em else f"{mt / em:.4f}"} emissions {em} foreign placeholders {foreign}')
            if not ok:
                FAIL.append(f'llm writing {llm}{sp} {a}')
say('\n## D. a2: pinyin-free definitional sentences\n')
A2 = json.load(open(R / 'followup_a2.json'))['judges']
SYS2 = ['mean', 'full50', 'defsentnp10_mean']
for j, jt in JUDGES.items():
    gain, full = 0.0, 0.0
    for m in MODELS:
        for sp in SPLITS:
            by = defaultdict(dict)
            for it in jl(R / f'llm_word_judge_items_zsfollow2{sp}_{m}{jt}.jsonl'):
                by[it['system']][it['idx']] = it
            preds = json.load(open(R / f'unk_v3_zs{sp}' / m / 'zs_preds_defsentnp10_mean.json'))['predictions']
            if [by['defsentnp10_mean'][i]['hyp'] for i in sorted(by['defsentnp10_mean'])] != preds:
                FAIL.append(f'a2 items != preds {m}{sp}{jt}')
            rate = {s_: sum(v['p_yes'] > .5 for v in by[s_].values()) / len(by[s_]) for s_ in SYS2}
            full += rate['full50'] - rate['mean']; gain += rate['defsentnp10_mean'] - rate['mean']
    check(f'{j} pooled defsentnp10_mean', gain / full, A2[j]['point']['defsentnp10_mean'])

say('\n## E. e: writing with trained rows\n')
WT = json.load(open(R / 'writing_trained.json'))['cells']
from sacrebleu.metrics import CHRF  # noqa: E402
nbreak = 0
for m in MODELS:
    for sp in SPLITS:
        H = heldout(m, sp)
        zs = json.load(open(R / 'into_zh' / m / f'zs{sp}.json', encoding='utf-8'))
        base = CHRF().corpus_score(zs['predictions']['zs'], [zs['zh_ref']]).score
        for a in ['def10', 'defsent10', 'defsentnp10', 'synth10', 'nodict10', 'gsynth10']:
            d = json.load(open(R / 'into_zh' / m / f'{a}_mean{sp}.json', encoding='utf-8'))
            n_train = sum(1 for _ in open(D / f'unk_train_pairs_k50_zs_{m}{sp}_{a}.jsonl', encoding='utf-8'))
            mt = rn = em = 0
            for h, r in zip(d['predictions']['synth'], d['zh_ref']):
                hc = Counter(c for c in h if c in H)
                for c in set(r) & H:
                    mt += min(r.count(c), hc[c])
                rn += sum(1 for c in r if c in H); em += sum(hc.values())
            drop = base - CHRF().corpus_score(d['predictions']['synth'], [d['zh_ref']]).score
            x = WT[f'{m}{sp}'][a]
            brk = (em > 0 and mt / em < 0.10) or drop > 1
            nbreak += brk
            ok = d['n_pairs'] == n_train and d['zh_ref'] == zs['zh_ref'] and abs(mt / rn - x['recall']) < 1e-12 and em == x['emissions'] \
                and abs(drop - x['chrf_drop']) < 1e-9 and brk == x['breaks'] and (em == 0 or abs(mt / em - x['precision']) < 1e-12)
            say(f'  [{"OK" if ok else "DIFF"}] {m}{sp} {a:12s} trained on {d["n_pairs"]} (file {n_train}) recall {mt / rn:.3f} '
                f'precision {"n/a" if not em else f"{mt / em:.3f}"} emissions {em} chrF drop {drop:.2f} breaks {brk}')
            if not ok:
                FAIL.append(f'e writing {m}{sp} {a}')
say(f'  arm-cells breaking generation: {nbreak}')
say('\n## F. f: FOCUS-style monolingual prior\n')
FF = json.load(open(R / 'followup_focus.json'))['judges']
SYSF = ['mean', 'full50', 'focus_bert', 'synth10_mean']
for j, jt in JUDGES.items():
    gain, full, gs = 0.0, 0.0, 0.0
    for m in MODELS:
        for sp in SPLITS:
            by = defaultdict(dict)
            for it in jl(R / f'llm_word_judge_items_zsfocus{sp}_{m}{jt}.jsonl'):
                by[it['system']][it['idx']] = it
            preds = json.load(open(R / f'unk_v3_zs{sp}' / m / 'zs_preds_focus_bert.json'))['predictions']
            if [by['focus_bert'][i]['hyp'] for i in sorted(by['focus_bert'])] != preds:
                FAIL.append(f'f items != preds {m}{sp}{jt}')
            rate = {s_: sum(v['p_yes'] > .5 for v in by[s_].values()) / len(by[s_]) for s_ in SYSF}
            full += rate['full50'] - rate['mean']; gain += rate['focus_bert'] - rate['mean']; gs += rate['synth10_mean'] - rate['mean']
    check(f'{j} pooled focus_bert', gain / full, FF[j]['point']['focus_bert'])
    check(f'{j} pooled synth10_mean - focus_bert', (gs - gain) / full, FF[j]['point']['synth10_mean-focus_bert'])

say('\n## G. g: output calibration for new LLM rows\n')
GC = json.load(open(R / 'llm_newtok_calib.json'))
GCELLS = [(llm, sp) for llm in ['qwen2.5-1.5b', 'qwen2.5-7b', 'llama3.1-8b'] for sp in SPLITS]
GARMS = [f'{a}_{v}' for a in ['def10', 'synth10', 'real50'] for v in ['raw', 'cal']]
PH = re.compile(r'<\|newzh_([0-9a-f]+)\|>')
gbreak, gf1 = Counter(), {}
for llm, sp in GCELLS:
    d = R / 'llm_newtok' / llm / sp.lstrip('_'); H = heldout('nllb-600M', sp); c = f'{llm}{sp}'
    cal = json.load(open(d / 'calib.json'))
    for arm, info in cal['arms'].items():
        cur = {float(k): v for k, v in info['curve'].items()}
        f1s = {b: 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0 for b, (tp, fp, fn, _) in cur.items()}
        best = max(f1s.values()); b = max(k for k, v in f1s.items() if v == best)
        ok = b == info['bias'] == GC['writing'][c]['bias'][arm] and all(abs(f1s[k] - cur[k][3]) < 1e-12 for k in cur) \
            and all(v[0] + v[2] == info['calib_ref_new'] for v in cur.values()) and b <= 0
        say(f'  [{"OK" if ok else "DIFF"}] {c} {arm}: b* {b} (calibration F1 {f1s[0.0]:.3f} -> {f1s[b]:.3f})')
        if not ok:
            FAIL.append(f'g bias {c} {arm}')
    base = CHRF().corpus_score(json.load(open(d / 'write_mean.json', encoding='utf-8'))['predictions'],
                               [json.load(open(d / 'write_mean.json', encoding='utf-8'))['ref_zh']]).score
    for a in GARMS:
        w = json.load(open(d / f'write_{a}.json', encoding='utf-8'))
        mt = rn = em = 0
        for raw, ref in zip(w['raw'], w['ref_zh']):
            e = Counter(chr(int(x, 16)) for x in PH.findall(raw))
            if set(e) - H:
                FAIL.append(f'g placeholder of a non-held-out character {c} {a}')
            rc = Counter(ch for ch in ref if ch in H)
            mt += sum(min(v, e[k]) for k, v in rc.items()); rn += sum(rc.values()); em += sum(e.values())
        chrf = CHRF().corpus_score(w['predictions'], [w['ref_zh']]).score
        prec = mt / em if em else None
        brk = (prec is not None and prec < 0.10) or base - chrf > 1
        x = GC['writing'][c][a]
        ok = abs(mt / rn - x['recall']) < 1e-12 and em == x['emissions'] and abs(chrf - x['chrf']) < 1e-9 and brk == x['breaks'] \
            and (prec is None or abs(prec - x['precision']) < 1e-12)
        gbreak[a] += brk
        p_, r_ = prec or 0.0, mt / rn
        gf1[c, a] = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
        say(f'  [{"OK" if ok else "DIFF"}] {c} {a:12s} recall {mt / rn:.3f} precision {"n/a" if prec is None else f"{prec:.3f}"} chrF {chrf:.1f} breaks {brk}')
        if not ok:
            FAIL.append(f'g writing {c} {a}')
    for a in ['def10', 'synth10', 'real50']:
        old = json.load(open(d / f'zs_preds_{a}.json', encoding='utf-8'))['predictions']
        new = json.load(open(d / f'zs_preds_{a}_raw.json', encoding='utf-8'))['predictions']
        say(f'  [NOTE] {c} {a}_raw reproduces {sum(x == y for x, y in zip(old, new)) / len(old):.0%} of the stored d reading outputs')
say(f'  break counts {dict(gbreak)} vs stored {GC["breaks_in_cells"]}')
if any(gbreak[k] != v for k, v in GC['breaks_in_cells'].items()):
    FAIL.append('g break counts')
for j, jt in JUDGES.items():
    dsum, n = 0.0, 0
    for llm, sp in GCELLS:
        by = defaultdict(dict)
        for it in jl(R / f'llm_word_judge_items_newtokcal{sp}_{llm}{jt}.jsonl'):
            by[it['system']][it['idx']] = it
        for a in ['mean', *GARMS]:
            preds = json.load(open(R / 'llm_newtok' / llm / sp.lstrip('_') / f'zs_preds_{a}.json', encoding='utf-8'))['predictions']
            if [by[a][i]['hyp'] for i in sorted(by[a])] != preds:
                FAIL.append(f'g items != preds {llm}{sp}{jt} {a}')
        rate = {a: sum(v['p_yes'] > .5 for v in by[a].values()) / len(by[a]) for a in ['synth10_raw', 'synth10_cal']}
        dsum += rate['synth10_cal'] - rate['synth10_raw']; n += 1
    check(f'{j} pooled synth10_cal - synth10_raw', dsum / n, GC['reading'][j]['synth10_cal-synth10_raw']['point'])
mine = {'fixes_writing': gbreak['synth10_cal'] <= 1,
        'usage_written_best': sum(gf1[f'{llm}{sp}', 'synth10_cal'] > gf1[f'{llm}{sp}', 'def10_cal'] for llm, sp in GCELLS) >= 5,
        'keeps_reading': all(GC['reading'][j]['synth10_cal-synth10_raw']['ci'][0] > -0.03 for j in JUDGES)}
ok = all(mine[k] == GC[k] for k in mine)
say(f'  [{"OK" if ok else "DIFF"}] readings {mine}')
if not ok:
    FAIL.append('g readings')

say('\n## H. g2: output calibration fit on monolingual Wikipedia text\n')
MC = json.load(open(R / 'llm_newtok_monocal.json'))
HARMS = ['def10_raw', 'synth10_raw', 'def10_mono', 'synth10_mono']
hbreak, hf1 = Counter(), {}
calib = {sp: jl(D / f'mono_calib{sp}.jsonl') for sp in SPLITS}
for llm, sp in GCELLS:
    d = R / 'llm_newtok' / llm / sp.lstrip('_'); H = heldout('nllb-600M', sp); c = f'{llm}{sp}'
    wm = json.load(open(d / 'write_mean.json', encoding='utf-8'))
    # calibration data: held-out characters only, no 8-character overlap with this cell's test sentences, sizes match
    grams = {r[i:i + 8] for r in wm['ref_zh'] for i in range(len(r) - 7)}
    cs = calib[sp]
    bad = sum(r['char'] not in H or r['char'] not in r['zh'] or any(r['zh'][i:i + 8] in grams for i in range(len(r['zh']) - 7)) for r in cs)
    mc = json.load(open(d / 'monocal.json'))
    n_ref = sum(sum(1 for ch in r['zh'] if ch in H) for r in cs)
    say(f'  [{"OK" if not bad and mc["calib_sentences"] == len(cs) else "DIFF"}] {c} calibration: {len(cs)} sentences, '
        f'{bad} bad, {len({r["zh"] for r in cs})} distinct, {n_ref} held-out occurrences')
    if bad or mc['calib_sentences'] != len(cs) or len({r['zh'] for r in cs}) != len(cs):
        FAIL.append(f'g2 calibration data {c}')
    for arm, info in mc['arms'].items():
        cur = {float(k): v for k, v in info['curve'].items()}
        f1s = {b: 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0 for b, (tp, fp, fn, _) in cur.items()}
        best = max(f1s.values()); b = max(k for k, v in f1s.items() if v == best)
        ok = b == info['bias'] == MC['writing'][c]['bias'][arm] and all(abs(f1s[k] - cur[k][3]) < 1e-12 for k in cur) \
            and all(v[0] + v[2] == n_ref for v in cur.values()) and sorted(cur) == [-16.0, -12.0, -8.0, -6.0, -4.0, -2.0, -1.0, 0.0] \
            and len(info['pseudo_source']) == len(cs)
        say(f'  [{"OK" if ok else "DIFF"}] {c} {arm}: b* {b} (calibration F1 {f1s[0.0]:.3f} -> {f1s[b]:.3f}; fp {cur[0.0][1]} -> {cur[b][1]})')
        if not ok:
            FAIL.append(f'g2 bias {c} {arm}')
    base = CHRF().corpus_score(wm['predictions'], [wm['ref_zh']]).score
    for a in HARMS:
        w = json.load(open(d / f'write_{a}.json', encoding='utf-8'))
        mt = rn = em = 0
        for raw, ref in zip(w['raw'], w['ref_zh']):
            e = Counter(chr(int(x, 16)) for x in PH.findall(raw))
            if set(e) - H:
                FAIL.append(f'g2 placeholder of a non-held-out character {c} {a}')
            rc = Counter(ch for ch in ref if ch in H)
            mt += sum(min(v, e[k]) for k, v in rc.items()); rn += sum(rc.values()); em += sum(e.values())
        chrf = CHRF().corpus_score(w['predictions'], [w['ref_zh']]).score
        prec = mt / em if em else None
        brk = (prec is not None and prec < 0.10) or base - chrf > 1
        x = MC['writing'][c][a]
        ok = w['ref_zh'] == wm['ref_zh'] and abs(mt / rn - x['recall']) < 1e-12 and em == x['emissions'] and abs(chrf - x['chrf']) < 1e-9 \
            and brk == x['breaks'] and (prec is None or abs(prec - x['precision']) < 1e-12)
        hbreak[a] += brk
        p_, r_ = prec or 0.0, mt / rn
        hf1[c, a] = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
        say(f'  [{"OK" if ok else "DIFF"}] {c} {a:12s} recall {mt / rn:.3f} precision {"n/a" if prec is None else f"{prec:.3f}"} '
            f'F1 {hf1[c, a]:.3f} chrF {chrf:.1f} (mean {base:.1f}) breaks {brk}')
        if not ok:
            FAIL.append(f'g2 writing {c} {a}')
say(f'  break counts {dict(hbreak)} vs stored {MC["breaks_in_cells"]}')
if any(hbreak[k] != v for k, v in MC['breaks_in_cells'].items()):
    FAIL.append('g2 break counts')
for j, jt in JUDGES.items():
    dsum = 0.0
    for llm, sp in GCELLS:
        by = defaultdict(dict)
        for it in jl(R / f'llm_word_judge_items_newtokmono{sp}_{llm}{jt}.jsonl'):
            by[it['system']][it['idx']] = it
        for a in ['mean', *HARMS]:
            preds = json.load(open(R / 'llm_newtok' / llm / sp.lstrip('_') / f'zs_preds_{a}.json', encoding='utf-8'))['predictions']
            if [by[a][i]['hyp'] for i in sorted(by[a])] != preds:
                FAIL.append(f'g2 items != preds {llm}{sp}{jt} {a}')
        rate = {a: sum(v['p_yes'] > .5 for v in by[a].values()) / len(by[a]) for a in ['synth10_raw', 'synth10_mono']}
        dsum += rate['synth10_mono'] - rate['synth10_raw']
    check(f'{j} pooled synth10_mono - synth10_raw', dsum / len(GCELLS), MC['reading'][j]['synth10_mono-synth10_raw']['point'])
mine = {'fixes_writing': hbreak['synth10_mono'] <= 1,
        'usage_written_best': sum(hf1[f'{llm}{sp}', 'synth10_mono'] > hf1[f'{llm}{sp}', 'def10_mono'] for llm, sp in GCELLS) >= 5,
        'keeps_reading': all(MC['reading'][j]['synth10_mono-synth10_raw']['ci'][0] > -0.03 for j in JUDGES)}
ok = all(mine[k] == MC[k] for k in mine)
say(f'  [{"OK" if ok else "DIFF"}] readings {mine}')
if not ok:
    FAIL.append('g2 readings')

say('\n## Summary\n'); say(f'{len(FAIL)} flagged item(s):'); [say(f'- {x}') for x in FAIL]
(ROOT / 'audit' / 'audit_v10_report.md').write_text('\n'.join(OUT) + '\n')
