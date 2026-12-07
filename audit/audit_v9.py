"""audit_v9.py — Independent audit of the preregistered reviewer experiments (notes/prereg_review_experiments.md), with
fresh code over raw data / prediction / judge-item files. It imports none of the modules it checks (reviewer_analysis,
pilot_decision, into_zh_analyze, teacher_train_data, definition_pairs, llm_teacher_data).
  A. training data of the information arms (synth10, nodict10, def10): zero-data prefix identical and free of held-out
     characters; every added pair comes from that arm's source for a held-out character of the split with rank < 10
  B. judge items: each system's judged hypotheses equal its prediction file; same sentences for every system
  C. pooled recovered shares recomputed from item-level p_yes, vs results/reviewer_information.json; usage criterion
  D. writing: recall / precision / emissions of the held-out characters for every swapped initialization, recomputed from
     raw predictions, vs results/reviewer_writing.json; the preregistered "breaks generation" reading re-applied
Writes audit/audit_v9_report.md."""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R, D = ROOT / 'results', ROOT / 'data'
OUT, FAIL = [], []
MODELS, SPLITS = ['nllb-600M', 'nllb-3.3B'], ['_s1', '_s2']
JUDGES = {'qwen': '', 'gemma': '_gemma-2-27b-it'}
SOURCES = {'synth': 'llm_teacher_pairs.jsonl', 'nodict': 'llm_teacher_nodict_pairs.jsonl', 'def': 'definition_pairs.jsonl'}
SYSTEMS = ['mean', 'gm_full_ctx_py', 'full50', 'synth10_mean', 'nodict10_mean', 'def10_mean']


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


say('# Audit v9 (reviewer experiments)\n'); say('## A. Training data of the information arms\n')
src = {a: jl(D / f) for a, f in SOURCES.items()}
for m in MODELS:
    for sp in SPLITS:
        H = heldout(m, sp)
        base = jl(D / f'unk_train_pairs_k50_zs_{m}{sp}.jsonl')
        leak = sum(bool(H & set(p['zh'])) for p in base)
        if leak:
            FAIL.append(f'leak {m}{sp}')
        for a, rows in src.items():
            got = jl(D / f'unk_train_pairs_k50_zs_{m}{sp}_{a}10.jsonl')
            head, extra = got[:len(base)], got[len(base):]
            allowed = Counter((p['zh'], p['en']) for p in rows if p['char'] in H and p['rank'] < 10)
            used = Counter((p['zh'], p['en']) for p in extra)
            bad = sum(v for k, v in used.items() if v > allowed[k])
            chars = Counter(p['char'] for p in rows if p['char'] in H and p['rank'] < 10)
            say(f'  {m}{sp} {a}10: base leak {leak}; prefix identical {head == base}; extra {len(extra)} '
                f'(expected {sum(allowed.values())}); not from source {bad}; chars covered {len(chars)}/{len(H)}')
            if head != base or bad or len(extra) != sum(allowed.values()):
                FAIL.append(f'training data {m}{sp} {a}10')

say('\n## B/C. Judge items and pooled recovered shares\n')
ref = json.load(open(R / 'reviewer_information.json'))
for judge, jt in JUDGES.items():
    gain, full = defaultdict(float), 0.0
    for m in MODELS:
        for sp in SPLITS:
            by = defaultdict(dict)
            for it in jl(R / f'llm_word_judge_items_zsinfo{sp}_{m}{jt}.jsonl'):
                by[it['system']][it['idx']] = it
            if set(by) != set(SYSTEMS) or len({frozenset(v) for v in by.values()}) != 1:
                FAIL.append(f'system/sentence sets {m}{sp}{jt}')
            srcs = {s: [by[s][i]['src'] for i in sorted(by[s])] for s in by}
            if len({tuple(v) for v in srcs.values()}) != 1:
                FAIL.append(f'sources differ {m}{sp}{jt}')
            for s in by:
                preds = json.load(open(R / f'unk_v3_zs{sp}' / m / f'zs_preds_{s}.json'))['predictions']
                if [by[s][i]['hyp'] for i in sorted(by[s])] != preds:
                    FAIL.append(f'items != preds {m}{sp}{jt} {s}'); say(f'  [DIFF] items != preds {m}{sp}{jt} {s}')
            rate = {s: sum(v['p_yes'] > .5 for v in by[s].values()) / len(by[s]) for s in by}
            full += rate['full50'] - rate['mean']
            for s in SYSTEMS:
                gain[s] += rate[s] - rate['mean']
    for s in SYSTEMS:
        check(f'{judge} pooled {s}', gain[s] / full, ref['pooled'][judge][s])
    sh = {s: gain[s] / full for s in SYSTEMS}
    met = sh['nodict10_mean'] >= sh['def10_mean'] and sh['synth10_mean'] > sh['def10_mean']
    say(f'  {judge}: usage criterion (nodict10 >= def10 and synth10 > def10) {met}')
    if met != ref['usage_criterion_met']:
        FAIL.append(f'usage criterion {judge}')

say('\n## D. Writing: every initialization family\n')
from sacrebleu.metrics import CHRF  # noqa: E402  (the metric library itself; not project code)
wr = json.load(open(R / 'reviewer_writing.json'))['cells']
broken = Counter()
for m in MODELS:
    for sp in SPLITS:
        H = heldout(m, sp)
        zs = json.load(open(R / 'into_zh' / m / f'zs{sp}.json', encoding='utf-8'))
        refs, P = zs['zh_ref'], dict(zs['predictions'])
        P['mean'] = P.pop('zs')
        for mode in ['synth', 'few50']:
            P[mode] = json.load(open(R / 'into_zh' / m / f'{mode}{sp}.json', encoding='utf-8'))['predictions'][mode]
        mean_chrf = CHRF().corpus_score(P['mean'], [refs]).score
        for s, hyps in P.items():
            mt = rn = hn = 0
            for h, r in zip(hyps, refs):
                rc, hc = Counter(x for x in r if x in H), Counter(x for x in h if x in H)
                mt += sum(min(v, hc[k]) for k, v in rc.items()); rn += sum(rc.values()); hn += sum(hc.values())
            rec, pre = mt / rn, (mt / hn if hn else None)
            w = wr[f'{m}{sp}'][s]
            ok = abs(rec - w['recall']) < 1e-12 and hn == w['emissions'] and (pre is None) == (w['precision'] is None) \
                and (pre is None or abs(pre - w['precision']) < 1e-12)
            if not ok:
                FAIL.append(f'writing {m}{sp} {s}')
            if s not in ('mean', 'synth', 'few50'):
                c = CHRF().corpus_score(hyps, [refs]).score
                br = (pre is not None and pre < 0.10) or mean_chrf - c > 1
                broken[s] += br
            say(f'  [{"OK" if ok else "DIFF"}] {m}{sp} {s:13s} recall {rec:.3f} precision '
                f'{"n/a" if pre is None else f"{pre:.4f}"} emissions {hn}')
say('\n  "breaks generation" (precision < 10% or chrF drop > 1) in how many of 4 cells:')
for s, k in broken.items():
    say(f'    {s}: {k}/4')

say('\n## Summary\n'); say(f'{len(FAIL)} flagged item(s):'); [say(f'- {x}') for x in FAIL]
(ROOT / 'audit' / 'audit_v9_report.md').write_text('\n'.join(OUT) + '\n')
