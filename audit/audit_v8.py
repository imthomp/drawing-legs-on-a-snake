"""audit_v8.py — Independent audit of the LLM-teacher results (pilot, confirmation, contamination, into-Chinese) with fresh
code over raw item / prediction / data files. It imports none of the analysis modules it checks (pilot_decision,
contamination_check, into_zh, into_zh_analyze, recovered_ci, teacher_train_data).
  A. training data: no held-out character in any zero-data training text; every synthetic set = zero-data set + only
     teacher pairs of the split's held-out characters, at most n per character
  B. judge items: every variant's judged hypotheses equal its prediction file; all systems judged on the same sentences
  C. recovered shares (pilot, confirmation) recomputed from item-level p_yes, vs pilot_decision / confirmation_decision
  D. contamination: near-duplicate count recomputed with a dynamic-programming longest common substring
  E. into-Chinese: recall / precision of unreadable and held-out characters recomputed from raw predictions
Writes audit/audit_v8_report.md."""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R, D = ROOT / 'results', ROOT / 'data'
OUT, FAIL = [], []


def say(*a):
    s = ' '.join(str(x) for x in a); OUT.append(s); print(s, flush=True)


def check(name, mine, ref, tol=1e-9):
    ok = ref is not None and abs(mine - ref) <= tol
    say(f'  [{"OK" if ok else "DIFF"}] {name}: {mine:.6f} vs {ref}')
    if not ok:
        FAIL.append(name)


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')]


def lcs_dp(a, b):
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for k, y in enumerate(b, 1):
            if x == y:
                cur[k] = prev[k - 1] + 1; best = max(best, cur[k])
        prev = cur
    return best


MODELS = ['nllb-600M', 'nllb-3.3B']
teacher = jl(D / 'llm_teacher_pairs.jsonl')

say('# Audit v8\n'); say('## A. Training data\n')
for m in MODELS:
    for sp in ['_s1', '_s2', '_s3', '_s4']:
        H = set(json.load(open(D / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
        base = jl(D / f'unk_train_pairs_k50_zs_{m}{sp}.jsonl')
        leak = sum(bool(H & set(p['zh'])) for p in base)
        say(f'  {m}{sp}: held-out characters in zero-data text: {leak}')
        if leak:
            FAIL.append(f'leak {m}{sp}')
        for n in [10, 20]:
            f = D / f'unk_train_pairs_k50_zs_{m}{sp}_synth{n}.jsonl'
            if not f.exists():
                continue
            rows = jl(f)
            head, extra = rows[:len(base)], rows[len(base):]
            allowed = Counter((p['zh'], p['en']) for p in teacher if p['char'] in H and p['rank'] < n)
            bad = sum(1 for p in extra if (p['zh'], p['en']) not in allowed)
            per = Counter(c for p in extra for c in set(p['zh']) & H)
            say(f'    synth{n}: base prefix identical {head == base}; extra pairs {len(extra)}, not from the teacher {bad}; max pairs containing one held-out char {max(per.values()) if per else 0}')
            if head != base or bad:
                FAIL.append(f'synth data {m}{sp} n={n}')

say('\n## B/C. Judge items and recovered shares\n')
for run, splits, dec, prim in [('pilot', ['_s1', '_s2'], 'pilot_decision.json', 'synth20_prior'), ('confirmation', ['_s3', '_s4'], 'confirmation_decision.json', 'synth10_prior')]:
    ref = json.load(open(R / dec))
    for judge, jt in [('qwen', ''), ('gemma', '_gemma-2-27b-it')]:
        gain, full = 0.0, 0.0
        for m in MODELS:
            for sp in splits:
                items = jl(R / f'llm_word_judge_items_zsteach{sp}_{m}{jt}.jsonl')
                by = defaultdict(dict)
                for it in items:
                    by[it['system']][it['idx']] = it
                idx_sets = {s: set(v) for s, v in by.items()}
                same = len({frozenset(v) for v in idx_sets.values()}) == 1
                for s in by:
                    if s in ('mean', 'full50', 'gm_full_ctx_py') or s.startswith('synth'):
                        preds = json.load(open(R / f'unk_v3_zs{sp}' / m / f'zs_preds_{s}.json'))['predictions']
                        hyps = [by[s][i]['hyp'] for i in sorted(by[s])]
                        if hyps != preds:
                            FAIL.append(f'items != preds {m}{sp}{jt} {s}'); say(f'  [DIFF] items != preds {m}{sp}{jt} {s}')
                if not same:
                    FAIL.append(f'sentence sets differ {m}{sp}{jt}')
                rate = {s: sum(v['p_yes'] > .5 for v in by[s].values()) / len(by[s]) for s in by}
                gain += rate[prim] - rate['mean']; full += rate['full50'] - rate['mean']
        check(f'{run} {judge} pooled {prim}', gain / full, ref['pooled'][judge][prim], 1e-9)

say('\n## D. Contamination (dynamic-programming LCS and sentence chrF, the full near-duplicate rule)\n')
from sacrebleu.metrics import CHRF as _CHRF  # noqa: E402  (the metric library itself; not project code)
_chrf = _CHRF()
ex = defaultdict(list)
for p in teacher:
    if p['rank'] < 20:
        ex[p['char']].append(p['zh'])
seen, dup, dup_lcs, dup_chrf = set(), 0, 0, 0
for m in MODELS:
    for sp in ['_s1', '_s2', '_s3', '_s4']:
        H = set(json.load(open(D / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
        for it in jl(R / f'llm_word_judge_items_zsteach{sp}_{m}.jsonl'):
            z = it['src'].replace('【', '').replace('】', '')
            if it['system'] != 'mean' or z in seen:
                continue
            seen.add(z)
            exs = [e for c in set(z) & H for e in ex[c]]
            lcs_hit = max([lcs_dp(z, e) for e in exs] or [0]) >= 8
            chrf_hit = max([_chrf.sentence_score(e, [z]).score for e in exs] or [0]) >= 50.0
            dup += lcs_hit or chrf_hit; dup_lcs += lcs_hit; dup_chrf += chrf_hit
ref = json.load(open(R / 'contamination_check.json'))['similarity']
pipe = round(ref['near_duplicate_share'] * ref['sentences'])
say(f'  sentences {len(seen)} (pipeline {ref["sentences"]}); LCS >= 8: {dup_lcs}; chrF >= 50: {dup_chrf}; '
    f'near-duplicates (either) {dup} (pipeline {pipe})')
if len(seen) != ref['sentences'] or dup != pipe:
    FAIL.append('contamination count')

say('\n## E. Into-Chinese\n')
summ = json.load(open(R / 'into_zh_summary.json'))
for m in MODELS:
    from transformers import AutoTokenizer  # tokenizer only, to rebuild the unreadable set independently
    tok = AutoTokenizer.from_pretrained({'nllb-600M': 'facebook/nllb-200-distilled-600M', 'nllb-3.3B': 'facebook/nllb-200-3.3B'}[m], src_lang='zho_Hans')
    cjk = [chr(c) for c in list(range(0x4E00, 0xA000)) + list(range(0x3400, 0x4DC0))]
    unk = {c for c in cjk if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}

    def rp(hyps, refs, chars):
        mt = rn = hn = 0
        for h, r in zip(hyps, refs):
            rc, hc = Counter(x for x in r if x in chars), Counter(x for x in h if x in chars)
            mt += sum(min(v, hc[k]) for k, v in rc.items()); rn += sum(rc.values()); hn += sum(hc.values())
        return mt / rn if rn else None, mt / hn if hn else None
    full = json.load(open(R / 'into_zh' / m / 'full.json', encoding='utf-8'))
    rec, pre = rp(full['predictions']['full'], full['zh_ref'], unk)
    check(f'{m} full recall', rec, summ[m]['all_affected']['full']['recall']); check(f'{m} full precision', pre, summ[m]['all_affected']['full']['precision'])
    H = set(json.load(open(D / f'zs_heldout_chars_{m}_s1.json'))['heldout_chars'])
    for mode, key in [('synth_s1', 'synth'), ('few50_s1', 'few50')]:
        d = json.load(open(R / 'into_zh' / m / f'{mode}.json', encoding='utf-8'))
        rec, pre = rp(d['predictions'][key], d['zh_ref'], H)
        check(f'{m} {key} held-out recall', rec, summ[m]['heldout_s1'][key]['recall']); check(f'{m} {key} held-out precision', pre, summ[m]['heldout_s1'][key]['precision'])

say('\n## Summary\n'); say(f'{len(FAIL)} flagged item(s):'); [say(f'- {x}') for x in FAIL]
(ROOT / 'audit' / 'audit_v8_report.md').write_text('\n'.join(OUT) + '\n')
