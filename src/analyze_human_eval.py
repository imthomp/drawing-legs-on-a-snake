"""analyze_human_eval.py — Pre-registered analysis of the word-level human evaluation (human_eval/word_eval/ANALYSIS_PLAN.md,
including amendments 1 and 3). Reads the annotators' filled copies of items.csv (one CSV per annotator, same columns as
items.csv), unblinds them with key.csv, and computes:
  - labels: yes = 1, partly = 0.5, no = 0; majority of the three per item x system (all three differ -> partly);
    primary score = majority with partly = 0.5; strict score = partly counted as 0
  - per-system scores for name and content items (seen items for tests; unseen rows descriptive)
  - the four pre-registered tests: fix (lora_mean_cjk) vs pinyin+LoRA (lora_selpinyin) and fix vs untouched (unk),
    names and content separately; paired two-sided sign test on per-item majority scores; Holm over the 4
  - agreement: Fleiss' kappa (3 categories), Krippendorff's alpha (ordinal), pairwise linear-weighted Cohen's kappa
  - sensitivity: scores from the native/heritage annotator alone and from the L2 annotators alone (roles from --roles)
  - metric validity: share of content rows with target_ok = yes; agreement of the automatic content metric with the
    human majority for the fix
  - judge calibration (amendment 3): each LLM judge on the identical marked spans (results/judge_human_items*.csv) vs the
    human majority (strict: partly = no; lenient: partly = yes): agreement, Cohen's kappa, precision, recall, by kind;
    per-system judge rate vs human rate; self-preference: (judge - human) for Qwen minus (judge - human) for the fix,
    paired bootstrap over items
Usage: python src/analyze_human_eval.py ANNOT1.csv ANNOT2.csv ANNOT3.csv --roles native,l2,l2
Output: results/human_eval.json (merged into, not overwritten)"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / 'human_eval' / 'word_eval'
VAL = {'yes': 1.0, 'partly': 0.5, 'no': 0.0}
CAT = {'no': 0, 'partly': 1, 'yes': 2}


def norm_label(x):
    x = (x or '').strip().lower()
    return {'y': 'yes', 'p': 'partly', 'n': 'no', 'partial': 'partly'}.get(x, x)


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); out[i] = run
    return out


def fleiss(M):  # M: items x categories counts
    n = M.sum(1)[0]; p = M.sum(0) / M.sum()
    P = ((M * (M - 1)).sum(1)) / (n * (n - 1))
    Pe = (p ** 2).sum()
    return float((P.mean() - Pe) / (1 - Pe))


def kripp_ordinal(R):  # R: annotators x units, values 0..2, ordinal metric
    vals = np.array(sorted({v for v in R.flatten()}))
    counts = {v: (R == v).sum() for v in vals}
    def delta(a, b):
        lo, hi = min(a, b), max(a, b)
        s = sum(counts[v] for v in vals if lo <= v <= hi) - (counts[a] + counts[b]) / 2
        return s ** 2
    Do = 0.0; nu = 0
    for u in range(R.shape[1]):
        col = R[:, u]; m = len(col)
        for i, j in combinations(range(m), 2):
            Do += 2 * delta(col[i], col[j]) / (m - 1)
        nu += m
    Do /= nu
    allv = R.flatten(); De = 0.0
    for a in vals:
        for b in vals:
            De += counts[a] * counts[b] * delta(a, b)
    De /= nu * (nu - 1)
    return float(1 - Do / De) if De else 1.0


def wkappa(a, b, k=3):
    a, b = np.asarray(a), np.asarray(b); O = np.zeros((k, k))
    for x, y in zip(a, b): O[x, y] += 1
    W = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum())


def ckappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('files', nargs=3); ap.add_argument('--zs_files', nargs=3, default=None,
                                                                                    help="annotators' filled items_zerodata.csv (same order)")
    ap.add_argument('--roles', default='native,l2,l2')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'human_eval.json'))
    a = ap.parse_args(); roles = a.roles.split(',')
    key = {r['item']: r for r in csv.DictReader(open(D / 'key.csv', encoding='utf-8'))}
    items = {r['item']: r for r in csv.DictReader(open(D / 'items.csv', encoding='utf-8'))}
    ann = [{r['item']: r for r in csv.DictReader(open(f, encoding='utf-8'))} for f in a.files]
    if a.zs_files:  # amendment 4: rows 101-160 (zero-data block)
        key |= {r['item']: dict(r, seen='zerodata') for r in csv.DictReader(open(D / 'key_zerodata.csv', encoding='utf-8'))}
        items |= {r['item']: r for r in csv.DictReader(open(D / 'items_zerodata.csv', encoding='utf-8'))}
        for A, f in zip(ann, a.zs_files): A |= {r['item']: r for r in csv.DictReader(open(f, encoding='utf-8'))}
    for A in ann:
        assert set(A) == set(key), 'annotator file must contain every item'
        for it, r in A.items():  # the blinded outputs must be unchanged (guards against shuffled or edited files)
            assert all(r[f'output_{p}'] == items[it][f'output_{p}'] for p in 'ABCD' if key[it].get(p)), f'item {it} outputs differ from items.csv'
    cells = []  # one row per item x system
    for it, k in key.items():
        for p in [q for q in 'ABCD' if k.get(q)]:  # rows 101-160 have A, B only (amendment 6)
            labs = [norm_label(A[it][f'{p}_correct' if p != 'A' else 'A_correct (yes/partly/no)']) for A in ann]
            assert all(l in VAL for l in labs), f'item {it} {p}: bad labels {labs}'
            top = max(set(labs), key=labs.count)
            maj = top if labs.count(top) >= 2 else 'partly'  # majority of three; all three differ -> partly
            cells.append(dict(item=int(it), kind=k['kind'], seen=k['seen'], system=k[p], labels=labs, maj=maj,
                              target_ok=[norm_label(A[it]['target_ok (yes/no)']) for A in ann]))
    res = json.load(open(a.out)) if Path(a.out).exists() else {}
    S = sorted({c['system'] for c in cells})
    score = lambda c, strict=False: (0.0 if strict and c['maj'] == 'partly' else VAL[c['maj']])
    for kind in ['name', 'content']:
        for seen in ['seen', 'unseen', 'all']:
            for s in S:
                cs = [c for c in cells if c['kind'] == kind and c['system'] == s and c['seen'] != 'zerodata' and (seen == 'all' or c['seen'] == seen)]
                res[f'score_{kind}_{seen}_{s}'] = float(np.mean([score(c) for c in cs]))
                res[f'strict_{kind}_{seen}_{s}'] = float(np.mean([score(c, True) for c in cs]))
                res[f'n_{kind}_{seen}'] = len(cs)
    tests = []
    for kind in ['name', 'content']:
        by = {s: {c['item']: score(c) for c in cells if c['kind'] == kind and c['seen'] == 'seen' and c['system'] == s} for s in S}
        for other in ['lora_selpinyin', 'unk']:
            d = np.array([by['lora_mean_cjk'][i] - by[other][i] for i in by['lora_mean_cjk']])
            pos, neg = int((d > 0).sum()), int((d < 0).sum())
            p = binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else 1.0
            tests.append(dict(kind=kind, comparison=f'lora_mean_cjk_vs_{other}', fix_better=pos, other_better=neg, ties=int((d == 0).sum()), p=p))
    for t, ph in zip(tests, holm(np.array([t['p'] for t in tests]))):
        t['p_holm'] = float(ph); res[f"test_{t['kind']}_{t['comparison']}"] = t
    if a.zs_files:  # amendment 6: the zero-data block is calibration only; no between-prior tests. Human scores per system, descriptive
        for s_ in ['mean', 'gm_full_ctx_py']:
            cs = [c for c in cells if c['seen'] == 'zerodata' and c['system'] == s_]
            res[f'zerodata_score_{s_}'] = float(np.mean([score(c) for c in cs])); res[f'zerodata_strict_{s_}'] = float(np.mean([score(c, True) for c in cs]))
    # agreement
    Lab = np.array([[CAT[c['labels'][j]] for c in cells] for j in range(3)])
    M = np.stack([(Lab == k).sum(0) for k in range(3)], 1)
    res['fleiss_kappa'] = fleiss(M); res['kripp_alpha_ordinal'] = kripp_ordinal(Lab)
    for i, j in combinations(range(3), 2): res[f'wkappa_{i}{j}'] = wkappa(Lab[i], Lab[j])
    # sensitivity by role
    for role in sorted(set(roles)):
        idx = [j for j, r in enumerate(roles) if r == role]
        for kind in ['name', 'content']:
            for s in S:
                v = [np.mean([VAL[c['labels'][j]] for j in idx]) for c in cells if c['kind'] == kind and c['system'] == s and c['seen'] != 'zerodata']
                if not v: continue
                res[f'role_{role}_{kind}_{s}'] = float(np.mean(v))
    # metric validity
    tok = [l for c in cells if c['kind'] == 'content' and c['system'] == 'lora_mean_cjk' for l in c['target_ok']]
    res['target_ok_share'] = float(np.mean([l == 'yes' for l in tok if l in ('yes', 'no')])) if tok else None
    # judge calibration
    hum = {(c['item'], c['system']): c['maj'] for c in cells}
    for jf in sorted((ROOT / 'results').glob('judge_human_items*.csv')):
        jn = 'qwen' if jf.stem == 'judge_human_items' else jf.stem.replace('judge_human_items_', '')
        rows = [r for r in csv.DictReader(open(jf)) if (int(r['item']), r['system']) in hum]  # only cells the annotators labelled
        for mode in ['strict', 'lenient']:
            for kind in ['name', 'content', 'all', 'zerodata']:
                rr = [r for r in rows if kind == 'all' or (int(r['item']) > 100 if kind == 'zerodata' else r['kind'] == kind)]
                h = np.array([hum[(int(r['item']), r['system'])] == 'yes' or (mode == 'lenient' and hum[(int(r['item']), r['system'])] == 'partly') for r in rr])
                j = np.array([float(r['p_yes']) > .5 for r in rr])
                res[f'calib_{jn}_{mode}_{kind}'] = dict(n=len(rr), agreement=float((h == j).mean()), kappa=ckappa(h, j),
                                                        precision=float((h & j).sum() / max(1, j.sum())), recall=float((h & j).sum() / max(1, h.sum())),
                                                        judge_rate=float(j.mean()), human_rate=float(h.mean()))
        for s in S:
            rr = [r for r in rows if r['system'] == s]
            res[f'rate_{jn}_{s}'] = dict(judge=float(np.mean([float(r['p_yes']) > .5 for r in rr])),
                                         human_strict=float(np.mean([hum[(int(r['item']), s)] == 'yes' for r in rr])))
        it_ = sorted({int(r['item']) for r in rows if (int(r['item']), 'qwen') in hum}); jx = {(int(r['item']), r['system']): float(r['p_yes']) > .5 for r in rows}
        dq = np.array([jx[(i, 'qwen')] - (hum[(i, 'qwen')] == 'yes') for i in it_], float)
        df = np.array([jx[(i, 'lora_mean_cjk')] - (hum[(i, 'lora_mean_cjk')] == 'yes') for i in it_], float)
        diff = dq - df; bs = np.random.default_rng(0).integers(0, len(diff), (10000, len(diff)))
        bm = diff[bs].mean(1)
        res[f'selfpref_{jn}'] = dict(delta=float(diff.mean()), ci_lo=float(np.percentile(bm, 2.5)), ci_hi=float(np.percentile(bm, 97.5)))
        # amendment 6b: differential judge error. A judge's difference between two systems is unbiased if its error (judge - human,
        # strict) does not depend on the system; bootstrap over items of err(x) - err(y) for the comparisons the paper makes
        for x, y, blk in [('lora_mean_cjk', 'unk', 'main'), ('lora_mean_cjk', 'lora_selpinyin', 'main'), ('gm_full_ctx_py', 'mean', 'zerodata')]:
            its = sorted({int(r['item']) for r in rows if (int(r['item']), x) in hum and (int(r['item']), y) in hum and (int(r['item']) > 100) == (blk == 'zerodata')})
            if not its: continue
            ex = np.array([jx[(i, x)] - (hum[(i, x)] == 'yes') for i in its], float); ey = np.array([jx[(i, y)] - (hum[(i, y)] == 'yes') for i in its], float)
            dd = ex - ey; bm2 = dd[np.random.default_rng(1).integers(0, len(dd), (10000, len(dd)))].mean(1)
            res[f'differr_{jn}_{x}_vs_{y}'] = dict(n=len(its), delta=float(dd.mean()), ci_lo=float(np.percentile(bm2, 2.5)), ci_hi=float(np.percentile(bm2, 97.5)))
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith(('test_', 'fleiss', 'kripp', 'calib_qwen_strict_all', 'calib_gemma-2-27b-it_strict_all', 'selfpref'))}, indent=1))


if __name__ == '__main__':
    main()
