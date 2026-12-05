"""hinge_check.py — Do standard MT metrics lead to different decisions than word-level evaluation on the sentences
NLLB-3.3B cannot read? Pre-registered in notes/hinge_check_prereg.md. Existing outputs only (no new runs).

Per sentence (1,914 NLLB-3.3B-affected held-out sentences): COMET-22 (from the prediction files), MetricX-24 where
computed (negated so higher is better), the Qwen and Gemma judges (P(yes) > 0.5), and the benchmark's name and
content-word targets scored with release/score.py's rules.
  1. pairwise decisions over the NLLB remedies: paired bootstrap over sentences (2,000 resamples), Holm within measure
  2. Kendall tau between each measure's system ranking and each judge's (NLLB remedies; all systems)
  3. segment level: AUC of COMET/MetricX for judge-correct vs judge-wrong within each system; for sentences the fix
     repairs (untouched judged wrong, fix judged right), the share where the metric also prefers the fix
Writes results/hinge_check.json and results/hinge_check_pairs.csv.
Usage: PYTHONPATH=src:. .venv/bin/python src/hinge_check.py"""
import glob
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from release.score import gloss_re

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
M = 'nllb-3.3B'
NLLB = ['unk', 'lora_unk', 'selpinyin', 'lora_selpinyin', 'lora_selrad', 'lora_compemb', 'mean_cjk', 'lora_mean_cjk',
        'selgloss', 'lora_selgloss', 'selvariant', 'lora_selvariant']
LLM = ['qwen05', 'qwen15', 'qwen3', 'qwen']
B = 2000


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); out[i] = run
    return out


def final_preds(cond):
    fs = glob.glob(str(R / 'unk_v3' / M / f'{cond}_heldout_affected_step*.json'))
    return json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))))


def load():
    import unk_embedding_init as U
    from transformers import AutoTokenizer
    cfg = U.MODELS[M]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    held = U.load_heldout(); df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    bench = {json.loads(l)['source']: json.loads(l) for l in open(ROOT / 'release' / 'oov_benchmark_zh_en.jsonl', encoding='utf-8')}
    rows = [bench.get(z) for z in df.zh]
    systems = NLLB + LLM
    S = {}
    judge = {}
    for jt, J in [('', 'qwen'), ('_gemma-2-27b-it', 'gemma')]:
        it = pd.DataFrame([json.loads(l) for l in open(R / f'judge_main_items_{M}{jt}.jsonl')])
        judge[J] = {s: (g.sort_values('idx').p_yes.values > .5).astype(float) for s, g in it.groupby('system')}
    for s in systems:
        d = final_preds(s); assert len(d['predictions']) == len(df), s
        hyp = d['predictions']
        nh, nt, ch, ct = (np.zeros(len(df)) for _ in range(4))
        for k, (r, h) in enumerate(zip(rows, hyp)):
            if r is None: continue
            for t in r['name_targets']:
                nt[k] += 1; nh[k] += bool(re.search(r'\b' + re.escape(t['word']) + r'\b', h))
            for t in r['content_targets']:
                ct[k] += 1; ch[k] += any(gloss_re(g).search(h) for g in t['glosses'])
        mx = R / 'unk_v3' / M / f'{s}_heldout_affected_metricx.json'
        S[s] = dict(comet=np.array(d['comet_scores'], float), judge_qwen=judge['qwen'][s], judge_gemma=judge['gemma'][s],
                    names=(nh, nt), content=(ch, ct),
                    metricx=-np.array(json.load(open(mx))['metricx24'], float) if mx.exists() else None)
    return df, S, sum(r is not None for r in rows)


def stat(v):
    """Mean of a per-sentence measure, or a ratio (hits, totals) for targets."""
    return v[0].sum() / max(v[1].sum(), 1) if isinstance(v, tuple) else v.mean()


def boot_diff(a, b, idx):
    if isinstance(a, tuple):
        return (a[0][idx].sum(1) / np.maximum(a[1][idx].sum(1), 1)) - (b[0][idx].sum(1) / np.maximum(b[1][idx].sum(1), 1))
    return a[idx].mean(1) - b[idx].mean(1)


def main():
    df, S, n_bench = load()
    n = len(df); idx = np.random.default_rng(0).integers(0, n, (B, n))
    measures = ['comet', 'metricx', 'judge_qwen', 'judge_gemma', 'names', 'content']
    pairs = []
    for meas in measures:
        sys_ = [s for s in NLLB if S[s][meas] is not None]
        rows = []
        for a, b in combinations(sys_, 2):
            d = stat(S[a][meas]) - stat(S[b][meas]); bd = boot_diff(S[a][meas], S[b][meas], idx)
            p = float(min(1, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
            rows.append(dict(measure=meas, a=a, b=b, diff=float(d), p=p))
        for r, ph in zip(rows, holm(np.array([r['p'] for r in rows]))):
            r['p_holm'] = float(ph); r['sig'] = bool(ph < .05)
        pairs += rows
    P = pd.DataFrame(pairs); P.to_csv(R / 'hinge_check_pairs.csv', index=False)

    def verdict(meas):
        m = P[P.measure == meas].set_index(['a', 'b']); q = P[P.measure == 'judge_qwen'].set_index(['a', 'b']); g = P[P.measure == 'judge_gemma'].set_index(['a', 'b'])
        both = [k for k in m.index if q.loc[k, 'sig'] and g.loc[k, 'sig'] and np.sign(q.loc[k, 'diff']) == np.sign(g.loc[k, 'diff'])]
        reversals = [dict(a=k[0], b=k[1], metric_diff=float(m.loc[k, 'diff']), judge_qwen_diff=float(q.loc[k, 'diff']), judge_gemma_diff=float(g.loc[k, 'diff']))
                     for k in both if m.loc[k, 'sig'] and np.sign(m.loc[k, 'diff']) != np.sign(q.loc[k, 'diff'])]
        caught = sum(bool(m.loc[k, 'sig']) and np.sign(m.loc[k, 'diff']) == np.sign(q.loc[k, 'diff']) for k in both)
        return dict(pairs=int(len(m)), judge_significant_pairs=len(both), metric_significant_same_direction=int(caught),
                    share_caught=(caught / len(both)) if both else None, significant_reversals=reversals)

    out = {'n_sentences': n, 'n_with_benchmark_targets': n_bench, 'decisions': {m: verdict(m) for m in ['comet', 'metricx', 'names', 'content']}}
    taus = {}
    for group, sys_all in [('nllb_remedies', NLLB), ('all_systems', NLLB + LLM)]:
        for meas in ['comet', 'metricx', 'names', 'content']:
            sys_ = [s for s in sys_all if S[s][meas] is not None]
            for J in ['judge_qwen', 'judge_gemma']:
                t = kendalltau([stat(S[s][meas]) for s in sys_], [stat(S[s][J]) for s in sys_])
                taus[f'{group}|{meas}|{J}'] = dict(tau=float(t.statistic), p=float(t.pvalue), n_systems=len(sys_))
    out['kendall_tau'] = taus
    seg = {}
    for meas in ['comet', 'metricx']:
        aucs = [roc_auc_score(S[s]['judge_qwen'], S[s][meas]) for s in NLLB + LLM if S[s][meas] is not None and 0 < S[s]['judge_qwen'].mean() < 1]
        seg[f'{meas}_auc_median'] = float(np.median(aucs)); seg[f'{meas}_auc_range'] = [float(min(aucs)), float(max(aucs))]
        rep = (S['unk']['judge_qwen'] == 0) & (S['lora_mean_cjk']['judge_qwen'] == 1)
        brk = (S['unk']['judge_qwen'] == 1) & (S['lora_mean_cjk']['judge_qwen'] == 0)
        if S['unk'][meas] is not None and S['lora_mean_cjk'][meas] is not None:
            dm = S['lora_mean_cjk'][meas] - S['unk'][meas]
            seg[f'{meas}_prefers_fix_on_repaired'] = float((dm[rep] > 0).mean()); seg[f'{meas}_prefers_fix_on_broken'] = float((dm[brk] > 0).mean())
            seg[f'{meas}_prefers_fix_elsewhere'] = float((dm[~rep & ~brk] > 0).mean())
        seg['n_repaired'] = int(rep.sum()); seg['n_broken'] = int(brk.sum())
    out['segment'] = seg
    out['system_means'] = {s: {m: (None if S[s][m] is None else float(stat(S[s][m]))) for m in measures} for s in NLLB + LLM}
    json.dump(out, open(R / 'hinge_check.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'system_means'}, indent=1)[:6000])


if __name__ == '__main__':
    main()
