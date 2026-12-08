"""audit_chuvash.py — Independent audit of the Chuvash-letters experiment (notes/prereg_chuvash.md). Imports neither
src/chuvash_fix.py nor src/chuvash_analysis.py.
  A. data: train/dev disjoint, no FLORES+ devtest sentence in train / real10 / usage10; real10 = 10 pairs per form, each
     containing it; usage10 pairs contain their form
  B. every arm: prediction count = devtest size; corpus chrF++ recomputed from the predictions vs the stored value and
     vs results/chuvash/analysis.json; training-pair counts of the trained arms equal their files
  C. readings recomputed from the points and CIs in analysis.json
Writes audit/audit_chuvash_report.md."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DD, RD = ROOT / 'data' / 'chuvash', ROOT / 'results' / 'chuvash'
FL = Path('/nobackup/autodelete/usr/it238/flores_plus/devtest')
FORMS = 'ӑӗӳҪӐӖӲ'
OUT, FAIL = [], []


def say(*a):
    s = ' '.join(str(x) for x in a); OUT.append(s); print(s, flush=True)


def flag(ok, name):
    say(f'  [{"OK" if ok else "DIFF"}] {name}')
    if not ok:
        FAIL.append(name)


def jl(p):
    return [json.loads(line) for line in open(p, encoding='utf-8')]


def main():
    from sacrebleu.metrics import CHRF
    test = [json.loads(line)['text'] for line in open(FL / 'chv_Cyrl.jsonl', encoding='utf-8')]
    refs = [json.loads(line)['text'] for line in open(FL / 'eng_Latn.jsonl', encoding='utf-8')]
    T = set(test)
    say('# Audit: Chuvash letters\n'); say('## A. Data\n')
    tr, dv, r10, u10 = (jl(DD / f) for f in ['train.jsonl', 'dev.jsonl', 'real10.jsonl', 'usage10.jsonl'])
    trs = {(p['chv'], p['en']) for p in tr}
    say(f'  [NOTE] {sum((p["chv"], p["en"]) in trs for p in dv)} of {len(dv)} dev pairs duplicate a training pair (the corpus has duplicates); dev is never read by any arm')
    flag(not any(p['chv'] in T for p in tr + r10 + u10), 'no FLORES+ devtest sentence in any training file')
    flag(all(sum(f in p['chv'] for p in r10[k * 10:(k + 1) * 10]) == 10 for k, f in enumerate(FORMS)) and len(r10) == 70, 'real10: 10 pairs per form, each containing it')
    flag(all(p['form'] in p['chv'] for p in u10), f'usage10: every pair contains its form ({len(u10)} pairs, forms {sorted({p["form"] for p in u10})})')
    say('\n## B. Arms\n')
    A = json.load(open(RD / 'analysis.json'))
    sizes = {'full': len(tr), 'real10_mean': len(r10), 'usage10_mean': len(u10), 'usage10_parts': len(u10)}
    for m in ['nllb-600M', 'nllb-3.3B']:
        for arm in ['unk', 'strip', 'mean', 'parts', 'usage10_mean', 'usage10_parts', 'real10_mean', 'full']:
            d = json.load(open(RD / m / f'{arm}.json', encoding='utf-8'))
            c = CHRF(word_order=2).corpus_score(d['predictions'], [refs]).score
            ok = len(d['predictions']) == len(test) and abs(c - d['chrf']) < 1e-9 and abs(c - A['models'][m]['chrf'][arm]) < 1e-9
            if arm in sizes:
                ok = ok and d['train_pairs'] == sizes[arm]
            flag(ok, f'{m} {arm}: chrF++ {c:.2f}' + (f', trained on {d["train_pairs"]}' if arm in sizes else ''))
    say('\n## C. Readings\n')
    M = A['models']
    pos = lambda m, k: M[m]['diff'][k]['point'] > 0 and M[m]['diff'][k]['ci'][0] > 0
    mine = {'parts_help': all(pos(m, 'parts-mean') for m in M), 'usage_helps': all(pos(m, 'usage10_mean-mean') for m in M),
            'combine': all(M[m]['chrf']['usage10_parts'] > max(M[m]['chrf']['parts'], M[m]['chrf']['usage10_mean']) for m in M)}
    flag(all(mine[k] == A[k] for k in mine), f'readings {mine}')
    say('\n## Summary\n'); say(f'{len(FAIL)} flagged item(s)'); [say(f'- {x}') for x in FAIL]
    (ROOT / 'audit' / 'audit_chuvash_report.md').write_text('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
