"""score.py — Score a Zh->En system on the OOV-character benchmark (oov_benchmark_zh_en.jsonl), standalone.

Input: the benchmark file and the system's English outputs, either a text file with one line per benchmark row (same
order, all 1,989 rows) or a JSONL file with {"id": ..., "hyp": ...} per line (any subset of ids).
Metrics (as defined in the paper; targets are those for the characters NLLB-200 cannot read):
  name recovery    share of name targets that appear in the output as an exact, case-sensitive word
  content words    share of content-word targets for which the output contains one of the dictionary glosses as a whole
                   word, case-insensitive, single-word glosses allowing -s/-es/-ed/-d/-ing
Both are also reported for targets seen / unseen in the mined WMT19 training pairs used in the paper.
Usage: python score.py SYSTEM_OUTPUTS [--bench oov_benchmark_zh_en.jsonl]"""
import argparse
import json
import re


def gloss_re(g):
    return re.compile(r'\b' + re.escape(g) + (r'(?:s|es|ed|d|ing)?' if ' ' not in g else '') + r'\b', re.I)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('outputs'); ap.add_argument('--bench', default='oov_benchmark_zh_en.jsonl')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.bench, encoding='utf-8')]
    if a.outputs.endswith('.jsonl'):
        hyp = {d['id']: d['hyp'] for d in (json.loads(l) for l in open(a.outputs, encoding='utf-8'))}
    else:
        lines = open(a.outputs, encoding='utf-8').read().split('\n')
        lines = lines[:-1] if lines and lines[-1] == '' else lines
        assert len(lines) == len(rows), f'expected {len(rows)} lines, got {len(lines)}'
        hyp = {r['id']: h for r, h in zip(rows, lines)}
    res = {k: [0, 0] for k in ['names', 'names_seen', 'names_unseen', 'content', 'content_seen', 'content_unseen']}
    for r in rows:
        if r['id'] not in hyp: continue
        h = hyp[r['id']]
        for t in r['name_targets']:
            ok = bool(re.search(r'\b' + re.escape(t['word']) + r'\b', h))
            for k in ['names', 'names_seen' if t['in_training_pairs'] else 'names_unseen']: res[k][0] += ok; res[k][1] += 1
        for t in r['content_targets']:
            ok = any(gloss_re(g).search(h) for g in t['glosses'])
            for k in ['content', 'content_seen' if t['in_training_pairs'] else 'content_unseen']: res[k][0] += ok; res[k][1] += 1
    for k, (n, d) in res.items():
        print(f'{k:16s} {n:5d} / {d:5d}  {100 * n / d:5.1f}%' if d else f'{k:16s}     -')


if __name__ == '__main__':
    main()
