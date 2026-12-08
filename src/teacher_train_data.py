"""teacher_train_data.py — Training set for the LLM-teacher pilot (notes/prereg_llm_teacher.md): the zero-data set of a
split (held-out characters removed) plus the first n kept LLM-written pairs of each of that split's held-out characters.
Output: data/unk_train_pairs_k50_zs_<model><sfx>_<name><n>.jsonl. Usage: python src/teacher_train_data.py MODEL SFX N [PAIRS_FILE NAME [START]]
START (default 0) takes ranks START..START+N-1 instead of the first N (follow-up c: examples 11-20 alone)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build(model, sfx, n, pairs_file='llm_teacher_pairs.jsonl', name='synth', start=0):
    H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{model}{sfx}.json'))['heldout_chars'])
    base = [json.loads(l) for l in open(ROOT / 'data' / f'unk_train_pairs_k50_zs_{model}{sfx}.jsonl', encoding='utf-8')]
    syn = [json.loads(l) for l in open(ROOT / 'data' / pairs_file, encoding='utf-8')]
    add = [{'zh': p['zh'], 'en': p['en']} for p in syn if p['char'] in H and start <= p['rank'] < start + n]
    out = ROOT / 'data' / f'unk_train_pairs_k50_zs_{model}{sfx}_{name}{n}.jsonl'
    with open(out, 'w', encoding='utf-8') as f:
        for p in base + add:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    covered = len({p['char'] for p in syn if p['char'] in H and start <= p['rank'] < start + n})
    print(f'{out.name}: {len(base)} zero-data pairs + {len(add)} synthetic ({covered}/{len(H)} held-out chars covered)')
    return out


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2], int(sys.argv[3]), *sys.argv[4:6], *map(int, sys.argv[6:7]))
