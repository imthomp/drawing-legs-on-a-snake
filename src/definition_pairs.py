"""definition_pairs.py — The dictionary entry through the training path (notes/prereg_review_experiments.md, B):
pairs (the character alone -> one CC-CEDICT sense), cycling through its senses up to n pairs, for every held-out
character of the given splits; characters without an entry get none. Output: data/definition_pairs.jsonl in the teacher
pairs' format ({char, rank, zh, en}), so src/teacher_train_data.py can build training sets from it.
Usage: PYTHONPATH=src python src/definition_pairs.py [--n 10] [--splits _s1 _s2]"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def definition_pairs(ch, senses, n):
    """n pairs (ch -> sense), cycling through the senses in dictionary order; [] if there are none."""
    return [{'char': ch, 'rank': r, 'zh': ch, 'en': senses[r % len(senses)]} for r in range(n)] if senses else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=10); ap.add_argument('--splits', nargs='+', default=['_s1', '_s2']); a = ap.parse_args()
    import content_words as CW
    from llm_teacher_data import heldout_chars
    ced = CW.load_cedict()
    rows = [p for c in heldout_chars(a.splits) for p in definition_pairs(c, ced.get(c, []), a.n)]
    with open(ROOT / 'data' / 'definition_pairs.jsonl', 'w', encoding='utf-8') as f:
        for p in rows:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(len(rows), 'pairs for', len({p['char'] for p in rows}), 'characters')


if __name__ == '__main__':
    main()
