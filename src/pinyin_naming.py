"""pinyin_naming.py — Descriptive check on follow-up a (added after the results, not pre-registered): how often the
English side of a teacher pair names the character by its (toneless) pinyin instead of translating it, for the first
ten pairs per character of each teacher file. Writes results/pinyin_naming.json.
Usage: PYTHONPATH=src python src/pinyin_naming.py"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {'defsent': 'llm_teacher_defsent_pairs.jsonl', 'defsentnp': 'llm_teacher_defsentnp_pairs.jsonl', 'usage_qwen': 'llm_teacher_pairs.jsonl', 'usage_gemma': 'llm_teacher_gemma_pairs.jsonl'}


def names_by_pinyin(en, py):
    """True if the toneless pinyin syllable appears as a whole word in the English."""
    return py.lower() in {w.lower() for w in re.findall(r'[A-Za-zü]+', en)}


def main():
    from pypinyin import lazy_pinyin
    out = {}
    for k, f in FILES.items():
        rows = [json.loads(line) for line in open(ROOT / 'data' / f, encoding='utf-8')]
        rows = [r for r in rows if r['rank'] < 10]
        hits = sum(names_by_pinyin(r['en'], lazy_pinyin(r['char'])[0]) for r in rows)
        out[k] = {'pairs': len(rows), 'pinyin_named': hits, 'share': hits / len(rows)}
    json.dump(out, open(ROOT / 'results' / 'pinyin_naming.json', 'w'), indent=1)
    print(out)


if __name__ == '__main__':
    main()
