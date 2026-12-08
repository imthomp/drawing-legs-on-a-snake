"""mono_calib_data.py — Calibration text for follow-up g2 (notes/prereg_llm_monocal.md): ordinary monolingual Chinese
from Chinese Wikipedia (wikimedia/wikipedia 20231101.zh, first shard, file order). Sentences are split after 。！？ and
line breaks and kept if 15-100 characters, already Simplified (OpenCC t2s leaves them unchanged), at least half CJK,
and sharing no 8-character substring with any test-pool sentence. Per split: for each held-out character, the first 3
kept sentences containing it; a sentence is used once per split.
Writes data/mono_calib<split>.jsonl ({char, zh}) and results/mono_calib_stats.json.
Usage: PYTHONPATH=src python src/mono_calib_data.py"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS, PER_CHAR, LCS_MIN, MIN_LEN, MAX_LEN = ['_s1', '_s2'], 3, 8, 15, 100
SHARD = '20231101.zh/train-00000-of-00006.parquet'


def is_cjk(c):
    return '一' <= c <= '鿿' or '㐀' <= c <= '䶿'


def sentences(text):
    """Sentences of an article: split after 。！？ and at line breaks, stripped, empty ones dropped."""
    return [s.strip() for s in re.split(r'(?<=[。！？])|\n', text) if s and s.strip()]


def ngrams(s, n=LCS_MIN):
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def keep(s, simplified, test_grams):
    """The pre-registered sentence filter."""
    return (MIN_LEN <= len(s) <= MAX_LEN and 2 * sum(map(is_cjk, s)) >= len(s) and simplified(s) == s
            and not (ngrams(s) & test_grams))


def select(stream, H, per_char=PER_CHAR):
    """For each character of H, the first per_char sentences of the (already filtered) stream that contain it; each
    sentence is used once. Returns [{char, zh}] in character order."""
    got, used = {c: [] for c in sorted(H)}, set()
    need = set(H)
    for s in stream:
        if not need:
            break
        if s in used:
            continue
        for c in sorted(set(s) & need):
            got[c].append(s); used.add(s)
            if len(got[c]) == per_char:
                need.discard(c)
            break
    return [{'char': c, 'zh': s} for c in sorted(got) for s in got[c]]


def main():
    import opencc
    import pandas as pd
    from huggingface_hub import hf_hub_download

    import unk_embedding_init as U
    t2s = opencc.OpenCC('t2s').convert
    test_grams = set().union(*(ngrams(z) for z in U.load_heldout().zh))
    df = pd.read_parquet(hf_hub_download('wikimedia/wikipedia', SHARD, repo_type='dataset'), columns=['text'])
    Hs = {sp: set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_nllb-600M{sp}.json'))['heldout_chars']) for sp in SPLITS}
    allH = set().union(*Hs.values())

    def stream():  # filtered sentences that contain at least one held-out character of either split
        for text in df.text:
            for s in sentences(text):
                if set(s) & allH and keep(s, t2s, test_grams):
                    yield s
    pool = []
    for s in stream():  # materialize only as far as needed: stop once both splits are filled
        pool.append(s)
        if len(pool) % 20000 == 0:
            done = all(len(select(pool, H)) == PER_CHAR * len(H) for H in Hs.values())
            print(len(pool), 'sentences', flush=True)
            if done:
                break
    stats = {'shard': SHARD, 'pool_sentences': len(pool), 'splits': {}}
    for sp, H in Hs.items():
        rows = select(pool, H)
        with open(ROOT / 'data' / f'mono_calib{sp}.jsonl', 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        per = {c: sum(r['char'] == c for r in rows) for c in H}
        stats['splits'][sp] = {'sentences': len(rows), 'chars_covered': sum(v > 0 for v in per.values()),
                               'chars_full': sum(v == PER_CHAR for v in per.values()), 'heldout': len(H)}
    json.dump(stats, open(ROOT / 'results' / 'mono_calib_stats.json', 'w'), indent=1)
    print(stats)


if __name__ == '__main__':
    main()
