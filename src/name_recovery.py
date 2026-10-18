"""
name_recovery.py — Targeted measure for the unknown-character fix: are names containing unknown characters translated?

For each held-out affected sentence and each character the model maps to <unk>: take the character's pinyin
readings (toneless, all heteronyms); a reference *target* is a capitalized reference word whose lowercase form
contains one of those syllables (e.g. 赣 -> 'gan' -> "Gannan"). A system *recovers* a target if that exact word
(case-sensitive, word boundary) appears in its output. Items with no target are skipped (the measure only covers
transliterated names/places, which is where an unreadable character must be recovered verbatim).
Paired comparison across systems on the same targets: bootstrap over sentences.
Output: results/name_recovery.csv
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import norm
import pandas as pd
from pypinyin import Style, pinyin
from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results' / 'unk_v3'
CONDS = ['unk', 'lora_unk', 'mean_cjk', 'lora_mean_cjk', 'lora_comp_nbrs', 'selrad', 'selradknown', 'lora_selrad', 'selpinyin', 'lora_selpinyin', 'lora_compemb', 'qwen', 'lora_pinyin_str', 'lora_pinyin_shuf', 'lora_mean_pinyin', 'selgloss', 'lora_selgloss', 'selvariant', 'lora_selvariant']  # selrad*: selective_heldout.py; lora_selrad: train_unk_embeddings --decompose


def final(model, cond):
    fs = glob.glob(str(R / model / f'{cond}_heldout_affected_step*.json'))
    if not fs:
        return None
    return json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1)))))['predictions']


SYLLABLES = None


def pinyin_segmentations(word):
    """All ways to split a lowercase word into pinyin syllables (romanized-name check)."""
    @__import__('functools').lru_cache(None)
    def seg(i):
        if i == len(word):
            return [[]]
        out = []
        for j in range(i + 1, min(len(word), i + 6) + 1):
            if word[i:j] in SYLLABLES:
                out += [[word[i:j]] + rest for rest in seg(j)]
        return out
    return seg(0)


def targets(sentence, ref, unknown):
    """Capitalized reference words that are fully pinyin-segmentable with a syllable equal to an unknown char's reading."""
    global SYLLABLES
    if SYLLABLES is None:
        SYLLABLES = {re.sub(r'[^a-z]', '', p) for c in U.cjk_range() for p in pinyin(c, style=Style.NORMAL, heteronym=True)[0]} - {''}
    words = set(re.findall(r"\b[A-Z][a-z]+\b", ref))
    out = set()
    for ch in set(sentence) & unknown:
        syl = {re.sub(r'[^a-z]', '', p) for p in pinyin(ch, style=Style.NORMAL, heteronym=True)[0]} - {''}
        out |= {w for w in words if any(syl & set(sg) for sg in pinyin_segmentations(w.lower()))}
    return out


def main():
    held = U.load_heldout()
    rows = []
    for mdir in sorted(p for p in R.iterdir() if p.is_dir()):
        m = mdir.name
        cfg = U.MODELS[m]
        tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
        df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
        T = [targets(z, e, unknown) for z, e in zip(df.zh, df.en)]
        idx = [i for i, t in enumerate(T) if t]
        preds = {c: final(m, c) for c in CONDS}
        preds = {c: p for c, p in preds.items() if p is not None}
        for c, p in preds.items():
            assert len(p) == len(df), (m, c, len(p), len(df))
        hits = {c: np.array([sum(bool(re.search(rf'\b{re.escape(w)}\b', p[i])) for w in T[i]) for i in idx]) for c, p in preds.items()}
        tot = np.array([len(T[i]) for i in idx])
        rng = np.random.default_rng(0)
        bi = rng.integers(0, len(idx), (10_000, len(idx)))
        for c in preds:
            row = dict(model=m, cond=c, n_sentences=len(idx), n_targets=int(tot.sum()),
                       recovered=int(hits[c].sum()), rate=float(hits[c].sum() / tot.sum()))
            for ref in ['unk', 'lora_unk', 'lora_mean_cjk', 'mean_cjk', 'selrad', 'lora_selrad', 'selpinyin', 'lora_selpinyin', 'lora_compemb', 'qwen']:
                if ref in preds and ref != c:
                    d = (hits[c] - hits[ref])
                    bm = d[bi].sum(1) / tot[bi].sum(1)
                    row[f'd_vs_{ref}'] = float(d.sum() / tot.sum())
                    # two-sided p from the bootstrap SE (normal approx.), not floored at 1/B (see analyze_unk_v3.py)
                    row[f'p_vs_{ref}'] = float(2 * norm.sf(abs(row[f'd_vs_{ref}']) / bm.std(ddof=1))) if bm.std() > 0 else 1.0
            rows.append(row)
        print(m, {c: f"{hits[c].sum()}/{tot.sum()}" for c in preds}, flush=True)
    out = pd.DataFrame(rows)
    from analyze_v8 import holm  # Holm over every name-recovery contrast (all models, refs)
    pc = [c for c in out.columns if c.startswith('p_vs_')]
    flat = [(i, c) for c in pc for i in out.index if pd.notna(out.at[i, c])]
    adj = holm(np.array([out.at[i, c] for i, c in flat]))
    for (i, c), a in zip(flat, adj):
        out.at[i, c.replace('p_vs_', 'p_holm_vs_')] = a
    out.to_csv(ROOT / 'results' / 'name_recovery.csv', index=False)
    pd.set_option('display.width', 220)
    print(out.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
