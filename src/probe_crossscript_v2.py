"""
probe_crossscript_v2.py — Corrected cross-script radical probe (replaces probe_crossscript.py).

Fixes / additions (audit 2026-09-29):
  - Deterministic partitions (v1 sliced Python sets, whose order changes with hash randomization).
  - Baselines: majority class and scrambled-label probe, not only uniform 1/#classes.
  - TRANSFER test (v1 never tested generalization): probe trained on the Chinese partition,
    evaluated on disjoint Japanese-/Korean-exclusive characters.
  - Reports the fraction of characters each tokenizer maps to [UNK].
Output: results/probing/crossscript_probe_v2.csv
"""
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODELS = {'mBERT': 'bert-base-multilingual-cased', 'XLM-R-L': 'xlm-roberta-large'}
N_PROBE, MIN_PER_RADICAL, SEED = 1500, 3, 42


def radical_map():
    rm = {}
    for line in open(ROOT / 'data' / 'kRSUnicode.txt'):
        p = line.strip().split('\t')
        if len(p) == 3 and p[1] == 'kRSUnicode':
            cp = int(p[0][2:], 16)
            if 0x4E00 <= cp <= 0x9FFF and chr(cp) not in rm:
                rm[chr(cp)] = int(p[2].split()[0].replace("'", '').split('.')[0])
    return rm


def language_sets():
    ja, ko = set(), set()
    with zipfile.ZipFile(ROOT / 'data' / 'Unihan.zip') as z:
        for line in z.open('Unihan_Readings.txt'):
            p = line.decode('utf-8').strip().split('\t')
            if len(p) >= 3 and p[0].startswith('U+'):
                (ja if p[1] == 'kJapaneseOn' else ko if p[1] == 'kKorean' else set()).add(chr(int(p[0][2:], 16)))
    return ja, ko


def sample(chars, n):
    chars = sorted(chars)  # deterministic, then seeded shuffle (codepoint order ~ radical order!)
    return list(np.random.default_rng(SEED).permutation(chars)[:n])


def reps(chars, mid, device):
    tok, model = AutoTokenizer.from_pretrained(mid), AutoModel.from_pretrained(mid).to(device).eval()
    out, unk = [], []
    for i in range(0, len(chars), 128):
        enc = tok(chars[i:i + 128], return_tensors='pt', padding=True).to(device)
        unk.extend((enc['input_ids'] == tok.unk_token_id).any(1).cpu().tolist())
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        m = enc['attention_mask'].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.vstack(out), np.array(unk)


def fit_eval(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(Xtr), ytr)
    return float((clf.predict(sc.transform(Xte)) == yte).mean())


def cv(X, y, scramble=False):
    y = np.random.default_rng(SEED).permutation(y) if scramble else y
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    accs = [fit_eval(X[a], y[a], X[b], y[b]) for a, b in skf.split(X, y)]
    return float(np.mean(accs)), float(np.std(accs))


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rm = radical_map()
    ja, ko = language_sets()
    ds = load_dataset('wmt19', 'zh-en', split='train[:50000]')
    zf = Counter(ch for ex in ds for ch in ex['translation']['zh'] if ch in rm)
    top3000 = {c for c, _ in zf.most_common(3000)}
    parts = {
        'Chinese': [c for c, _ in zf.most_common(N_PROBE)],
        'Japanese-all': sample({c for c in ja if c in rm}, N_PROBE),
        'Japanese-excl': sample({c for c in ja if c in rm and c not in top3000}, N_PROBE),
        'Korean-all': sample({c for c in ko if c in rm}, N_PROBE),
        'Korean-excl': sample({c for c in ko if c in rm and c not in top3000}, N_PROBE),
    }
    for k in parts:  # keep radicals with enough members for 5-fold CV
        cnt = Counter(rm[c] for c in parts[k])
        parts[k] = [c for c in parts[k] if cnt[rm[c]] >= MIN_PER_RADICAL]
    rows = []
    for mname, mid in MODELS.items():
        R = {k: reps(v, mid, device) for k, v in parts.items()}
        Xzh, yzh = R['Chinese'][0], np.array([rm[c] for c in parts['Chinese']])
        for k, chars in parts.items():
            X, unk_mask = R[k]
            unk = float(unk_mask.mean())
            y = np.array([rm[c] for c in chars])
            acc, sd = cv(X, y)
            scr, _ = cv(X, y, scramble=True)
            row = dict(model=mname, partition=k, n_chars=len(chars), n_radicals=len(set(y)),
                       unk_frac=unk, uniform=1 / len(set(y)), majority=Counter(y).most_common(1)[0][1] / len(y),
                       probe_acc=acc, probe_sd=sd, scrambled_acc=scr)
            if k != 'Chinese':  # transfer: train on Chinese chars, test on this disjoint partition
                keep = np.isin(y, yzh) & ~np.isin(np.array(chars), parts['Chinese'])
                row['transfer_n'] = int(keep.sum())
                row['transfer_acc'] = fit_eval(Xzh, yzh, X[keep], y[keep])
                row['transfer_scrambled'] = fit_eval(Xzh, np.random.default_rng(SEED).permutation(yzh), X[keep], y[keep])
                row['transfer_majority'] = float((y[keep] == Counter(yzh).most_common(1)[0][0]).mean())
                # same, restricted to characters the tokenizer knows (UNK chars share one vector)
                kk = keep & ~unk_mask
                row['transfer_known_n'] = int(kk.sum())
                row['transfer_known_acc'] = fit_eval(Xzh, yzh, X[kk], y[kk])
                row['transfer_known_scrambled'] = fit_eval(Xzh, np.random.default_rng(SEED).permutation(yzh), X[kk], y[kk])
                row['transfer_known_majority'] = float((y[kk] == Counter(yzh).most_common(1)[0][0]).mean())
            known = ~unk_mask
            cnt = Counter(y[known])
            ok = known & np.array([cnt[v] >= MIN_PER_RADICAL for v in y])
            row['known_n'] = int(ok.sum())
            row['known_majority'] = Counter(y[ok]).most_common(1)[0][1] / max(ok.sum(), 1)
            row['known_probe_acc'] = cv(X[ok], y[ok])[0]
            row['known_scrambled'] = cv(X[ok], y[ok], scramble=True)[0]
            rows.append(row)
            print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / 'results' / 'probing' / 'crossscript_probe_v2b.csv', index=False)
    print(df.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
