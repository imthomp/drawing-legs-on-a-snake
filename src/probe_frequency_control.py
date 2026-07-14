"""
probe_frequency_control.py — Rules out the frequency-confound objection.

Objection: "17.4% radical probe accuracy might just reflect that frequent characters
cluster within a small set of high-frequency radicals. A model that memorized
character frequency would score similarly."

Two controls:
  1. Frequency-only baseline probe: train logistic regression using ONLY
     log(character_frequency) as a 1-D feature. If this matches 17.4%, the
     claim is trivial. If it's near chance, 17.4% is genuinely about structure.

  2. Frequency-stratified accuracy: split characters into quintiles by WMT19
     frequency, report probe accuracy within each quintile. If accuracy is
     consistent across rare and frequent characters, frequency is not the driver.

Uses the saved NPZ files from probe_radicals.py — no GPU needed.

Output: results/probing/frequency_control_results.csv
"""
import os
os.environ.update({'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1'})

from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR     = PROJECT_DIR / 'results' / 'probing'


def load_radical_map():
    path = PROJECT_DIR / 'data' / 'kRSUnicode.txt'
    radical_map = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) != 3 or parts[1] != 'kRSUnicode':
                continue
            try:
                cp = int(parts[0][2:], 16)
                if not (0x4E00 <= cp <= 0x9FFF):
                    continue
                rs_clean = parts[2].split()[0].replace("'", "")
                radical  = int(rs_clean.split('.')[0])
                char     = chr(cp)
                if char not in radical_map:
                    radical_map[char] = radical
            except (ValueError, IndexError):
                continue
    return radical_map


def get_wmt19_freq(chars_set):
    from datasets import load_dataset
    ds   = load_dataset('wmt19', 'zh-en', split='train[:50000]')
    freq = Counter()
    for ex in ds:
        for ch in ex['translation']['zh']:
            if ch in chars_set:
                freq[ch] += 1
    return freq


def _fit_fold(args):
    X_tr, X_te, y_tr, y_te = args
    sc  = StandardScaler()
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=42, solver='lbfgs')
    clf.fit(sc.fit_transform(X_tr), y_tr)
    return accuracy_score(y_te, clf.predict(sc.transform(X_te)))


def cv_probe(X, y, n_splits=5):
    skf   = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = [(X[tr], X[te], y[tr], y[te]) for tr, te in skf.split(X, y)]
    accs  = Parallel(n_jobs=-1)(delayed(_fit_fold)(f) for f in folds)
    return float(np.mean(accs)), float(np.std(accs))


def main():
    radical_map = load_radical_map()

    records = []

    for model_key in ['opus-mt', 'nllb-600M']:
        print(f"\n{'='*60}\nModel: {model_key}\n{'='*60}")

        npz   = np.load(OUT_DIR / f'radical_reps_{model_key}.npz', allow_pickle=True)
        reps  = npz['reps']
        chars = list(npz['chars'])

        le     = LabelEncoder()
        y      = le.fit_transform([radical_map[c] for c in chars])
        chance = 1.0 / len(np.unique(y))
        print(f"  {len(chars)} chars, {len(np.unique(y))} radicals, chance={chance:.4f}")

        # ── 1. Full probe (baseline, already known) ──────────────────────────
        full_acc, full_std = cv_probe(reps, y)
        print(f"  Full probe:       {full_acc:.4f} ± {full_std:.4f}")

        # ── 2. Frequency-only probe ──────────────────────────────────────────
        freq = get_wmt19_freq(set(chars))
        freq_vals = np.array([np.log1p(freq.get(c, 0)) for c in chars]).reshape(-1, 1)
        freq_acc, freq_std = cv_probe(freq_vals, y)
        print(f"  Freq-only probe:  {freq_acc:.4f} ± {freq_std:.4f}  "
              f"(Δ vs full: {full_acc - freq_acc:+.4f})")

        # ── 3. Frequency-stratified accuracy ─────────────────────────────────
        freq_arr = np.array([freq.get(c, 0) for c in chars])
        quintile_labels = pd.qcut(freq_arr, q=5, labels=['Q1\n(rarest)', 'Q2', 'Q3', 'Q4', 'Q5\n(most freq)'])

        print(f"\n  Frequency-stratified probe accuracy:")
        for q in ['Q1\n(rarest)', 'Q2', 'Q3', 'Q4', 'Q5\n(most freq)']:
            mask = (quintile_labels == q)
            if mask.sum() < 50:
                continue
            X_q, y_q = reps[mask], y[mask]
            # Need enough classes for stratified CV — use plain CV if needed
            try:
                acc_q, std_q = cv_probe(X_q, y_q)
            except ValueError:
                acc_q, std_q = float('nan'), float('nan')
            label = q.replace('\n', '')
            print(f"    {label:20s}  n={mask.sum():4d}  acc={acc_q:.4f} ± {std_q:.4f}")
            records.append(dict(
                model=model_key, analysis='stratified',
                quintile=label, n=int(mask.sum()),
                probe_acc=round(acc_q, 4), probe_std=round(std_q, 4),
                chance=round(chance, 4),
            ))

        records.append(dict(
            model=model_key, analysis='full',
            quintile='all', n=len(chars),
            probe_acc=round(full_acc, 4), probe_std=round(full_std, 4),
            chance=round(chance, 4),
        ))
        records.append(dict(
            model=model_key, analysis='freq_only',
            quintile='all', n=len(chars),
            probe_acc=round(freq_acc, 4), probe_std=round(freq_std, 4),
            chance=round(chance, 4),
        ))

    df = pd.DataFrame(records)
    out = OUT_DIR / 'frequency_control_results.csv'
    df.to_csv(out, index=False)
    print(f"\n✓ Saved {out}")
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
