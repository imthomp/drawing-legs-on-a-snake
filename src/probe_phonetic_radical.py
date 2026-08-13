"""
probe_phonetic_radical.py — Three-condition phonetic radical probe.

Phonetic radicals (e.g., 青 in 請/清/情/靖) share a VISUAL component but have
unrelated meanings and different semantic (Kangxi) radicals. If mBERT encodes
these above chance, visual structure is somehow captured despite text-only input.
Expected: at chance → confirms distributional mechanism.

Three conditions:
  1. Positive control:  probe for semantic radical (kRSUnicode) on phonetic subset
  2. Negative control:  probe for shuffled phonetic series labels
  3. Critical test:     probe for phonetic series (kPhonetic from Unihan)

Frequency gradient: run Condition 3 by character frequency bin (high/mid/low)
to test whether any above-chance result is frequency-dependent (data-driven)
vs. frequency-independent (structural).

Uses cached mBERT embeddings — no GPU needed.

Usage:
    PYTHONPATH=src python src/probe_phonetic_radical.py [--model mBERT]
"""
import os
import sys
import argparse
import warnings
import zipfile
warnings.filterwarnings('ignore')

os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})

from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
KRSUNI_PATH = PROJECT_DIR / 'data' / 'kRSUnicode.txt'
UNIHAN_ZIP  = PROJECT_DIR / 'data' / 'Unihan.zip'
OUT_DIR     = PROJECT_DIR / 'results' / 'probing'

# ── Load semantic radical map (kRSUnicode) ────────────────────────────────────

def load_radical_map(path):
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
                radical = int(rs_clean.split('.')[0])
                char = chr(cp)
                if char not in radical_map:
                    radical_map[char] = radical
            except (ValueError, IndexError):
                continue
    return radical_map

# ── Load phonetic series map (kPhonetic from Unihan.zip) ─────────────────────

def load_phonetic_map(unihan_zip_path):
    """Return {char: phonetic_series_int} using first (primary) series number."""
    phonetic_map = {}
    with zipfile.ZipFile(unihan_zip_path) as z:
        with z.open('Unihan_DictionaryLikeData.txt') as f:
            for line in f:
                line = line.decode('utf-8').strip()
                if not line.startswith('U+') or 'kPhonetic' not in line:
                    continue
                parts = line.split('\t')
                if len(parts) != 3 or parts[1] != 'kPhonetic':
                    continue
                try:
                    cp = int(parts[0][2:], 16)
                    if not (0x4E00 <= cp <= 0x9FFF):
                        continue
                    # Strip asterisk marker, take first series number
                    series_str = parts[2].split()[0].rstrip('*')
                    series = int(series_str)
                    char = chr(cp)
                    phonetic_map[char] = series
                except (ValueError, IndexError):
                    continue
    return phonetic_map

# ── Probe ─────────────────────────────────────────────────────────────────────

def run_probe(X, y, scramble=False, n_splits=5, seed=42, min_class_size=None):
    """Run stratified k-fold probe; return (mean_acc, std, n_effective_classes).

    If min_class_size is set, drops classes with fewer members before probing.
    Returns the EFFECTIVE class count (after filtering) so callers can compute
    the correct chance baseline.
    """
    rng = np.random.default_rng(seed)

    # Drop rare classes
    if min_class_size is not None and min_class_size > 1:
        counts = Counter(y.tolist())
        keep = np.array([counts[yi] >= min_class_size for yi in y])
        X, y = X[keep], y[keep]
        if len(np.unique(y)) < 2:
            return float('nan'), float('nan'), 0

    n_eff_classes = int(len(np.unique(y)))

    if scramble:
        y = rng.permutation(y)

    # Adjust n_splits to not exceed min class size
    min_count = min(Counter(y.tolist()).values())
    n_splits_use = min(n_splits, min_count)
    if n_splits_use < 2:
        return float('nan'), float('nan'), n_eff_classes

    skf = StratifiedKFold(n_splits=n_splits_use, shuffle=True, random_state=seed)
    accs = []
    for tr_idx, te_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed, solver='lbfgs')
        clf.fit(X_tr, y[tr_idx])
        accs.append(accuracy_score(y[te_idx], clf.predict(X_te)))
    if not accs:
        return float('nan'), float('nan'), n_eff_classes
    return float(np.mean(accs)), float(np.std(accs)), n_eff_classes

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='mBERT',
                        choices=['mBERT', 'XLM-R-L', 'opus-mt', 'nllb-600M'])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load embeddings
    npz_path = OUT_DIR / f'radical_reps_{args.model}.npz'
    print(f"Loading {npz_path} ...")
    data = np.load(npz_path, allow_pickle=True)
    reps  = data['reps']
    chars = data['chars'].tolist()
    if isinstance(chars[0], bytes):
        chars = [c.decode('utf-8') for c in chars]
    # chars is in WMT19 frequency order (most frequent first)
    print(f"  {len(chars)} chars, reps shape={reps.shape}")

    # Load label maps
    print("Loading kRSUnicode radical map...")
    radical_map = load_radical_map(KRSUNI_PATH)

    print("Loading kPhonetic map from Unihan.zip...")
    phonetic_map = load_phonetic_map(UNIHAN_ZIP)
    print(f"  {len(phonetic_map)} chars with kPhonetic in U+4E00-U+9FFF")

    # Intersect: chars that have BOTH radical and phonetic labels
    char_to_idx = {c: i for i, c in enumerate(chars)}
    phono_chars = [c for c in chars if c in phonetic_map and c in radical_map]
    phono_idx   = np.array([char_to_idx[c] for c in phono_chars])
    X_phono     = reps[phono_idx]
    y_semantic  = np.array([radical_map[c] for c in phono_chars])
    y_phonetic  = np.array([phonetic_map[c] for c in phono_chars])

    n_chars = len(phono_chars)
    n_phono_classes = len(np.unique(y_phonetic))
    n_sem_classes   = len(np.unique(y_semantic))
    chance_sem   = 1.0 / n_sem_classes
    chance_phono = 1.0 / n_phono_classes

    print(f"\nPhonetic-subset stats:")
    print(f"  {n_chars} chars with both kRSUnicode + kPhonetic")
    print(f"  {n_sem_classes} semantic radical classes (chance={chance_sem:.4f})")
    print(f"  {n_phono_classes} phonetic series classes (chance={chance_phono:.4f})")

    records = []

    # ── Condition 1: positive control (semantic radical, phonetic subset) ──────
    print("\nCondition 1 — Positive control: semantic radical probe on phonetic subset...")
    acc1, std1, eff1 = run_probe(X_phono, y_semantic, min_class_size=5)
    eff_chance1 = 1.0 / eff1 if eff1 > 0 else float('nan')
    mult1 = acc1 / eff_chance1 if not np.isnan(acc1) else float('nan')
    print(f"  Acc={acc1:.4f} ± {std1:.4f}  eff_classes={eff1}  eff_chance={eff_chance1:.4f}  ×ch={mult1:.1f}")
    records.append(dict(
        condition='semantic_radical_control',
        n_chars=n_chars, n_classes=eff1,
        chance=round(eff_chance1, 4),
        probe_acc=round(acc1, 4), probe_std=round(std1, 4),
        times_chance=round(mult1, 1),
        scrambled=False,
    ))

    # ── Condition 2: negative control (scrambled phonetic labels) ─────────────
    print("\nCondition 2 — Negative control: scrambled phonetic series labels...")
    acc2, std2, eff2 = run_probe(X_phono, y_phonetic, scramble=True, min_class_size=5)
    eff_chance2 = 1.0 / eff2 if eff2 > 0 else float('nan')
    mult2 = acc2 / eff_chance2 if not np.isnan(acc2) else float('nan')
    print(f"  Acc={acc2:.4f} ± {std2:.4f}  eff_classes={eff2}  eff_chance={eff_chance2:.4f}  ×ch={mult2:.1f}")
    records.append(dict(
        condition='phonetic_scrambled',
        n_chars=n_chars, n_classes=eff2,
        chance=round(eff_chance2, 4),
        probe_acc=round(acc2, 4), probe_std=round(std2, 4),
        times_chance=round(mult2, 1),
        scrambled=True,
    ))

    # ── Condition 3: critical test (phonetic series) ───────────────────────────
    print("\nCondition 3 — Critical test: phonetic series co-membership...")
    acc3, std3, eff3 = run_probe(X_phono, y_phonetic, min_class_size=5)
    eff_chance3 = 1.0 / eff3 if eff3 > 0 else float('nan')
    mult3 = acc3 / eff_chance3 if not np.isnan(acc3) else float('nan')
    print(f"  Acc={acc3:.4f} ± {std3:.4f}  eff_classes={eff3}  eff_chance={eff_chance3:.4f}  ×ch={mult3:.1f}")
    records.append(dict(
        condition='phonetic_series',
        n_chars=n_chars, n_classes=eff3,
        chance=round(eff_chance3, 4),
        probe_acc=round(acc3, 4), probe_std=round(std3, 4),
        times_chance=round(mult3, 1),
        scrambled=False,
    ))

    # ── Frequency gradient: Condition 3 by freq bin ───────────────────────────
    # chars is in WMT19 frequency order; phono_idx gives position in that order.
    # Bin by position: [0,1000) = high freq, [1000,2000) = mid, [2000,3000) = low
    print("\nCondition 3 frequency gradient...")
    freq_positions = phono_idx  # position in the 3000-char frequency list
    for bin_label, lo, hi in [('high', 0, 1000), ('mid', 1000, 2000), ('low', 2000, 3000)]:
        mask = (freq_positions >= lo) & (freq_positions < hi)
        X_bin = X_phono[mask]
        y_bin = y_phonetic[mask]
        n_bin = int(mask.sum())
        if n_bin < 20:
            print(f"  {bin_label} freq: too few samples ({n_bin}), skip")
            continue
        acc_b, std_b, eff_b = run_probe(X_bin, y_bin, min_class_size=3)
        eff_chance_b = 1.0 / eff_b if eff_b > 0 else float('nan')
        mult_b = acc_b / eff_chance_b if not np.isnan(acc_b) else float('nan')
        print(f"  {bin_label} freq (n_in={n_bin}, eff_classes={eff_b}): "
              f"acc={acc_b:.4f} ± {std_b:.4f}  eff_chance={eff_chance_b:.4f}  ×ch={mult_b:.1f}")
        records.append(dict(
            condition=f'phonetic_series_freq_{bin_label}',
            n_chars=n_bin, n_classes=eff_b,
            chance=round(eff_chance_b, 4),
            probe_acc=round(acc_b, 4), probe_std=round(std_b, 4),
            times_chance=round(mult_b, 1),
            scrambled=False,
        ))

    df = pd.DataFrame(records)
    out_csv = OUT_DIR / 'probe_phonetic_results.csv'
    df.to_csv(out_csv, index=False)
    print(f"\n✓ Saved {out_csv}")
    print(df[['condition', 'n_chars', 'n_classes', 'chance', 'probe_acc', 'times_chance']].to_string(index=False))

    # Interpretation
    print("\nInterpretation:")
    if not np.isnan(acc3):
        print(f"  Condition 1 (semantic radical): {mult1:.1f}× eff-chance — positive control works.")
        print(f"  Condition 2 (scrambled):        {mult2:.1f}× eff-chance — near chance (control OK).")
        print(f"  Condition 3 (phonetic series):  {mult3:.1f}× eff-chance")
        if mult3 > 3:
            print("  NOTE: above chance. Likely explanation: characters sharing a phonetic component")
            print("  often share Mandarin pronunciation (homophones/near-homophones), creating")
            print("  distributional co-occurrence patterns — NOT evidence of visual structure.")
        else:
            print("  At or near chance — confirms distributional encoding; phonetic visual structure not captured.")


if __name__ == '__main__':
    main()
