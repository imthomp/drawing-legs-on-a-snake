"""
probe_crossscript.py — Cross-linguistic Kangxi radical probe.

Tests whether mBERT and XLM-R encode Kangxi radical structure not only for
Chinese characters but also for Japanese kanji (kJapaneseOn) and Korean Hanja
(kKorean), as classified by the Unicode Unihan database.

The three sets overlap (many characters appear in multiple writing systems).
We probe each partition separately and report probe accuracy vs. chance.

Output: results/probing/crossscript_probe_results.csv
"""
import os, sys, warnings, zipfile
warnings.filterwarnings('ignore')
os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'TOKENIZERS_PARALLELISM': 'false', 'HF_DATASETS_OFFLINE': '1'})

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR    = PROJECT_DIR / 'data'
OUT_DIR     = PROJECT_DIR / 'results' / 'probing'
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIGS = {
    'mBERT':   'bert-base-multilingual-cased',
    'XLM-R-L': 'xlm-roberta-large',
}

N_PROBE     = 1500   # chars per language partition (balance across sets)
N_SPLITS    = 5
MIN_PER_RADICAL = 3  # drop radicals with too few examples


# ── Data loading ───────────────────────────────────────────────────────────────

def load_radical_map():
    """Kangxi radical index for each CJK character from kRSUnicode.txt."""
    radical_map = {}
    with open(DATA_DIR / 'kRSUnicode.txt') as f:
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
    print(f"  Radical map: {len(radical_map)} characters")
    return radical_map


def load_language_sets():
    """Load kJapaneseOn (Japanese) and kKorean character sets from Unihan."""
    japanese, korean = set(), set()
    with zipfile.ZipFile(DATA_DIR / 'Unihan.zip') as z:
        with z.open('Unihan_Readings.txt') as f:
            for line in f:
                line = line.decode('utf-8').strip()
                if line.startswith('#') or not line:
                    continue
                parts = line.split('\t')
                if len(parts) < 3:
                    continue
                try:
                    cp   = int(parts[0][2:], 16)
                    char = chr(cp)
                except ValueError:
                    continue
                field = parts[1]
                if field == 'kJapaneseOn':
                    japanese.add(char)
                elif field == 'kKorean':
                    korean.add(char)
    print(f"  Japanese (kJapaneseOn): {len(japanese)} chars")
    print(f"  Korean (kKorean): {len(korean)} chars")
    return japanese, korean


def load_chinese_freq():
    """Frequency of CJK characters in WMT19 zh-en Chinese side."""
    from datasets import load_dataset
    ds   = load_dataset('wmt19', 'zh-en', split='train[:50000]')
    freq = Counter()
    for ex in ds:
        for ch in ex['translation']['zh']:
            if 0x4E00 <= ord(ch) <= 0x9FFF:
                freq[ch] += 1
    return freq


# ── Probing ───────────────────────────────────────────────────────────────────

def get_reps(chars, model_id, device, batch_size=128):
    tok   = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    reps  = []
    with torch.no_grad():
        for i in range(0, len(chars), batch_size):
            batch = chars[i:i+batch_size]
            enc   = tok(batch, return_tensors='pt', padding=True,
                        add_special_tokens=True, truncation=True,
                        max_length=16).to(device)
            out   = model(**enc)
            mask  = enc['attention_mask'].bool()
            for j in range(len(batch)):
                rep = out.last_hidden_state[j][mask[j]].mean(0).cpu().float().numpy()
                reps.append(rep)
    del model
    torch.cuda.empty_cache()
    return np.array(reps)


def _fit_fold(args):
    X_tr, X_te, y_tr, y_te = args
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score
    sc  = StandardScaler()
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=42, solver='lbfgs')
    clf.fit(sc.fit_transform(X_tr), y_tr)
    return accuracy_score(y_te, clf.predict(sc.transform(X_te)))


def run_probe(X, y, scramble=False):
    from sklearn.model_selection import StratifiedKFold
    rng = np.random.default_rng(42)
    if scramble:
        y = rng.permutation(y)
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    folds = [(X[tr], X[te], y[tr], y[te]) for tr, te in skf.split(X, y)]
    accs  = Parallel(n_jobs=-1)(delayed(_fit_fold)(f) for f in folds)
    return float(np.mean(accs)), float(np.std(accs))


def probe_partition(chars, radical_map, label, model_label, model_id, device):
    """Run probe for one language partition and model."""
    # Filter to chars with known radical
    chars = [c for c in chars if c in radical_map]
    if len(chars) < 50:
        print(f"  {label} / {model_label}: too few chars ({len(chars)}), skipping")
        return None

    from sklearn.preprocessing import LabelEncoder
    le      = LabelEncoder()
    y_raw   = [radical_map[c] for c in chars]
    # Drop radicals with fewer than MIN_PER_RADICAL examples (can't do StratifiedKFold)
    radical_counts = Counter(y_raw)
    valid_radicals = {r for r, cnt in radical_counts.items() if cnt >= MIN_PER_RADICAL}
    chars   = [c for c, r in zip(chars, y_raw) if r in valid_radicals]
    y_raw   = [radical_map[c] for c in chars]
    y       = le.fit_transform(y_raw)
    n_rad   = len(np.unique(y))
    chance  = 1.0 / n_rad

    print(f"\n  {label} / {model_label}: {len(chars)} chars, {n_rad} radicals, "
          f"chance={chance:.4f}")

    reps            = get_reps(chars, model_id, device)
    acc,    std     = run_probe(reps, y, scramble=False)
    acc_sc, std_sc  = run_probe(reps, y, scramble=True)
    mult            = round(acc / chance)

    print(f"    Probe: {acc:.4f} ± {std:.4f}  ({mult}× chance)")
    print(f"    Scrambled: {acc_sc:.4f} ± {std_sc:.4f}")

    return dict(
        language=label,
        model=model_label,
        model_id=model_id,
        n_chars=len(chars),
        n_radicals=n_rad,
        chance=round(chance, 4),
        probe_acc=round(acc, 4),
        probe_std=round(std, 4),
        scrambled_acc=round(acc_sc, 4),
        scrambled_std=round(std_sc, 4),
        times_chance=mult,
        delta_vs_chance=round(acc - chance, 4),
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    radical_map      = load_radical_map()
    japanese, korean = load_language_sets()
    print("\nLoading Chinese frequencies from WMT19...")
    zh_freq          = load_chinese_freq()

    # Chinese: top N chars by WMT19 frequency
    chinese_chars = [ch for ch, _ in zh_freq.most_common(N_PROBE)
                     if ch in radical_map][:N_PROBE]

    # Japanese: kJapaneseOn chars with radicals, sorted by how common in Japanese
    # (use chars not in top 3000 Chinese for a cleaner non-overlapping subset,
    #  but report both overlapping and non-overlapping)
    zh_top3000       = set(ch for ch, _ in zh_freq.most_common(3000))
    ja_chars_all     = [c for c in japanese if c in radical_map]
    ja_chars_excl    = [c for c in ja_chars_all if c not in zh_top3000]
    ko_chars_all     = [c for c in korean if c in radical_map]
    ko_chars_excl    = [c for c in ko_chars_all if c not in zh_top3000]

    print(f"\nPartitions:")
    print(f"  Chinese (WMT19 top {N_PROBE}): {len(chinese_chars)} chars")
    print(f"  Japanese (kJapaneseOn, all with radical): {len(ja_chars_all)} chars")
    print(f"  Japanese (excl. Chinese top-3000): {len(ja_chars_excl)} chars")
    print(f"  Korean (kKorean, all with radical): {len(ko_chars_all)} chars")
    print(f"  Korean (excl. Chinese top-3000): {len(ko_chars_excl)} chars")

    partitions = [
        ('Chinese',          chinese_chars),
        ('Japanese-all',     ja_chars_all[:N_PROBE]),
        ('Japanese-excl',    ja_chars_excl[:N_PROBE]),
        ('Korean-all',       ko_chars_all[:N_PROBE]),
        ('Korean-excl',      ko_chars_excl[:N_PROBE]),
    ]

    records = []
    for model_label, model_id in MODEL_CONFIGS.items():
        print(f"\n{'='*60}\nModel: {model_label}\n{'='*60}")
        for lang_label, chars in partitions:
            rec = probe_partition(chars, radical_map, lang_label,
                                  model_label, model_id, device)
            if rec:
                records.append(rec)

    df  = pd.DataFrame(records)
    out = OUT_DIR / 'crossscript_probe_results.csv'
    df.to_csv(out, index=False)
    print(f"\n✓ Saved {out}")
    print(df[['language','model','n_chars','n_radicals','probe_acc',
              'times_chance','scrambled_acc']].to_string(index=False))


if __name__ == '__main__':
    main()
