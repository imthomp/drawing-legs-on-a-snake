"""
probe_generalist_models.py — Does radical encoding extend beyond MT-specific models?

Tests mBERT (bert-base-multilingual-cased) and XLM-R large (xlm-roberta-large),
neither of which is trained on parallel text or translation objectives.

If both generalist LMs also encode radical structure at >>chance, the finding is
a property of large multilingual pretraining in general, not of MT-specific models.

Output: results/probing/generalist_probe_results.csv
        (+ saves reps NPZ for each model in case further analysis is needed)
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'TOKENIZERS_PARALLELISM': 'false', 'HF_DATASETS_OFFLINE': '1'})

from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from joblib import Parallel, delayed

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR     = PROJECT_DIR / 'results' / 'probing'
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIGS = {
    'mBERT':   'bert-base-multilingual-cased',
    'XLM-R-L': 'xlm-roberta-large',
}


def load_radical_map():
    radical_map = {}
    with open(PROJECT_DIR / 'data' / 'kRSUnicode.txt') as f:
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


def get_char_reps(chars, model_id, device, batch_size=128):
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
    print(f"  {model_id}: {len(reps)} reps, dim={reps[0].shape[0]}")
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


def run_probe(X, y, n_splits=5, scramble=False):
    from sklearn.model_selection import StratifiedKFold
    rng = np.random.default_rng(42)
    if scramble:
        y = rng.permutation(y)
    skf   = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = [(X[tr], X[te], y[tr], y[te]) for tr, te in skf.split(X, y)]
    accs  = Parallel(n_jobs=-1)(delayed(_fit_fold)(f) for f in folds)
    return float(np.mean(accs)), float(np.std(accs))


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    radical_map = load_radical_map()

    # Same 3000 chars used throughout
    from datasets import load_dataset
    ds   = load_dataset('wmt19', 'zh-en', split='train[:50000]')
    freq = Counter()
    for ex in ds:
        for ch in ex['translation']['zh']:
            if ch in radical_map:
                freq[ch] += 1
    chars = [ch for ch, _ in freq.most_common(3000) if ch in radical_map]
    print(f"  {len(chars)} chars\n")

    from sklearn.preprocessing import LabelEncoder
    le     = LabelEncoder()
    y      = le.fit_transform([radical_map[c] for c in chars])
    chance = 1.0 / len(np.unique(y))
    print(f"  {len(np.unique(y))} radicals, chance={chance:.4f}\n")

    records = []
    for label, model_id in MODEL_CONFIGS.items():
        print(f"\n{'='*60}\nModel: {label} ({model_id})\n{'='*60}")
        reps = get_char_reps(chars, model_id, device)

        acc,    std    = run_probe(reps, y, scramble=False)
        acc_sc, std_sc = run_probe(reps, y, scramble=True)
        mult = round(acc / chance)

        print(f"  Probe:     {acc:.4f} ± {std:.4f}  ({mult}× chance)")
        print(f"  Scrambled: {acc_sc:.4f} ± {std_sc:.4f}")

        np.savez(OUT_DIR / f'radical_reps_{label}.npz',
                 reps=reps, chars=np.array(chars),
                 labels=y)

        records.append(dict(
            model=label, model_id=model_id,
            n_chars=len(chars), n_radicals=int(len(np.unique(y))),
            chance=round(chance, 4),
            probe_acc=round(acc, 4), probe_std=round(std, 4),
            scrambled_acc=round(acc_sc, 4), scrambled_std=round(std_sc, 4),
            times_chance=mult,
            delta_vs_chance=round(acc - chance, 4),
        ))

    df = pd.DataFrame(records)
    out = OUT_DIR / 'generalist_probe_results.csv'
    df.to_csv(out, index=False)
    print(f"\n✓ Saved {out}")
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
