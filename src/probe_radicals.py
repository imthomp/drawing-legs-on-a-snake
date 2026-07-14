"""
probe_radicals.py — Do pretrained NLLB and opus-mt encode Kangxi radical structure?

Approach:
  1. Load kRSUnicode mapping (char → radical number 1-214)
  2. For each model (no fine-tuning), encode individual Chinese characters
  3. Extract encoder hidden state for each character
  4. Train linear probe (logistic regression) to predict radical
  5. Compare accuracy to chance (1/214 ≈ 0.47%) and scrambled-label control

Positive result: accuracy >> chance → model already encodes radical structure,
explaining why explicit decomposition at fine-tuning time disrupts a working encoding.

Run on a GPU node (GPU speeds encoding, but CPU works too).
Usage:
    PYTHONPATH=src python src/probe_radicals.py
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import MarianTokenizer, AutoTokenizer
from transformers import MarianMTModel, AutoModel

PROJECT_DIR = Path(__file__).resolve().parent.parent
KRSUNI_PATH = PROJECT_DIR / 'data' / 'kRSUnicode.txt'
OUT_DIR     = PROJECT_DIR / 'results' / 'probing'
OUT_CSV     = OUT_DIR / 'probe_radicals_results.csv'

# ── Load radical mapping ──────────────────────────────────────────────────────

def load_radical_map(path):
    """Return {char: radical_int} for CJK characters (U+4E00–U+9FFF)."""
    radical_map = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) != 3 or parts[1] != 'kRSUnicode':
                continue
            codepoint = parts[0]  # e.g. U+4E00
            rs = parts[2]         # e.g. "1.0" or "1'.0" (simplified variant)
            try:
                cp = int(codepoint[2:], 16)
                if not (0x4E00 <= cp <= 0x9FFF):
                    continue
                # Strip prime marker for simplified variants, take first entry
                rs_clean = rs.split()[0].replace("'", "")
                radical = int(rs_clean.split('.')[0])
                char = chr(cp)
                if char not in radical_map:
                    radical_map[char] = radical
            except (ValueError, IndexError):
                continue
    print(f"  Radical map: {len(radical_map)} chars, {len(set(radical_map.values()))} unique radicals")
    return radical_map


# ── Load encoder only ─────────────────────────────────────────────────────────

MODEL_CONFIGS = {
    'opus-mt': {
        'tok_cls': MarianTokenizer,
        'tok_id':  'Helsinki-NLP/opus-mt-zh-en',
        'enc_id':  'Helsinki-NLP/opus-mt-zh-en',
        'enc_cls': MarianMTModel,
        'get_encoder': lambda m: m.model.encoder,
    },
    'nllb-600M': {
        'tok_cls': AutoTokenizer,
        'tok_id':  'facebook/nllb-200-distilled-600M',
        'enc_id':  'facebook/nllb-200-distilled-600M',
        'enc_cls': AutoModel,
        'get_encoder': lambda m: m.encoder if hasattr(m, 'encoder') else m.model.encoder,
        'src_lang': 'zho_Hans',
    },
}


def get_char_representations(chars, model_key, device):
    """Encode each character individually; return (reps array, valid_chars list)."""
    cfg = MODEL_CONFIGS[model_key]

    tok_kwargs = {}
    if 'src_lang' in cfg:
        tok_kwargs['src_lang'] = cfg['src_lang']
    tok = cfg['tok_cls'].from_pretrained(cfg['tok_id'], **tok_kwargs)

    print(f"  Loading {model_key} encoder...")
    full_model = cfg['enc_cls'].from_pretrained(cfg['enc_id'])
    encoder = cfg['get_encoder'](full_model).to(device).eval()

    reps   = []
    valid  = []

    with torch.no_grad():
        for char in chars:
            enc = tok(char, return_tensors='pt', add_special_tokens=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = encoder(**enc)
            # Mean pool over non-padding positions
            hidden = out.last_hidden_state.squeeze(0)  # (seq_len, hidden)
            mask   = enc['attention_mask'].squeeze(0).bool()
            rep    = hidden[mask].mean(0).cpu().float().numpy()
            reps.append(rep)
            valid.append(char)

    del encoder, full_model
    torch.cuda.empty_cache()
    return np.array(reps), valid


# ── Linear probe ──────────────────────────────────────────────────────────────

def run_probe(X, y, scramble=False, n_splits=5, seed=42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    if scramble:
        y = rng.permutation(y)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = []
    for tr_idx, te_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed,
                                 solver='lbfgs')
        clf.fit(X_tr, y[tr_idx])
        accs.append(accuracy_score(y[te_idx], clf.predict(X_te)))
    return float(np.mean(accs)), float(np.std(accs))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading radical map...")
    radical_map = load_radical_map(KRSUNI_PATH)

    # Use characters that have radical labels; cap at 3000 most common CJK chars
    # (those most likely seen during pretraining and appearing in our data)
    try:
        from datasets import load_dataset
        ds = load_dataset('wmt19', 'zh-en', split='train[:50000]')
        from collections import Counter
        freq = Counter()
        for ex in ds:
            for ch in ex['translation']['zh']:
                if ch in radical_map:
                    freq[ch] += 1
        chars_ordered = [ch for ch, _ in freq.most_common(3000) if ch in radical_map]
        print(f"  Using top {len(chars_ordered)} chars by WMT19 frequency")
    except Exception as e:
        print(f"  WMT19 unavailable ({e}), using all mapped CJK chars")
        chars_ordered = list(radical_map.keys())[:3000]

    labels_all = np.array([radical_map[c] for c in chars_ordered])
    chance = 1.0 / len(np.unique(labels_all))
    print(f"  {len(chars_ordered)} chars, {len(np.unique(labels_all))} radicals, chance={chance:.4f}")

    records = []
    for model_key in MODEL_CONFIGS:
        print(f"\n{'='*60}\nModel: {model_key}\n{'='*60}")
        reps, valid_chars = get_char_representations(chars_ordered, model_key, device)
        labels = np.array([radical_map[c] for c in valid_chars])

        print(f"  Running probe ({len(reps)} chars)...")
        acc, std = run_probe(reps, labels, scramble=False)
        acc_sc, std_sc = run_probe(reps, labels, scramble=True)

        print(f"  Probe accuracy:  {acc:.4f} ± {std:.4f}")
        print(f"  Scrambled ctrl:  {acc_sc:.4f} ± {std_sc:.4f}")
        print(f"  Chance baseline: {chance:.4f}")
        print(f"  Delta vs chance: {acc - chance:+.4f}")

        records.append(dict(
            model=model_key, n_chars=len(reps),
            n_radicals=int(len(np.unique(labels))),
            chance=round(chance, 4),
            probe_acc=round(acc, 4), probe_std=round(std, 4),
            scrambled_acc=round(acc_sc, 4), scrambled_std=round(std_sc, 4),
            delta_vs_chance=round(acc - chance, 4),
        ))

        # Save per-char predictions for analysis
        np.savez(OUT_DIR / f'radical_reps_{model_key}.npz',
                 reps=reps, chars=np.array(valid_chars),
                 labels=labels)

    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n✓ Saved {OUT_CSV}")
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
