"""
probe_radicals_layers.py — Where in the encoder does radical structure live?

Probes each encoder layer separately (logistic regression) to predict Kangxi radical
from the hidden state at that layer. Shows whether radical structure is encoded early
(embedding-like) or late (contextual), and whether it gets stronger or weaker through
the stack.

Output: results/probing/probe_layers_results.csv  (model, layer, probe_acc, probe_std)
        results/probing/probe_layers_plot.pdf
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'TOKENIZERS_PARALLELISM': 'false'})

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import (MarianTokenizer, MarianMTModel,
                          AutoTokenizer, AutoModelForSeq2SeqLM)

PROJECT_DIR = Path(__file__).resolve().parent.parent
KRSUNI_PATH = PROJECT_DIR / 'data' / 'kRSUnicode.txt'
OUT_DIR     = PROJECT_DIR / 'results' / 'probing'

# ── Radical map ───────────────────────────────────────────────────────────────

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
                radical  = int(rs_clean.split('.')[0])
                char     = chr(cp)
                if char not in radical_map:
                    radical_map[char] = radical
            except (ValueError, IndexError):
                continue
    return radical_map


# ── Per-layer representation extraction ──────────────────────────────────────

MODEL_CONFIGS = {
    'opus-mt': {
        'tok_cls':   MarianTokenizer,
        'tok_id':    'Helsinki-NLP/opus-mt-zh-en',
        'model_cls': MarianMTModel,
        'model_id':  'Helsinki-NLP/opus-mt-zh-en',
        'get_encoder': lambda m: m.model.encoder,
        'src_lang':  None,
    },
    'nllb-600M': {
        'tok_cls':   AutoTokenizer,
        'tok_id':    'facebook/nllb-200-distilled-600M',
        'model_cls': AutoModelForSeq2SeqLM,
        'model_id':  'facebook/nllb-200-distilled-600M',
        'get_encoder': lambda m: (m.encoder if hasattr(m, 'encoder') else m.model.encoder),
        'src_lang':  'zho_Hans',
    },
}


def get_all_layer_reps(chars, model_key, device, batch_size=128):
    """
    Return (n_chars, n_layers+1, hidden_dim) array.
    Layer 0 = embedding output (before transformer blocks).
    Layers 1..N = after each transformer block.
    Batched for speed: encodes batch_size characters at a time.
    """
    cfg = MODEL_CONFIGS[model_key]
    tok_kwargs = {}
    if cfg['src_lang']:
        tok_kwargs['src_lang'] = cfg['src_lang']
    tok = cfg['tok_cls'].from_pretrained(cfg['tok_id'], **tok_kwargs)

    print(f"  Loading {model_key}...")
    full_model = cfg['model_cls'].from_pretrained(cfg['model_id'])
    encoder    = cfg['get_encoder'](full_model).to(device).eval()

    # all_reps[i] = (n_layers, hidden_dim) for chars[i]
    all_reps   = [None] * len(chars)
    n_layers_seen = None

    with torch.no_grad():
        for batch_start in range(0, len(chars), batch_size):
            batch_chars = chars[batch_start:batch_start + batch_size]
            enc = tok(batch_chars, return_tensors='pt', padding=True,
                      add_special_tokens=True, truncation=True, max_length=16).to(device)
            out  = encoder(**enc, output_hidden_states=True)
            mask = enc['attention_mask'].bool()  # (B, seq_len)

            if n_layers_seen is None:
                n_layers_seen = len(out.hidden_states)

            for local_i, global_i in enumerate(range(batch_start, batch_start + len(batch_chars))):
                char_mask = mask[local_i]  # (seq_len,)
                layer_reps = []
                for hs in out.hidden_states:
                    rep = hs[local_i][char_mask].mean(0).cpu().float().numpy()
                    layer_reps.append(rep)
                all_reps[global_i] = np.stack(layer_reps)  # (n_layers, hidden)

    print(f"  {model_key}: {n_layers_seen} hidden states (embedding + {n_layers_seen-1} blocks), "
          f"hidden_dim={out.hidden_states[0].shape[-1]}")

    del encoder, full_model
    torch.cuda.empty_cache()
    return np.array(all_reps)  # (n_chars, n_layers, hidden_dim)


# ── Linear probe ──────────────────────────────────────────────────────────────

def _fit_one_fold(args):
    """Top-level function so joblib can pickle it."""
    X_tr, X_te, y_tr, y_te, seed = args
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import StandardScaler
    sc  = StandardScaler()
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=seed, solver='lbfgs')
    clf.fit(sc.fit_transform(X_tr), y_tr)
    return accuracy_score(y_te, clf.predict(sc.transform(X_te)))


def probe_layer(X, y, seed=42, n_splits=5):
    from sklearn.model_selection import StratifiedKFold
    from joblib import Parallel, delayed

    skf   = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [(X[tr], X[te], y[tr], y[te], seed) for tr, te in skf.split(X, y)]
    accs  = Parallel(n_jobs=-1)(delayed(_fit_one_fold)(f) for f in folds)
    return float(np.mean(accs)), float(np.std(accs))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    radical_map = load_radical_map(KRSUNI_PATH)

    # Same 3000 chars as probe_radicals.py
    try:
        from datasets import load_dataset
        os.environ['HF_DATASETS_OFFLINE'] = '1'
        from collections import Counter
        ds   = load_dataset('wmt19', 'zh-en', split='train[:50000]')
        freq = Counter()
        for ex in ds:
            for ch in ex['translation']['zh']:
                if ch in radical_map:
                    freq[ch] += 1
        chars = [ch for ch, _ in freq.most_common(3000) if ch in radical_map]
    except Exception as e:
        print(f"WMT19 unavailable ({e}), using all mapped chars")
        chars = list(radical_map.keys())[:3000]

    from sklearn.preprocessing import LabelEncoder
    labels_raw = np.array([radical_map[c] for c in chars])
    le         = LabelEncoder()
    y          = le.fit_transform(labels_raw)
    chance     = 1.0 / len(np.unique(y))
    print(f"  {len(chars)} chars, {len(np.unique(y))} radicals, chance={chance:.4f}\n")

    records = []

    for model_key in ['opus-mt', 'nllb-600M']:
        print(f"\n{'='*60}\nModel: {model_key}\n{'='*60}")
        all_layer_reps = get_all_layer_reps(chars, model_key, device)
        # all_layer_reps: (n_chars, n_layers, hidden_dim)
        n_layers = all_layer_reps.shape[1]

        from joblib import Parallel, delayed

        def probe_one(layer_idx):
            acc, std = probe_layer(all_layer_reps[:, layer_idx, :], y)
            label = 'embed' if layer_idx == 0 else f'layer{layer_idx}'
            return dict(model=model_key, layer_idx=layer_idx,
                        layer_label=label, probe_acc=round(acc, 4),
                        probe_std=round(std, 4),
                        delta_vs_chance=round(acc - chance, 4),
                        chance=round(chance, 4))

        # Probe all layers in parallel across available CPUs
        layer_records = Parallel(n_jobs=-1)(
            delayed(probe_one)(i) for i in range(n_layers))
        layer_records.sort(key=lambda r: r['layer_idx'])
        for rec in layer_records:
            print(f"  {rec['layer_label']:10s}  acc={rec['probe_acc']:.4f} ± "
                  f"{rec['probe_std']:.4f}  Δchance={rec['delta_vs_chance']:+.4f}")
        records.extend(layer_records)

    df = pd.DataFrame(records)
    out_csv = OUT_DIR / 'probe_layers_results.csv'
    df.to_csv(out_csv, index=False)
    print(f"\n✓ Saved {out_csv}")

    # Plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        colors  = {'opus-mt': 'steelblue', 'nllb-600M': 'darkorange'}
        for model_key, grp in df.groupby('model'):
            ax.plot(grp['layer_idx'], grp['probe_acc'], marker='o',
                    label=model_key, color=colors[model_key])
        ax.axhline(chance, color='gray', linestyle='--', linewidth=1,
                   label=f'chance ({chance:.3f})')
        ax.set_xlabel('Layer (0 = embedding)')
        ax.set_ylabel('5-fold probe accuracy')
        ax.set_title('Radical encoding by encoder layer')
        ax.legend()
        fig.tight_layout()
        plot_path = OUT_DIR / 'probe_layers_plot.pdf'
        fig.savefig(plot_path)
        print(f"✓ Saved {plot_path}")
    except Exception as e:
        print(f"  Plot failed: {e}")


if __name__ == '__main__':
    main()
