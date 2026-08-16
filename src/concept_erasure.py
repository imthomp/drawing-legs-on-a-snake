"""
concept_erasure.py — Causal intervention: erase radical concept from encoder states.

Tests whether the Kangxi radical encoding is *causally used* for translation,
not merely stored. Method: fit a linear probe for radical membership, compute
the nullspace projection that removes that concept from all encoder hidden states,
apply the projection during inference, measure COMET degradation.

Hypothesis: if erasing the radical signal hurts translation, the model causally
relies on encoded radical structure. Combined with the probing result showing
radical encoding is present at 35-40× chance, this establishes:
  - The encoding exists (probe result)
  - The encoding is used (erasure result)
  - Disrupting it via decomposition explains the COMET gap

Uses opus-mt (simpler architecture) for hook implementation.

Output: results/concept_erasure_results.csv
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
from datasets import load_dataset
from transformers import MarianMTModel, MarianTokenizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR    = PROJECT_DIR / 'data'
OUT_DIR     = PROJECT_DIR / 'results'
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT_DIR / 'src'))

OPUS_ID   = 'Helsinki-NLP/opus-mt-zh-en'
N_CHARS   = 3000
N_PROBE   = 5     # cross-validation folds

COMET_MODEL = None
try:
    from comet import download_model, load_from_checkpoint
    COMET_MODEL = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    print("✓ COMET loaded")
except Exception as e:
    print(f"⚠ COMET: {e}")


# ── Radical map ────────────────────────────────────────────────────────────────

def load_radical_map():
    rm = {}
    with open(DATA_DIR / 'kRSUnicode.txt') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) != 3 or parts[1] != 'kRSUnicode':
                continue
            try:
                cp = int(parts[0][2:], 16)
                if not (0x4E00 <= cp <= 0x9FFF):
                    continue
                rs = parts[2].split()[0].replace("'", "")
                radical = int(rs.split('.')[0])
                ch = chr(cp)
                if ch not in rm:
                    rm[ch] = radical
            except (ValueError, IndexError):
                continue
    return rm


# ── Character encoding (for building the probe) ────────────────────────────────

def encode_chars_opus(chars, tok, model, device, batch_size=64):
    """Encode individual characters through opus-mt encoder, mean-pool."""
    model.eval()
    reps = []
    with torch.no_grad():
        for i in range(0, len(chars), batch_size):
            batch  = chars[i:i+batch_size]
            inputs = tok(batch, return_tensors='pt', padding=True,
                         truncation=True, max_length=16).to(device)
            enc_out = model.model.encoder(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
            )
            hs   = enc_out.last_hidden_state   # (B, T, D)
            mask = inputs['attention_mask'].unsqueeze(-1).float()
            pooled = (hs * mask).sum(1) / mask.sum(1)  # (B, D)
            reps.append(pooled.cpu().float().numpy())
    return np.vstack(reps)


# ── Nullspace projection ───────────────────────────────────────────────────────

def compute_nullspace_projection(X, y):
    """
    Fit a linear probe (204-class logistic regression) and compute the nullspace
    projection matrix P that removes the subspace predictive of radical membership.

    P = I - V V^T where V are the right singular vectors of the probe weight matrix.
    After applying P to any vector x: P @ x has the radical-predictive component removed.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, LabelEncoder

    le   = LabelEncoder()
    y_   = le.fit_transform(y)
    sc   = StandardScaler()
    X_   = sc.fit_transform(X)

    print("  Fitting probe for nullspace computation...")
    clf  = LogisticRegression(max_iter=1000, C=1.0, random_state=42,
                               solver='lbfgs')
    clf.fit(X_, y_)

    # Probe weight matrix W: (n_classes, hidden_dim)
    W     = clf.coef_   # (204, D)
    # SVD to get the subspace spanned by W's rows
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    # Vt rows are the right singular vectors (the subspace to project out)
    rank  = min(len(S), W.shape[0])
    V_top = Vt[:rank].T   # (D, rank) — columns span the probe's row space

    # Nullspace projection: P = I - V_top V_top^T
    P = np.eye(X.shape[1]) - V_top @ V_top.T

    # Verify: probe on projected features should be near chance
    X_proj = X_ @ P.T
    clf_verify = LogisticRegression(max_iter=500, C=1.0, random_state=42,
                                    solver='lbfgs')
    clf_verify.fit(X_proj, y_)
    from sklearn.metrics import accuracy_score
    acc_after = accuracy_score(y_, clf_verify.predict(X_proj))
    chance    = 1.0 / len(le.classes_)
    print(f"  Probe accuracy before erasure: {clf.score(X_, y_):.4f}")
    print(f"  Probe accuracy after erasure:  {acc_after:.4f}  (chance={chance:.4f})")

    # Return P in the ORIGINAL (un-scaled) space
    # P acts on normalized features, so we need: P_orig @ x = sc.inverse_transform(P @ sc.transform(x))
    # For hook use, we store sc parameters and P separately
    return P, sc.mean_, sc.scale_


# ── Translation with hooks ─────────────────────────────────────────────────────

def translate_with_erasure(model, tok, srcs, P, mean_, scale_, apply_at_layers,
                            max_length=128, batch_size=16):
    """
    Translate with nullspace projection applied to encoder hidden states.

    apply_at_layers: set of layer indices (0 = embedding, 1..N = transformer layers)
                     at which to apply the projection.
    """
    P_tensor     = torch.tensor(P,     dtype=torch.float32).to(model.device)
    mean_tensor  = torch.tensor(mean_,  dtype=torch.float32).to(model.device)
    scale_tensor = torch.tensor(scale_, dtype=torch.float32).to(model.device)

    def make_hook(layer_idx):
        def hook(module, input, output):
            if layer_idx not in apply_at_layers:
                return output
            # output is a tuple; first element is hidden states (B, T, D)
            hs = output[0] if isinstance(output, tuple) else output
            # Normalize, project, denormalize
            hs_norm   = (hs - mean_tensor) / scale_tensor
            hs_proj   = hs_norm @ P_tensor.T
            hs_denorm = hs_proj * scale_tensor + mean_tensor
            if isinstance(output, tuple):
                return (hs_denorm,) + output[1:]
            return hs_denorm
        return hook

    # Register hooks
    hooks = []
    encoder = model.model.encoder
    # Layer 0: hook on the embedding output (via first layer's input attention_mask trick)
    # Easier: hook on each encoder layer's output
    for i, layer in enumerate(encoder.layers):
        h = layer.register_forward_hook(make_hook(i + 1))  # layers 1..N
        hooks.append(h)
    # For embedding layer (layer 0), hook on the embed_tokens + positional
    if 0 in apply_at_layers:
        def embed_hook(module, input, output):
            hs = output if not isinstance(output, tuple) else output[0]
            hs_norm   = (hs - mean_tensor) / scale_tensor
            hs_proj   = hs_norm @ P_tensor.T
            hs_denorm = hs_proj * scale_tensor + mean_tensor
            return hs_denorm
        h = encoder.embed_tokens.register_forward_hook(embed_hook)
        hooks.append(h)

    model.eval()
    preds = []
    try:
        with torch.no_grad():
            for i in range(0, len(srcs), batch_size):
                batch  = srcs[i:i+batch_size]
                inputs = tok(batch, return_tensors='pt', padding=True,
                             truncation=True, max_length=max_length).to(model.device)
                out    = model.generate(**inputs, max_length=max_length)
                preds.extend(tok.decode(t, skip_special_tokens=True) for t in out)
    finally:
        for h in hooks:
            h.remove()
    return preds


def translate_no_hook(model, tok, srcs, max_length=128, batch_size=16):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(srcs), batch_size):
            batch  = srcs[i:i+batch_size]
            inputs = tok(batch, return_tensors='pt', padding=True,
                         truncation=True, max_length=max_length).to(model.device)
            out    = model.generate(**inputs, max_length=max_length)
            preds.extend(tok.decode(t, skip_special_tokens=True) for t in out)
    return preds


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(preds, refs, srcs):
    from sacrebleu import corpus_bleu
    from sacrebleu.metrics import CHRF
    bleu = corpus_bleu(preds, [[r] for r in refs]).score
    chrf = CHRF().corpus_score(preds, [[r] for r in refs]).score
    comet_mean, comet_std = None, None
    if COMET_MODEL and srcs:
        try:
            out = COMET_MODEL.predict(
                [{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
                batch_size=32, gpus=1 if torch.cuda.is_available() else 0)
            comet_mean = float(np.mean(out.scores))
            comet_std  = float(np.std(out.scores))
        except Exception as e:
            print(f"  ⚠ COMET: {e}")
    return bleu, chrf, comet_mean, comet_std


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    radical_map = load_radical_map()

    # Build character probe set (same 3000 chars as main probing experiments)
    print("Loading WMT19 for character frequencies...")
    ds   = load_dataset('wmt19', 'zh-en', split='train[:50000]')
    freq = Counter()
    for ex in ds:
        for ch in ex['translation']['zh']:
            if ch in radical_map:
                freq[ch] += 1
    chars = [ch for ch, _ in freq.most_common(N_CHARS) if ch in radical_map]
    print(f"  {len(chars)} probe characters")

    y = [radical_map[c] for c in chars]

    # Load model
    print(f"\nLoading {OPUS_ID}...")
    tok   = MarianTokenizer.from_pretrained(OPUS_ID)
    model = MarianMTModel.from_pretrained(OPUS_ID).to(device)
    n_layers = len(model.model.encoder.layers)
    print(f"  Encoder layers: {n_layers}")

    # Encode characters for probe
    print("\nEncoding probe characters...")
    X = encode_chars_opus(chars, tok, model, device)
    print(f"  Representation shape: {X.shape}")

    # Compute nullspace projection
    print("\nComputing nullspace projection...")
    P, mean_, scale_ = compute_nullspace_projection(X, y)
    print(f"  Projection matrix: {P.shape}")

    # Random-subspace control: same rank, random orthogonal basis (seed fixed for reproducibility)
    D = X.shape[1]
    rank_rs = len(np.unique(y))   # 204, matches probe subspace rank
    np.random.seed(42)
    G = np.random.randn(D, rank_rs)
    Q, _ = np.linalg.qr(G)
    V_rand = Q[:, :rank_rs]       # (D, rank_rs) — orthonormal columns
    P_rand = np.eye(D) - V_rand @ V_rand.T
    print(f"  Random-subspace control projection: {P_rand.shape}, rank={rank_rs}")

    # Load test data
    print("\nLoading test data...")
    ds_full  = load_dataset('wmt19', 'zh-en', split='train')
    df       = pd.DataFrame([{'zh': ex['translation']['zh'],
                               'en': ex['translation']['en']}
                              for ex in ds_full.select(range(3000))])
    sh       = df.sample(frac=1, random_state=42).reset_index(drop=True)
    test_df  = sh.iloc[:500]
    zh_sents = test_df['zh'].tolist()
    en_sents = test_df['en'].tolist()
    print(f"  {len(zh_sents)} test sentences")

    results = []

    # Condition 1: Baseline (no erasure)
    print("\n--- Baseline (no erasure) ---")
    preds_base = translate_no_hook(model, tok, zh_sents)
    bleu, chrf, comet, comet_std = evaluate(preds_base, en_sents, zh_sents)
    print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}" + (f"  COMET={comet:.4f}" if comet else ""))
    results.append(dict(condition='baseline', apply_layers='none',
                        bleu=bleu, chrf=chrf, comet=comet, comet_std=comet_std))

    # Condition 2: Erase at ALL encoder layers simultaneously
    print("\n--- Baseline + full erasure (all layers) ---")
    all_layers = set(range(n_layers + 1))   # 0 = embed, 1..N = transformer layers
    preds_erased = translate_with_erasure(model, tok, zh_sents, P, mean_, scale_, all_layers)
    bleu, chrf, comet, comet_std = evaluate(preds_erased, en_sents, zh_sents)
    print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}" + (f"  COMET={comet:.4f}" if comet else ""))
    results.append(dict(condition='erased_all', apply_layers='all',
                        bleu=bleu, chrf=chrf, comet=comet, comet_std=comet_std))

    # Condition 3: Erase at embedding layer only
    print("\n--- Baseline + erasure at embedding only (layer 0) ---")
    preds_embed = translate_with_erasure(model, tok, zh_sents, P, mean_, scale_, {0})
    bleu, chrf, comet, comet_std = evaluate(preds_embed, en_sents, zh_sents)
    print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}" + (f"  COMET={comet:.4f}" if comet else ""))
    results.append(dict(condition='erased_embed', apply_layers='0',
                        bleu=bleu, chrf=chrf, comet=comet, comet_std=comet_std))

    # Condition 3.5: Random-subspace control at embedding layer (matched rank, random basis)
    print("\n--- Random-subspace control at embedding only (layer 0) ---")
    preds_rand = translate_with_erasure(model, tok, zh_sents, P_rand, mean_, scale_, {0})
    bleu, chrf, comet, comet_std = evaluate(preds_rand, en_sents, zh_sents)
    print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}" + (f"  COMET={comet:.4f}" if comet else ""))
    results.append(dict(condition='random_subspace', apply_layers='0',
                        bleu=bleu, chrf=chrf, comet=comet, comet_std=comet_std))

    # Condition 4: Layer-by-layer erasure (find where radical info matters most)
    for layer_idx in range(n_layers + 1):
        label = 'embed' if layer_idx == 0 else f'layer{layer_idx}'
        print(f"\n--- Erasure at layer {layer_idx} ({label}) ---")
        preds_l = translate_with_erasure(model, tok, zh_sents, P, mean_, scale_, {layer_idx})
        bleu, chrf, comet, comet_std = evaluate(preds_l, en_sents, zh_sents)
        print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}" + (f"  COMET={comet:.4f}" if comet else ""))
        results.append(dict(condition=f'erased_layer{layer_idx}', apply_layers=str(layer_idx),
                            bleu=bleu, chrf=chrf, comet=comet, comet_std=comet_std))

    df_out = pd.DataFrame(results)
    out    = OUT_DIR / 'concept_erasure_results.csv'
    df_out.to_csv(out, index=False)
    print(f"\n✓ Saved {out}")
    print(df_out[['condition','bleu','chrf','comet']].to_string(index=False))


if __name__ == '__main__':
    main()
