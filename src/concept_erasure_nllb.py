"""
concept_erasure_nllb.py — Concept erasure replication on NLLB-200-distilled-600M.

Mirrors concept_erasure.py (opus-mt) exactly: fit a linear probe for Kangxi radical
membership on encoder representations of 3000 frequent Chinese characters, compute the
nullspace projection P, apply P as a forward hook at each encoder layer independently
and jointly, measure COMET degradation on 500 WMT19 Zh→En sentences.

Replication purpose: the causal claim ("radical encoding is causally used in translation")
rests on one model family in the main paper. A second model family (NLLB, different
architecture, different training data, different scale) either corroborates or qualifies
the claim. If both models show the same embedding-layer sensitivity, the mechanism is
architectural, not model-specific.

Output: results/concept_erasure_nllb_results.csv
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
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR    = PROJECT_DIR / 'data'
OUT_DIR     = PROJECT_DIR / 'results'
OUT_DIR.mkdir(parents=True, exist_ok=True)

NLLB_ID  = 'facebook/nllb-200-distilled-600M'
SRC_LANG = 'zho_Hans'
TGT_LANG = 'eng_Latn'
N_CHARS  = 3000
N_TEST   = 500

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


# ── Character encoding ─────────────────────────────────────────────────────────

def encode_chars_nllb(chars, tok, model, device, batch_size=32):
    """Encode individual characters through NLLB encoder, mean-pool last_hidden_state."""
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
            hs     = enc_out.last_hidden_state          # (B, T, D)
            mask   = inputs['attention_mask'].unsqueeze(-1).float()
            pooled = (hs * mask).sum(1) / mask.sum(1)  # (B, D)
            reps.append(pooled.cpu().float().numpy())
    return np.vstack(reps)


# ── Nullspace projection ───────────────────────────────────────────────────────

def compute_nullspace_projection(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.metrics import accuracy_score

    le  = LabelEncoder()
    y_  = le.fit_transform(y)
    sc  = StandardScaler()
    X_  = sc.fit_transform(X)

    print("  Fitting probe for nullspace computation...")
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42, solver='lbfgs')
    clf.fit(X_, y_)

    W       = clf.coef_                          # (n_classes, D)
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    rank    = min(len(S), W.shape[0])
    V_top   = Vt[:rank].T                        # (D, rank)
    P       = np.eye(X.shape[1]) - V_top @ V_top.T

    X_proj  = X_ @ P.T
    clf_v   = LogisticRegression(max_iter=500, C=1.0, random_state=42, solver='lbfgs')
    clf_v.fit(X_proj, y_)
    chance  = 1.0 / len(le.classes_)
    print(f"  Probe acc before: {clf.score(X_, y_):.4f}  after: {accuracy_score(y_, clf_v.predict(X_proj)):.4f}  (chance={chance:.4f})")

    return P, sc.mean_, sc.scale_


# ── Translation ────────────────────────────────────────────────────────────────

def _tgt_id(tok):
    return tok.convert_tokens_to_ids(TGT_LANG)


def translate_no_hook(model, tok, srcs, max_length=128, batch_size=16):
    tgt = _tgt_id(tok)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(srcs), batch_size):
            batch  = srcs[i:i+batch_size]
            inputs = tok(batch, return_tensors='pt', padding=True,
                         truncation=True, max_length=max_length).to(model.device)
            out = model.generate(**inputs, forced_bos_token_id=tgt, max_length=max_length)
            preds.extend(tok.decode(t, skip_special_tokens=True) for t in out)
    return preds


def translate_with_erasure(model, tok, srcs, P, mean_, scale_, apply_at_layers,
                            max_length=128, batch_size=16):
    tgt          = _tgt_id(tok)
    P_t          = torch.tensor(P,      dtype=torch.float32).to(model.device)
    mean_t       = torch.tensor(mean_,  dtype=torch.float32).to(model.device)
    scale_t      = torch.tensor(scale_, dtype=torch.float32).to(model.device)

    def project(hs):
        hs_norm = (hs - mean_t) / scale_t
        hs_proj = hs_norm @ P_t.T
        return hs_proj * scale_t + mean_t

    def make_layer_hook(layer_idx):
        def hook(module, input, output):
            if layer_idx not in apply_at_layers:
                return output
            hs = output[0] if isinstance(output, tuple) else output
            hs = project(hs)
            return (hs,) + output[1:] if isinstance(output, tuple) else hs
        return hook

    hooks = []
    encoder = model.model.encoder
    for i, layer in enumerate(encoder.layers):
        hooks.append(layer.register_forward_hook(make_layer_hook(i + 1)))

    if 0 in apply_at_layers:
        def embed_hook(module, input, output):
            hs = output[0] if isinstance(output, tuple) else output
            hs = project(hs)
            return (hs,) + output[1:] if isinstance(output, tuple) else hs
        hooks.append(encoder.embed_tokens.register_forward_hook(embed_hook))

    model.eval()
    preds = []
    try:
        with torch.no_grad():
            for i in range(0, len(srcs), batch_size):
                batch  = srcs[i:i+batch_size]
                inputs = tok(batch, return_tensors='pt', padding=True,
                             truncation=True, max_length=max_length).to(model.device)
                out = model.generate(**inputs, forced_bos_token_id=tgt, max_length=max_length)
                preds.extend(tok.decode(t, skip_special_tokens=True) for t in out)
    finally:
        for h in hooks:
            h.remove()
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

    print(f"\nLoading {NLLB_ID}...")
    tok   = AutoTokenizer.from_pretrained(NLLB_ID, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_ID).to(device)
    n_layers = len(model.model.encoder.layers)
    print(f"  Encoder layers: {n_layers}  Params: {sum(p.numel() for p in model.parameters())/1e6:.0f}M")

    print("\nEncoding probe characters...")
    X = encode_chars_nllb(chars, tok, model, device)
    print(f"  Representation shape: {X.shape}")

    print("\nComputing nullspace projection...")
    P, mean_, scale_ = compute_nullspace_projection(X, y)
    print(f"  Projection matrix: {P.shape}")

    print("\nLoading test data (same 500-sentence split as opus-mt experiment)...")
    ds_full = load_dataset('wmt19', 'zh-en', split='train')
    df      = pd.DataFrame([{'zh': ex['translation']['zh'],
                              'en': ex['translation']['en']}
                             for ex in ds_full.select(range(3000))])
    sh      = df.sample(frac=1, random_state=42).reset_index(drop=True)
    test_df = sh.iloc[:N_TEST]
    zh_sents = test_df['zh'].tolist()
    en_sents = test_df['en'].tolist()
    print(f"  {len(zh_sents)} test sentences")

    results = []

    def run(label, condition, preds):
        bleu, chrf, comet, comet_std = evaluate(preds, en_sents, zh_sents)
        print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}" + (f"  COMET={comet:.4f}" if comet else ""))
        results.append(dict(condition=condition, apply_layers=label,
                            bleu=bleu, chrf=chrf, comet=comet, comet_std=comet_std))

    print("\n--- Baseline (no erasure) ---")
    run('none', 'baseline', translate_no_hook(model, tok, zh_sents))

    print("\n--- Erase all layers ---")
    run('all', 'erased_all',
        translate_with_erasure(model, tok, zh_sents, P, mean_, scale_,
                               set(range(n_layers + 1))))

    print("\n--- Erase embedding only (layer 0) ---")
    run('0', 'erased_embed',
        translate_with_erasure(model, tok, zh_sents, P, mean_, scale_, {0}))

    for layer_idx in range(n_layers + 1):
        label = 'embed' if layer_idx == 0 else f'layer{layer_idx}'
        print(f"\n--- Erase layer {layer_idx} ({label}) ---")
        run(str(layer_idx), f'erased_layer{layer_idx}',
            translate_with_erasure(model, tok, zh_sents, P, mean_, scale_, {layer_idx}))

    df_out = pd.DataFrame(results)
    out    = OUT_DIR / 'concept_erasure_nllb_results.csv'
    df_out.to_csv(out, index=False)
    print(f"\n✓ Saved {out}")
    print(df_out[['condition', 'bleu', 'chrf', 'comet']].to_string(index=False))


if __name__ == '__main__':
    main()
