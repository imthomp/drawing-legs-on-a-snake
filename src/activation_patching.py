"""
activation_patching.py — Causal intervention: layer-by-layer activation patching.

Goal: locate WHERE in the opus-mt encoder the radical-structure information
is causally important for translation. Method: take the BASELINE encoder states
and the RADICAL-DECOMPOSED encoder states for the same semantic content, then
patch specific layers' activations from baseline into the radical run and measure
how much translation quality is RECOVERED.

The sequence-length mismatch between baseline and radical inputs (radical inputs
are longer because one character → several radical tokens) is handled by:
  (a) Working with MEAN-POOLED encoder states per sentence (single summary vector)
  (b) Patching the pooled state into the cross-attention (key/value) path

Interpretation:
  - If patching layer L from baseline into the radical run recovers COMET,
    then the damage happens at or before layer L.
  - The earliest layer where patching gives full recovery = locus of the damage.

Complementary to concept_erasure.py:
  - Erasure: does removing radical info from baseline's own states hurt quality?
  - Patching: does restoring baseline states into radical's run recover quality?

Output: results/activation_patching_results.csv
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
from encoder import LinguisticEncoder

OPUS_ID   = 'Helsinki-NLP/opus-mt-zh-en'
N_SENTS   = 300   # test sentences (enough for stable COMET; patching is expensive)

_ENCODER = LinguisticEncoder(
    ids_path      = str(DATA_DIR / 'ids.txt')   if (DATA_DIR / 'ids.txt').exists()   else None,
    sp_model_path = str(DATA_DIR / 'zh_sp.model') if (DATA_DIR / 'zh_sp.model').exists() else None,
)

COMET_MODEL = None
try:
    from comet import download_model, load_from_checkpoint
    COMET_MODEL = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    print("✓ COMET loaded")
except Exception as e:
    print(f"⚠ COMET: {e}")


def to_radical(text):
    result = []
    for ch in text:
        if 0x4E00 <= ord(ch) <= 0x9FFF:
            result.append(_ENCODER.to_radicals(ch))
        else:
            result.append(ch)
    return ''.join(result)


# ── Encode and pool encoder hidden states ─────────────────────────────────────

def encode_sentences(model, tok, sents, batch_size=16, max_length=128):
    """
    Return per-layer mean-pooled encoder hidden states for a list of sentences.

    Returns: list of tensors, one per sentence.
             Each tensor is (n_layers+1, D) — one row per layer (0=embed, 1..N=transformer).
    """
    model.eval()
    all_layer_states = []   # list of (n_layers+1, D) arrays, one per sentence

    with torch.no_grad():
        for i in range(0, len(sents), batch_size):
            batch   = sents[i:i+batch_size]
            inputs  = tok(batch, return_tensors='pt', padding=True,
                          truncation=True, max_length=max_length).to(model.device)
            enc_out = model.model.encoder(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                output_hidden_states=True,
            )
            # enc_out.hidden_states: tuple of (n_layers+1) tensors, each (B, T, D)
            mask = inputs['attention_mask'].unsqueeze(-1).float()  # (B, T, 1)
            for j in range(len(batch)):
                m_j   = mask[j]                   # (T, 1)
                states = []
                for layer_hs in enc_out.hidden_states:
                    h_j  = layer_hs[j]            # (T, D)
                    pool = (h_j * m_j).sum(0) / m_j.sum(0)  # (D,)
                    states.append(pool.cpu().float().numpy())
                all_layer_states.append(np.stack(states, axis=0))  # (n_layers+1, D)

    return all_layer_states   # list of (n_layers+1, D)


# ── Generate with patched cross-attention memory ───────────────────────────────

def translate_with_patched_encoder_mean(
        model, tok, radical_sents, baseline_layer_states, patch_layer_indices,
        max_length=128, batch_size=4):
    """
    For each sentence, take the RADICAL tokenization but patch the encoder's
    pooled hidden state at the specified layers by replacing the mean-pooled
    representation with that from baseline.

    Implementation: we run the encoder with output_hidden_states=True, intercept
    the final hidden state (last layer), and for sentences where a patch applies,
    we broadcast the baseline pooled state back to token positions (all tokens
    get the same patched value).

    Note: this is an approximation — true patching would require per-token
    alignment. The mean-pool broadcast gives the cross-attention key/value
    a "corrected" summary of the encoder's understanding.
    """
    model.eval()
    preds = []

    for i in range(0, len(radical_sents), batch_size):
        batch      = radical_sents[i:i+batch_size]
        bl_states  = baseline_layer_states[i:i+batch_size]  # list of (n_layers+1, D)
        inputs     = tok(batch, return_tensors='pt', padding=True,
                         truncation=True, max_length=max_length).to(model.device)

        if not patch_layer_indices:
            # No patching — just translate normally
            with torch.no_grad():
                out = model.generate(**inputs, max_length=max_length)
            preds.extend(tok.decode(t, skip_special_tokens=True) for t in out)
            continue

        # We patch the encoder output at the LAST layer (cross-attention sees this).
        # Strategy: hook on encoder.layers[-1] to override its output with a blend
        # that replaces the token representations with the baseline mean-pool broadcast.

        # Target: the LAST patched layer index
        last_patch_layer = max(patch_layer_indices)

        # Cache baseline pooled states as tensors
        bl_tensors = [torch.tensor(bl[last_patch_layer], dtype=torch.float32,
                                   device=model.device) for bl in bl_states]  # list of (D,)

        def make_patch_hook(batch_bl_tensors, mask):
            def hook(module, input, output):
                hs = output[0] if isinstance(output, tuple) else output  # (B, T, D)
                patched = hs.clone()
                for j in range(len(batch_bl_tensors)):
                    if j >= hs.shape[0]:
                        break
                    # Broadcast baseline pooled vector to all token positions
                    bl_vec = batch_bl_tensors[j].unsqueeze(0).expand_as(hs[j])  # (T, D)
                    # Patch only non-padding positions
                    tok_mask = mask[j].unsqueeze(-1).bool()  # (T, 1)
                    patched[j] = torch.where(tok_mask, bl_vec, hs[j])
                if isinstance(output, tuple):
                    return (patched,) + output[1:]
                return patched
            return hook

        n_layers = len(model.model.encoder.layers)
        patch_layer_obj = model.model.encoder.layers[min(last_patch_layer, n_layers-1)]
        h = patch_layer_obj.register_forward_hook(
            make_patch_hook(bl_tensors, inputs['attention_mask']))

        try:
            with torch.no_grad():
                out = model.generate(**inputs, max_length=max_length)
            preds.extend(tok.decode(t, skip_special_tokens=True) for t in out)
        finally:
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


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    print("Loading test sentences...")
    ds_full  = load_dataset('wmt19', 'zh-en', split='train')
    rows     = [{'zh': ex['translation']['zh'], 'en': ex['translation']['en']}
                for ex in ds_full.select(range(3000))]
    df       = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    zh_sents = df['zh'].tolist()[:N_SENTS]
    en_sents = df['en'].tolist()[:N_SENTS]
    ra_sents = [to_radical(s) for s in zh_sents]
    print(f"  {len(zh_sents)} sentences")

    print(f"\nLoading {OPUS_ID}...")
    tok   = MarianTokenizer.from_pretrained(OPUS_ID)
    model = MarianMTModel.from_pretrained(OPUS_ID).to(device)
    n_layers = len(model.model.encoder.layers)
    print(f"  Encoder layers: {n_layers}")

    results = []

    # ── Step 1: Encode baseline sentences to get all layer hidden states ──────
    print("\nEncoding baseline sentences (all layers)...")
    bl_layer_states = encode_sentences(model, tok, zh_sents)  # list of (n_layers+1, D)
    print(f"  Done. Each sentence: {bl_layer_states[0].shape}")

    # ── Step 2: Baseline translation (no patching) ───────────────────────────
    print("\n--- Baseline (Chinese input) ---")
    preds_base = translate_no_hook(model, tok, zh_sents)
    bleu, chrf, comet, comet_std = evaluate(preds_base, en_sents, zh_sents)
    print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}" + (f"  COMET={comet:.4f}" if comet else ""))
    results.append(dict(condition='baseline', patch_layer='none',
                        bleu=bleu, chrf=chrf, comet=comet, comet_std=comet_std))

    # ── Step 3: Radical translation (no patching — damage condition) ──────────
    print("\n--- Radical (no patching — damage) ---")
    preds_rad = translate_no_hook(model, tok, ra_sents)
    bleu, chrf, comet, comet_std = evaluate(preds_rad, en_sents, zh_sents)
    print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}" + (f"  COMET={comet:.4f}" if comet else ""))
    results.append(dict(condition='radical_no_patch', patch_layer='none',
                        bleu=bleu, chrf=chrf, comet=comet, comet_std=comet_std))

    # ── Step 4: Radical + patch from baseline at each layer ──────────────────
    for layer_idx in range(n_layers):
        label = f'layer{layer_idx+1}'
        patch_set = set(range(layer_idx + 1))   # patch layers 0..layer_idx
        print(f"\n--- Radical + patch layers 0..{layer_idx} ({label}) ---")
        preds_p = translate_with_patched_encoder_mean(
            model, tok, ra_sents, bl_layer_states, patch_set)
        bleu, chrf, comet, comet_std = evaluate(preds_p, en_sents, zh_sents)
        print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}" + (f"  COMET={comet:.4f}" if comet else ""))
        results.append(dict(condition=f'patched_0_to_{layer_idx}', patch_layer=label,
                            bleu=bleu, chrf=chrf, comet=comet, comet_std=comet_std))

    df_out = pd.DataFrame(results)
    out    = OUT_DIR / 'activation_patching_results.csv'
    df_out.to_csv(out, index=False)
    print(f"\n✓ Saved {out}")
    print(df_out[['condition','bleu','chrf','comet']].to_string(index=False))


if __name__ == '__main__':
    main()
