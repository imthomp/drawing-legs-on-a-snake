"""
correlation_probe_mt.py — Does radical encoding confidence predict MT degradation?

Hypothesis: characters whose radicals are more strongly encoded by the pretrained model
are hurt MORE when decomposed, because the model is disrupting a better-established
representation.

Method:
  1. Per-character radical encoding confidence: re-train linear probe on saved
     representations, extract P(correct radical | character representation) per char.
  2. Per-character MT degradation: translate 500-sentence test set with pretrained
     (no fine-tuning) models under baseline and radicals; compute sentence-level
     COMET; for each character, average ΔCOMET across sentences it appears in.
  3. Spearman correlation between confidence and ΔCOMET.

Expected: negative correlation — higher encoding confidence → more hurt by decomposition.

Output: results/probing/correlation_results.csv, correlation_plot.pdf
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'HF_DATASETS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR     = PROJECT_DIR / 'results' / 'probing'

# ── Radical map (reuse from probe_radicals.py) ────────────────────────────────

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


# ── Step 1: Per-character probe confidence ────────────────────────────────────

def get_probe_confidence(npz_path, radical_map):
    """Return {char: P(correct_radical)} using saved representations."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, LabelEncoder

    data   = np.load(npz_path, allow_pickle=True)
    reps   = data['reps']
    chars  = list(data['chars'])
    labels = np.array([radical_map[c] for c in chars])

    le      = LabelEncoder()
    y       = le.fit_transform(labels)
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(reps)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42, solver='lbfgs')
    clf.fit(X_scaled, y)

    probs = clf.predict_proba(X_scaled)  # (n_chars, n_classes)
    confidence = {}
    for i, char in enumerate(chars):
        true_class = y[i]
        confidence[char] = float(probs[i, true_class])

    print(f"  Probe confidence: mean={np.mean(list(confidence.values())):.4f}  "
          f"median={np.median(list(confidence.values())):.4f}")
    return confidence


# ── Step 2: Per-character MT degradation ─────────────────────────────────────

def get_mt_degradation(model_key, test_sentences, test_refs, apply_radicals, comet_model, device):
    """
    Translate test set under baseline and radicals using pretrained model (no fine-tuning).
    Return {char: mean ΔCOMET} across sentences containing that character.
    """
    from transformers import MarianTokenizer, MarianMTModel, AutoTokenizer, AutoModelForSeq2SeqLM

    MODEL_CONFIGS = {
        'opus-mt': {
            'tok_cls': MarianTokenizer, 'tok_id': 'Helsinki-NLP/opus-mt-zh-en',
            'model_cls': MarianMTModel, 'model_id': 'Helsinki-NLP/opus-mt-zh-en',
            'src_lang': None,
        },
        'nllb-600M': {
            'tok_cls': AutoTokenizer, 'tok_id': 'facebook/nllb-200-distilled-600M',
            'model_cls': AutoModelForSeq2SeqLM, 'model_id': 'facebook/nllb-200-distilled-600M',
            'src_lang': 'zho_Hans',
        },
    }
    cfg = MODEL_CONFIGS[model_key]

    tok_kwargs = {}
    if cfg['src_lang']:
        tok_kwargs['src_lang'] = cfg['src_lang']
    tok   = cfg['tok_cls'].from_pretrained(cfg['tok_id'], **tok_kwargs)
    model = cfg['model_cls'].from_pretrained(cfg['model_id']).to(device).eval()

    def translate(sources, batch_size=32):
        preds = []
        for i in range(0, len(sources), batch_size):
            batch = sources[i:i+batch_size]
            enc   = tok(batch, return_tensors='pt', padding=True,
                        truncation=True, max_length=128).to(device)
            gen_kwargs = {'max_new_tokens': 128}
            if cfg['src_lang']:
                gen_kwargs['forced_bos_token_id'] = tok.convert_tokens_to_ids('eng_Latn')
            with torch.no_grad():
                out = model.generate(**enc, **gen_kwargs)  # noqa: F821
            preds.extend(tok.batch_decode(out, skip_special_tokens=True))
        return preds

    def comet_scores(srcs, preds, refs):
        out = comet_model.predict(
            [{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
            batch_size=32, gpus=1 if device == 'cuda' else 0)
        return np.array(out.scores)

    # Baseline translation
    print(f"  Translating baseline ({len(test_sentences)} sentences)...")
    base_preds  = translate(test_sentences)
    base_scores = comet_scores(test_sentences, base_preds, test_refs)

    # Radical translation (depth-1, same as main experiments)
    radical_src = [apply_radicals(s) for s in test_sentences]
    print("  Translating radicals...")
    rad_preds   = translate(radical_src)
    rad_scores  = comet_scores(test_sentences, rad_preds, test_refs)

    delta_scores = rad_scores - base_scores  # negative = radicals hurt this sentence
    print(f"  Mean ΔCOMET (radicals - baseline): {delta_scores.mean():.4f}")

    # Per-character degradation: average ΔCOMET over sentences containing each character
    char_deltas = defaultdict(list)
    for sent, delta in zip(test_sentences, delta_scores):
        seen = set()
        for ch in sent:
            if '一' <= ch <= '鿿' and ch not in seen:
                char_deltas[ch].append(delta)
                seen.add(ch)

    char_mean_delta = {ch: float(np.mean(deltas))
                       for ch, deltas in char_deltas.items()
                       if len(deltas) >= 3}   # require ≥3 sentences for stability

    print(f"  Characters with ≥3 test appearances: {len(char_mean_delta)}")
    del model
    torch.cuda.empty_cache()
    return char_mean_delta


# ── Step 3: Correlate ─────────────────────────────────────────────────────────

def correlate_and_plot(model_key, confidence, char_deltas, radical_map):
    common = [ch for ch in confidence if ch in char_deltas and ch in radical_map]
    print(f"\n  Characters in both sets: {len(common)}")

    conf_vals  = np.array([confidence[ch]    for ch in common])
    delta_vals = np.array([char_deltas[ch]   for ch in common])

    r, p = stats.spearmanr(conf_vals, delta_vals)
    print(f"  Spearman r = {r:.4f}  p = {p:.4f}")

    # Save per-character table
    df = pd.DataFrame({
        'char':             common,
        'probe_confidence': conf_vals,
        'mean_delta_comet': delta_vals,
        'radical':          [radical_map[ch] for ch in common],
    }).sort_values('probe_confidence', ascending=False)
    out_csv = OUT_DIR / f'correlation_{model_key}.csv'
    df.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

    # Plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(conf_vals, delta_vals, alpha=0.4, s=20, color='steelblue')
        m, b = np.polyfit(conf_vals, delta_vals, 1)
        xs = np.linspace(conf_vals.min(), conf_vals.max(), 100)
        ax.plot(xs, m * xs + b, 'r-', linewidth=1.5,
                label=f'Spearman r={r:.3f}, p={p:.3f}')
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        ax.set_xlabel('Probe confidence (P(correct radical))')
        ax.set_ylabel('Mean ΔCOMET (radicals − baseline)')
        ax.set_title(f'{model_key}: radical encoding vs. MT degradation')
        ax.legend()
        fig.tight_layout()
        plot_path = OUT_DIR / f'correlation_{model_key}.pdf'
        fig.savefig(plot_path)
        print(f"  Saved {plot_path}")
        plt.close()
    except Exception as e:
        print(f"  Plot failed: {e}")

    return r, p


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    sys.path.insert(0, str(PROJECT_DIR / 'src'))
    from encoder import LinguisticEncoder

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    # Load COMET
    from comet import download_model, load_from_checkpoint
    comet_model = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    print("✓ COMET loaded\n")

    # Load radical map
    radical_map = load_radical_map(PROJECT_DIR / 'data' / 'kRSUnicode.txt')
    print(f"✓ Radical map: {len(radical_map)} chars\n")

    # Load encoder for radical decomposition (depth-1, matching main experiments)
    encoder = LinguisticEncoder(
        ids_path=str(PROJECT_DIR / 'data' / 'ids.txt'),
        sp_model_path=str(PROJECT_DIR / 'data' / 'zh_sp.model'),
    )
    def apply_radicals(text): return encoder.to_radicals(text, depth=1)

    # Load test set (same split as all other experiments)
    from datasets import load_dataset
    ds = load_dataset('wmt19', 'zh-en', split='train')
    pairs = [{'zh': ex['translation']['zh'], 'en': ex['translation']['en']} for ex in ds]
    np.random.seed(0)
    idx = np.random.permutation(len(pairs))
    test_pairs = [pairs[i] for i in idx[:500]]
    test_src   = [p['zh'] for p in test_pairs]
    test_refs  = [p['en'] for p in test_pairs]
    print(f"✓ Test set: {len(test_src)} sentences\n")

    results = []
    for model_key in ['opus-mt', 'nllb-600M']:
        print(f"\n{'='*60}\nModel: {model_key}\n{'='*60}")

        # Step 1: probe confidence
        npz_path = OUT_DIR / f'radical_reps_{model_key}.npz'
        print("Step 1: probe confidence")
        confidence = get_probe_confidence(npz_path, radical_map)

        # Step 2: per-character MT degradation
        print("\nStep 2: MT degradation")
        char_deltas = get_mt_degradation(
            model_key, test_src, test_refs, apply_radicals, comet_model, device)

        # Step 3: correlate
        print("\nStep 3: correlation")
        r, p = correlate_and_plot(model_key, confidence, char_deltas, radical_map)

        results.append({'model': model_key, 'spearman_r': round(r, 4),
                        'p_value': round(p, 4), 'n_chars': sum(
                            1 for ch in confidence if ch in char_deltas)})

    summary = pd.DataFrame(results)
    summary.to_csv(OUT_DIR / 'correlation_results.csv', index=False)
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    print(summary.to_string(index=False))
    print("\n✓ Saved correlation_results.csv")


if __name__ == '__main__':
    main()
