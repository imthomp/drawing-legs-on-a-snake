"""
error_analysis.py — Worst-degraded sentences under radical decomposition.

Translates 500-sentence test set (same split as all experiments) under baseline
and radicals (depth-1) for both pretrained models. Saves per-sentence COMET
scores and extracts the 50 worst-degraded sentences for qualitative analysis.

Output:
  results/error_analysis/sentence_scores_{model}.csv
  results/error_analysis/worst_50_{model}.csv
  results/error_analysis/error_summary.csv
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'HF_DATASETS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import (MarianTokenizer, MarianMTModel,
                          AutoTokenizer, AutoModelForSeq2SeqLM)

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR     = PROJECT_DIR / 'results' / 'error_analysis'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_DIR / 'src'))
from encoder import LinguisticEncoder

MODEL_CONFIGS = {
    'opus-mt': {
        'tok_cls':   MarianTokenizer,
        'tok_id':    'Helsinki-NLP/opus-mt-zh-en',
        'model_cls': MarianMTModel,
        'model_id':  'Helsinki-NLP/opus-mt-zh-en',
        'src_lang':  None,
    },
    'nllb-600M': {
        'tok_cls':   AutoTokenizer,
        'tok_id':    'facebook/nllb-200-distilled-600M',
        'model_cls': AutoModelForSeq2SeqLM,
        'model_id':  'facebook/nllb-200-distilled-600M',
        'src_lang':  'zho_Hans',
    },
}


def translate(model, tok, sources, src_lang, device, batch_size=64):
    model.eval()
    preds = []
    for i in range(0, len(sources), batch_size):
        batch = sources[i:i+batch_size]
        enc   = tok(batch, return_tensors='pt', padding=True,
                    truncation=True, max_length=128).to(device)
        gen_kwargs = {'max_new_tokens': 128}
        if src_lang:
            gen_kwargs['forced_bos_token_id'] = tok.convert_tokens_to_ids('eng_Latn')
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        preds.extend(tok.batch_decode(out, skip_special_tokens=True))
    return preds


def comet_score_sentences(comet_model, srcs, preds, refs, device, batch_size=64):
    out = comet_model.predict(
        [{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
        batch_size=batch_size, gpus=1 if device == 'cuda' else 0)
    return np.array(out.scores)


def categorize_error(src, base_pred, rad_pred, delta):
    """Simple heuristic to label the failure mode."""
    if len(rad_pred.strip()) < 5:
        return 'empty/truncated'
    # Check if radical strings leaked into output
    radical_chars = set('⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻')
    if any(c in rad_pred for c in radical_chars):
        return 'radical_leak'
    if len(rad_pred) < 0.4 * len(base_pred):
        return 'much_shorter'
    if delta < -0.8:
        return 'catastrophic'
    if delta < -0.5:
        return 'severe'
    return 'moderate'


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    # COMET
    from comet import download_model, load_from_checkpoint
    comet_model = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    print("✓ COMET loaded")

    # Encoder
    encoder = LinguisticEncoder(
        ids_path=str(PROJECT_DIR / 'data' / 'ids.txt'),
        sp_model_path=str(PROJECT_DIR / 'data' / 'zh_sp.model'),
    )

    # Test set
    from datasets import load_dataset
    ds    = load_dataset('wmt19', 'zh-en', split='train')
    pairs = [{'zh': ex['translation']['zh'], 'en': ex['translation']['en']} for ex in ds]
    np.random.seed(0)
    idx        = np.random.permutation(len(pairs))
    test_pairs = [pairs[i] for i in idx[:500]]
    test_src   = [p['zh'] for p in test_pairs]
    test_refs  = [p['en'] for p in test_pairs]
    radical_src = [encoder.to_radicals(s, depth=1) for s in test_src]
    print(f"✓ Test set: {len(test_src)} sentences\n")

    all_summaries = []

    for model_key, cfg in MODEL_CONFIGS.items():
        print(f"\n{'='*60}\nModel: {model_key}\n{'='*60}")

        tok_kwargs = {}
        if cfg['src_lang']:
            tok_kwargs['src_lang'] = cfg['src_lang']
        tok   = cfg['tok_cls'].from_pretrained(cfg['tok_id'], **tok_kwargs)
        model = cfg['model_cls'].from_pretrained(cfg['model_id']).to(device).eval()

        print("  Translating baseline...")
        base_preds = translate(model, tok, test_src, cfg['src_lang'], device)
        print("  Translating radicals...")
        rad_preds  = translate(model, tok, radical_src, cfg['src_lang'], device)

        # Score both conditions in one COMET call (avoids loading Lightning twice)
        print("  Scoring with COMET (both conditions in one pass)...")
        combined = (
            [{'src': s, 'mt': p, 'ref': r}
             for s, p, r in zip(test_src, base_preds, test_refs)]
          + [{'src': s, 'mt': p, 'ref': r}
             for s, p, r in zip(test_src, rad_preds, test_refs)]
        )
        combined_out = comet_model.predict(
            combined, batch_size=64,
            gpus=1 if device == 'cuda' else 0)
        all_scores = np.array(combined_out.scores)
        base_scores = all_scores[:len(test_src)]
        rad_scores  = all_scores[len(test_src):]
        delta       = rad_scores - base_scores

        print(f"  Mean ΔCOMET: {delta.mean():.4f}  "
              f"min: {delta.min():.4f}  max: {delta.max():.4f}")

        # Per-sentence dataframe
        df = pd.DataFrame({
            'sent_idx':         range(len(test_src)),
            'source_zh':        test_src,
            'radical_src':      radical_src,
            'reference':        test_refs,
            'baseline_pred':    base_preds,
            'radicals_pred':    rad_preds,
            'baseline_comet':   base_scores,
            'radicals_comet':   rad_scores,
            'delta_comet':      delta,
        })
        df['error_type'] = [
            categorize_error(s, b, r, d)
            for s, b, r, d in zip(test_src, base_preds, rad_preds, delta)
        ]

        scores_path = OUT_DIR / f'sentence_scores_{model_key}.csv'
        df.to_csv(scores_path, index=False)
        print(f"  Saved {scores_path}")

        # Worst 50
        worst50 = df.nsmallest(50, 'delta_comet').copy()
        worst_path = OUT_DIR / f'worst_50_{model_key}.csv'
        worst50.to_csv(worst_path, index=False)
        print(f"  Saved {worst_path}")

        # Error type breakdown
        err_counts = df['error_type'].value_counts().to_dict()
        print(f"  Error types: {err_counts}")
        worst_err  = worst50['error_type'].value_counts().to_dict()
        print(f"  Worst-50 error types: {worst_err}")

        all_summaries.append({
            'model':          model_key,
            'mean_delta':     round(float(delta.mean()), 4),
            'median_delta':   round(float(np.median(delta)), 4),
            'pct_neg':        round(float((delta < 0).mean()), 4),
            'mean_worst10':   round(float(df.nsmallest(10,'delta_comet')['delta_comet'].mean()), 4),
            **{f'err_{k}': v for k, v in err_counts.items()},
        })

        del model
        torch.cuda.empty_cache()

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(OUT_DIR / 'error_summary.csv', index=False)
    print(f"\n✓ Saved error_summary.csv")
    print(summary_df.to_string(index=False))


if __name__ == '__main__':
    main()
