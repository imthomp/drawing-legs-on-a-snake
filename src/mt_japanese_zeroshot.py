"""
mt_japanese_zeroshot.py — Zero-shot Japanese→English MT with kanji decomposition.

Tests whether applying Kangxi radical decomposition to Japanese kanji in the
INPUT of a pretrained NLLB-200 model degrades translation quality, mirroring
the Chinese experiment but on a typologically distinct language.

No fine-tuning — this is a pure encoding/representation test on the pretrained model.
Uses Flores+ ja-en (devtest, 1012 sentences).

Output: results/japanese_zeroshot_results.csv
"""
import os, warnings
warnings.filterwarnings('ignore')
os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'TOKENIZERS_PARALLELISM': 'false', 'HF_DATASETS_OFFLINE': '1'})

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR    = PROJECT_DIR / 'data'
OUT_DIR     = PROJECT_DIR / 'results'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_DIR / 'src'))
from encoder import LinguisticEncoder

NLLB_ID  = 'facebook/nllb-200-distilled-600M'
SRC_LANG = 'jpn_Jpn'
TGT_LANG = 'eng_Latn'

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
    print(f"⚠ COMET unavailable: {e}")


def apply_radical_decomposition(text):
    """Decompose kanji characters in Japanese text into Kangxi radical sequences."""
    result = []
    for ch in text:
        if 0x4E00 <= ord(ch) <= 0x9FFF:
            decomposed = _ENCODER.to_radicals(ch)
            result.append(decomposed)
        else:
            result.append(ch)
    return ''.join(result)


def translate_batch(model, tok, srcs, tgt_lang, max_length=256, batch_size=16):
    forced_bos = tok.convert_tokens_to_ids(tgt_lang)
    model.eval()
    preds = []
    for i in range(0, len(srcs), batch_size):
        batch  = srcs[i:i+batch_size]
        inputs = tok(batch, return_tensors='pt', padding=True,
                     truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, forced_bos_token_id=forced_bos,
                                 max_length=max_length)
        preds.extend(tok.decode(t, skip_special_tokens=True) for t in out)
    return preds


def comet_score(preds, refs, srcs):
    if COMET_MODEL is None:
        return None, None
    try:
        out = COMET_MODEL.predict(
            [{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
            batch_size=32, gpus=1 if torch.cuda.is_available() else 0)
        return float(np.mean(out.scores)), float(np.std(out.scores))
    except Exception as e:
        print(f"  ⚠ COMET: {e}")
        return None, None


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("\nLoading Flores+ ja-en...")
    ds_ja = load_dataset('openlanguagedata/flores_plus', 'jpn_Jpan', split='devtest')
    ds_en = load_dataset('openlanguagedata/flores_plus', 'eng_Latn', split='devtest')
    ja_sents = [ex['text'] for ex in ds_ja]
    en_sents = [ex['text'] for ex in ds_en]
    print(f"  {len(ja_sents)} sentence pairs")

    print("\nLoading NLLB-200...")
    tok   = AutoTokenizer.from_pretrained(NLLB_ID, src_lang=SRC_LANG)  # noqa: F841
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_ID).to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters())/1e6:.0f}M")

    # Apply decompositions
    ja_baseline = ja_sents
    ja_radical  = [apply_radical_decomposition(s) for s in ja_sents]

    # Stats on decomposition
    n_kanji = sum(1 for s in ja_sents for ch in s if 0x4E00 <= ord(ch) <= 0x9FFF)
    n_decomposed = sum(len(apply_radical_decomposition(ch)) - 1
                       for s in ja_sents for ch in s if 0x4E00 <= ord(ch) <= 0x9FFF)
    print(f"  Kanji in corpus: {n_kanji}, total extra tokens from decomposition: {n_decomposed}")

    results = []
    for rep_name, srcs in [('baseline', ja_baseline), ('radicals', ja_radical)]:
        print(f"\n--- {rep_name} ---")
        # Re-tokenize with correct src_lang
        tok2 = AutoTokenizer.from_pretrained(NLLB_ID, src_lang=SRC_LANG)
        preds = translate_batch(model, tok2, srcs, TGT_LANG)

        from sacrebleu import corpus_bleu
        from sacrebleu.metrics import CHRF
        bleu  = corpus_bleu(preds, [[r] for r in en_sents]).score
        chrf  = CHRF().corpus_score(preds, [[r] for r in en_sents]).score
        comet_mean, comet_std = comet_score(preds, en_sents, ja_sents)

        print(f"  BLEU={bleu:.2f}  chrF={chrf:.2f}"
              + (f"  COMET={comet_mean:.4f}±{comet_std:.4f}" if comet_mean else ""))

        results.append(dict(
            representation=rep_name,
            n_sentences=len(ja_sents),
            bleu=round(bleu, 3),
            chrf=round(chrf, 3),
            comet=round(comet_mean, 4) if comet_mean else None,
            comet_std=round(comet_std, 4) if comet_std else None,
        ))

        # Save first 10 examples
        for i in range(min(5, len(preds))):
            print(f"  [{i}] {srcs[i][:60]}  →  {preds[i][:60]}")

    df  = pd.DataFrame(results)
    out = OUT_DIR / 'japanese_zeroshot_results.csv'
    df.to_csv(out, index=False)
    print(f"\n✓ Saved {out}")
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
