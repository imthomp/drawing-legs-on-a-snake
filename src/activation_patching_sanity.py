"""
activation_patching_sanity.py — Does the paper's patching method work even when it should?

Self-patch: baseline (raw Chinese) input, patched with the baseline's OWN mean-pooled states.
A valid patching method must leave quality ~unchanged here. If COMET collapses to the
radical-input level, the method cannot distinguish anything and the "input-level
irreversibility" claim is unsupported.

  as_run  : exactly activation_patching.translate_with_patched_encoder_mean (layers[L] output
            replaced by pooled hidden_states[L] — off by one)
  aligned : layers[L] output replaced by pooled hidden_states[L+1] (its own space)
"""
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sacrebleu import corpus_bleu
from transformers import MarianMTModel, MarianTokenizer

import activation_patching as AP

model = MarianMTModel.from_pretrained(AP.OPUS_ID).cuda().eval()
tok = MarianTokenizer.from_pretrained(AP.OPUS_ID)
ds = load_dataset('wmt19', 'zh-en', split='train').select(range(3000))
df = pd.DataFrame([{'zh': e['translation']['zh'], 'en': e['translation']['en']} for e in ds])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
zh, en = df['zh'].tolist()[:AP.N_SENTS], df['en'].tolist()[:AP.N_SENTS]  # same sentences as the paper
states = AP.encode_sentences(model, tok, zh)
n = len(model.model.encoder.layers)


def comet(preds):
    return float(np.mean(AP.COMET_MODEL.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in
                                                zip(zh, preds, en)], batch_size=64, gpus=1).scores))


rows = [dict(condition='baseline', layer='none', comet=comet(AP.translate_no_hook(model, tok, zh)))]
rows.append(dict(condition='radical_no_patch', layer='none',
                 comet=comet(AP.translate_no_hook(model, tok, [AP.to_radical(s) for s in zh]))))
for L in range(n):
    p = AP.translate_with_patched_encoder_mean(model, tok, zh, states, {L})
    rows.append(dict(condition='self_patch_as_run', layer=L + 1, comet=comet(p), bleu=corpus_bleu(p, [en]).score))
    shifted = [s[1:] for s in states]  # index L now points at hidden_states[L+1]
    p = AP.translate_with_patched_encoder_mean(model, tok, zh, shifted, {L})
    rows.append(dict(condition='self_patch_aligned', layer=L + 1, comet=comet(p), bleu=corpus_bleu(p, [en]).score))
    print(rows[-2], rows[-1], flush=True)
out = pd.DataFrame(rows)
out.to_csv(AP.OUT_DIR / 'activation_patching_sanity.csv', index=False)
print(out.to_string(index=False))
