"""madlad_heldout.py — A model with almost no gap as a reference on the NLLB-affected set: MADLAD-400 3B (lacks few common
characters), untouched, greedy, on the held-out sentences NLLB-3.3B cannot represent (same subset and order as the other
reference systems). Output: results/unk_v3/nllb-3.3B/madlad_heldout_affected_step0.json (predictions + COMET-22) and
results/madlad_bench_outputs.jsonl ({id, hyp} for release/score.py). Also records how many of these sentences contain a
character MADLAD itself cannot read."""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
cfg = U.MODELS['nllb-3.3B']; ntok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
oov = {c for c in U.cjk_range() if ntok.unk_token_id in ntok(c, add_special_tokens=False)['input_ids']}
h = U.load_heldout(); h = h[[bool(oov & set(s)) for s in h['zh']]].reset_index(drop=True)
mc = U.MODELS['madlad-3b']; tok = AutoTokenizer.from_pretrained(mc['id'], **mc['tok_kw'])
moov = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
model = AutoModelForSeq2SeqLM.from_pretrained(mc['id']).cuda().eval()
preds = U.translate(model, tok, list(h.zh), mc['bos'])
del model; torch.cuda.empty_cache()
from comet import download_model, load_from_checkpoint
comet = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
sc = comet.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(h.zh, preds, h.en)], batch_size=64, gpus=1, progress_bar=False).scores
n_m = sum(bool(moov & set(z)) for z in h.zh)
json.dump({'predictions': preds, 'comet_scores': list(map(float, sc)), 'model': mc['id'], 'n_madlad_unknown_sents': n_m},
          open(ROOT / 'results' / 'unk_v3' / 'nllb-3.3B' / 'madlad_heldout_affected_step0.json', 'w'), ensure_ascii=False)
bench = {json.loads(l)['source']: json.loads(l)['id'] for l in open(ROOT / 'release' / 'oov_benchmark_zh_en.jsonl', encoding='utf-8')}
with open(ROOT / 'results' / 'madlad_bench_outputs.jsonl', 'w', encoding='utf-8') as f:
    for z, p in zip(h.zh, preds):
        if z in bench: f.write(json.dumps({'id': bench[z], 'hyp': p}, ensure_ascii=False) + '\n')
print(len(preds), 'COMET', np.mean(sc), 'MADLAD-unknown sentences', n_m, '|', preds[0][:100])
