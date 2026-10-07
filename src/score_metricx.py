"""score_metricx.py — MetricX-24 (hybrid-large v2p6, reference-based) on the held-out affected outputs of every
coverage-fix condition (results/unk_v3/<model>/<cond>_heldout_affected_step*.json, final step).
Follows google-research/metricx (MetricX-24): input "source: .. candidate: .. reference: ..", EOS removed,
score = logit of token 250089 at the first decoder step, clamped to [0, 25]; LOWER is better.
Writes <cond>_heldout_affected_metricx.json next to each prediction file; skips files already scored.
Usage: PYTHONPATH=src python src/score_metricx.py [--check]"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, MT5ForConditionalGeneration

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results' / 'unk_v3'
CKPT, TOK = 'google/metricx-24-hybrid-large-v2p6-bfloat16', 'google/mt5-large'  # mT5 sizes share one vocabulary


class MetricX:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(TOK)
        self.model = MT5ForConditionalGeneration.from_pretrained(CKPT, torch_dtype=torch.bfloat16).cuda().eval()

    @torch.no_grad()
    def score(self, srcs, mts, refs, bs=16):
        out = []
        texts = [f'source: {s} candidate: {m} reference: {r}' for s, m, r in zip(srcs, mts, refs)]
        for i in range(0, len(texts), bs):
            enc = [self.tok(t, max_length=1536, truncation=True)['input_ids'][:-1] for t in texts[i:i + bs]]
            L = max(map(len, enc))
            ids = torch.zeros((len(enc), L), dtype=torch.long); att = torch.zeros_like(ids)
            for j, e in enumerate(enc):
                ids[j, :len(e)] = torch.tensor(e); att[j, :len(e)] = 1
            dec = torch.zeros((len(enc), 1), dtype=torch.long)
            logits = self.model(input_ids=ids.cuda(), attention_mask=att.cuda(), decoder_input_ids=dec.cuda()).logits
            out += torch.clamp(logits[:, 0, 250089].float(), 0, 25).cpu().tolist()
        return out


def affected(model_key):
    from transformers import AutoTokenizer as T
    cfg = U.MODELS[model_key]
    tok = T.from_pretrained(cfg['id'], **cfg['tok_kw'])
    oov = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    h = U.load_heldout()
    return h[[bool(oov & set(s)) for s in h['zh']]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    mx = MetricX()
    if a.check:  # sanity: a correct translation must score better (lower) than a wrong one
        s = ['我今天去北京。'] * 3
        print(mx.score(s, ['I am going to Beijing today.', 'I went to Shanghai yesterday.', 'Banana keyboard river.'],
                       ['I am going to Beijing today.'] * 3))
        return
    for mdir in sorted(p for p in R.iterdir() if p.is_dir()):
        files = glob.glob(str(mdir / '*_heldout_affected_step*.json'))
        conds = {}
        for f in files:
            c = re.sub(r'_heldout_affected_step\d+\.json$', '', Path(f).name)
            st = int(re.search(r'step(\d+)', f).group(1))
            if c not in conds or st > conds[c][0]:
                conds[c] = (st, f)
        todo = {c: f for c, (_, f) in conds.items() if not (mdir / f'{c}_heldout_affected_metricx.json').exists()}
        if not todo:
            continue
        df = affected(mdir.name)
        for c, f in sorted(todo.items()):
            preds = json.load(open(f))['predictions']
            assert len(preds) == len(df), (mdir.name, c)
            sc = mx.score(df['zh'].tolist(), preds, df['en'].tolist())
            json.dump({'source_file': Path(f).name, 'metricx24': sc}, open(mdir / f'{c}_heldout_affected_metricx.json', 'w'))
            print(f'{mdir.name:12s} {c:16s} MetricX={np.mean(sc):.3f} (n={len(sc)})', flush=True)


if __name__ == '__main__':
    main()
