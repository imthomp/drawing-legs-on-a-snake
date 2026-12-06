"""cantonese_judge.py — Judge the Cantonese case study's translations (notes/prereg_cantonese.md) with the paper's
word-level prompt (llm_word_judge.messages), the 27 zero-data characters marked; JUDGE_MODEL selects the judge.
Per model: judged-correct share per condition, and paired bootstrap (10,000 resamples over sentences) for prior - mean and
teacher - mean, primary (zho_Hans tag) and secondary (yue_Hant tag). Writes results/cantonese/<model>/judge<JTAG>.json.
Usage: PYTHONPATH=src JUDGE_MODEL=... python src/cantonese_judge.py nllb-600M nllb-3.3B"""
import json
import sys
from pathlib import Path

import numpy as np

from cantonese import ZERO_CHARS

ROOT = Path(__file__).resolve().parent.parent


def paired_bootstrap(a, b, B=10_000, seed=0):
    """Mean of a - b with a two-sided bootstrap p over paired items."""
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d))); bm = d[idx].mean(1)
    return dict(diff=float(d.mean()), ci=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                p=float(min(1, 2 * min((bm <= 0).mean(), (bm >= 0).mean()))))


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llm_word_judge import JTAG, JUDGE, mark, messages
    tok = AutoTokenizer.from_pretrained(JUDGE, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map='cuda').eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ['yes', 'Yes']]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ['no', 'No']]
    zero = set(ZERO_CHARS)
    for m in sys.argv[1:]:
        d = json.load(open(ROOT / 'results' / 'cantonese' / m / 'preds.json', encoding='utf-8'))
        res = {'model': m, 'judge': JUDGE, 'n': len(d['zh']), 'rates': {}, 'p_yes': {}}
        for cond, hyps in d['conditions'].items():
            items = [dict(src=mark(z, zero), ref=e, hyp=h) for z, e, h in zip(d['zh'], d['en'], hyps)]
            prompts = [tok.apply_chat_template(messages(it), tokenize=False, add_generation_prompt=True) for it in items]
            ps = []
            for i in range(0, len(prompts), 16):
                enc = tok(prompts[i:i + 16], return_tensors='pt', padding=True).to('cuda')
                with torch.no_grad():
                    lp = model(**enc).logits[:, -1].float().log_softmax(-1)
                py, pn = lp[:, yes].exp().sum(1), lp[:, no].exp().sum(1); ps += (py / (py + pn)).cpu().tolist()
            res['p_yes'][cond] = ps; res['rates'][cond] = float(np.mean(np.array(ps) > .5))
        ok = {c: (np.array(v) > .5).astype(float) for c, v in res['p_yes'].items()}
        res['tests'] = {f'{x}-mean{t}': paired_bootstrap(ok[x + t], ok['mean' + t]) for t in ['', '|yue_tag'] for x in ['prior', 'teacher']}
        json.dump(res, open(ROOT / 'results' / 'cantonese' / m / f'judge{JTAG}.json', 'w'), indent=1)
        print(m, JUDGE, res['rates'], {k: (round(v['diff'], 3), round(v['p'], 3)) for k, v in res['tests'].items()}, flush=True)


if __name__ == '__main__':
    main()
