"""judge_main.py — The Qwen2.5-32B word judge (llm_word_judge.py prompt and scoring) on every Table 1 remedy for one
model, on the held-out affected sentences: judged-correct rate overall, on name-only sentences and on the rest; each
remedy vs untouched (paired sentence bootstrap, SE-based p, Holm within model). Fills the judge column of Table 1
(llm_word_judge.csv covered four NLLB-3.3B systems, judge_extra.csv five NLLB-600M ones).
Usage: python src/judge_main.py MODEL   Output: results/judge_main_<model>.csv (+ items jsonl)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from transformers import AutoModelForCausalLM, AutoTokenizer

import name_recovery as N
import unk_embedding_init as U
from analyze_v8 import holm
from llm_word_judge import JTAG, JUDGE, SYS, TMPL, mark, messages, name_only

ROOT = Path(__file__).resolve().parent.parent
CONDS = ['unk', 'lora_unk', 'selpinyin', 'lora_selpinyin', 'lora_selrad', 'lora_compemb', 'mean_cjk', 'lora_mean_cjk', 'qwen', 'qwen05', 'qwen15', 'qwen3', 'selgloss', 'lora_selgloss', 'selvariant', 'lora_selvariant']
# ONLY_CONDS=a,b,... judges only those systems (keep 'unk' first) and writes judge_main_<m><OUT_TAG>, so the main Holm
# family is untouched; PAIRS=x:y,... adds paired x - y comparisons to that file's family
import os
if os.environ.get('ONLY_CONDS'): CONDS = os.environ['ONLY_CONDS'].split(',')
OUT_TAG = os.environ.get('OUT_TAG', '')
PAIRS = [tuple(x.split(':')) for x in os.environ.get('PAIRS', '').split(',') if x]


def main():
    m = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(JUDGE, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(JUDGE, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ['yes', 'Yes']]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ['no', 'No']]

    def judge(items):
        out = []
        prompts = [tok.apply_chat_template(messages(it),
                                           tokenize=False, add_generation_prompt=True) for it in items]
        for i in range(0, len(prompts), 16):
            enc = tok(prompts[i:i + 16], return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad():
                lp = model(**enc).logits[:, -1].float().log_softmax(-1)
            py = lp[:, yes].exp().sum(1); pn = lp[:, no].exp().sum(1)
            out += (py / (py + pn)).cpu().tolist()
        return np.array(out)

    cfg = U.MODELS[m]; ntok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if ntok.unk_token_id in ntok(c, add_special_tokens=False)['input_ids']}
    held = U.load_heldout(); df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    no_flag = np.array([name_only(z, e, unknown) for z, e in zip(df.zh, df.en)])
    S, dump = {}, []
    for c in CONDS:
        p = N.final(m, c)
        if p is None:
            print('missing', c); continue
        assert len(p) == len(df), (c, len(p), len(df))
        items = [dict(src=mark(z, unknown), ref=e, hyp=h) for z, e, h in zip(df.zh, df.en, p)]
        S[c] = judge(items)
        dump += [dict(system=c, idx=k, name_only=bool(no_flag[k]), p_yes=float(S[c][k])) for k in range(len(df))]
        print(c, (S[c] > .5).mean().round(3), flush=True)
    bi = np.random.default_rng(0).integers(0, len(df), (10_000, len(df)))
    rows, fam = [], []
    for c, s in S.items():
        for sub, mk in [('all', np.ones(len(df), bool)), ('name_only', no_flag), ('other', ~no_flag)]:
            rows.append(dict(model=m, system=c, subset=sub, n=int(mk.sum()), correct=float((s[mk] > .5).mean())))
            if c != 'unk':
                d = ((s > .5).astype(float) - (S['unk'] > .5).astype(float)) * mk
                bm = d[bi].sum(1) / mk[bi].sum(1); dd = d.sum() / mk.sum()
                fam.append(dict(model=m, system=f'{c}-unk', subset=sub, n=int(mk.sum()), correct=float(dd),
                                p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
    for x, y in PAIRS:
        for sub, mk in [('all', np.ones(len(df), bool)), ('name_only', no_flag), ('other', ~no_flag)]:
            d = ((S[x] > .5).astype(float) - (S[y] > .5).astype(float)) * mk
            bm = d[bi].sum(1) / mk[bi].sum(1); dd = d.sum() / mk.sum()
            fam.append(dict(model=m, system=f'{x}-{y}', subset=sub, n=int(mk.sum()), correct=float(dd),
                            p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
    f = pd.DataFrame(fam); f['p_holm'] = holm(f.p.values)
    out = pd.concat([pd.DataFrame(rows), f]); out.to_csv(ROOT / 'results' / f'judge_main_{m}{OUT_TAG}{JTAG}.csv', index=False)
    with open(ROOT / 'results' / f'judge_main_items_{m}{OUT_TAG}{JTAG}.jsonl', 'w') as fo:
        for d in dump:
            fo.write(json.dumps(d) + '\n')
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
