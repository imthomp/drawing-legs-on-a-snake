"""judge_extra.py — Same Qwen2.5-32B word judge as llm_word_judge.py, on sets it did not cover:
  main600   — NLLB-600M main remedies (unk, lora_unk, lora_selpinyin, mean_cjk, lora_mean_cjk), held-out affected set
  hant_<m>_<v> — traditional-script remedies (results/unk_hant/<m>), FLORES+ cmn_Hant / yue_Hant affected sentences
  wmt24pp   — WMT24++ (post-Qwen2.5) systems from results/wmt24pp_preds.json
Paired bootstrap vs the untouched system (SE-based p, Holm within set). Output: results/judge_extra.csv (+ items jsonl)"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from transformers import AutoModelForCausalLM, AutoTokenizer

import name_recovery as N
import unk_embedding_init as U
from analyze_v8 import holm
from llm_word_judge import JUDGE, SYS, TMPL, mark

ROOT = Path(__file__).resolve().parent.parent


def last(p):
    fs = glob.glob(str(p))
    return json.load(open(max(fs, key=lambda x: int(re.search(r'step(\d+)', x).group(1))))) if fs else None


def main():
    tok = AutoTokenizer.from_pretrained(JUDGE, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(JUDGE, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ['yes', 'Yes']]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ['no', 'No']]

    def judge(items):
        out = []
        prompts = [tok.apply_chat_template([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': TMPL.format(**it)}],
                                           tokenize=False, add_generation_prompt=True) for it in items]
        for i in range(0, len(prompts), 16):
            enc = tok(prompts[i:i + 16], return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad():
                lp = model(**enc).logits[:, -1].float().log_softmax(-1)
            py = lp[:, yes].exp().sum(1); pn = lp[:, no].exp().sum(1)
            out += (py / (py + pn)).cpu().tolist()
        return np.array(out)

    ntok = AutoTokenizer.from_pretrained(U.MODELS['nllb-600M']['id'], **U.MODELS['nllb-600M']['tok_kw'])
    unknown = {c for c in U.cjk_range() if ntok.unk_token_id in ntok(c, add_special_tokens=False)['input_ids']}
    sets = {}
    held = U.load_heldout(); dm = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    sets['main600'] = (list(dm.zh), list(dm.en), 'unk', {c: N.final('nllb-600M', c) for c in ['unk', 'lora_unk', 'lora_selpinyin', 'mean_cjk', 'lora_mean_cjk']})
    for m in ['nllb-600M', 'nllb-3.3B']:
        for v in ['cmn', 'yue']:
            dh = U.load_hant(v); dh = dh[[bool(unknown & set(z)) for z in dh.zh]].reset_index(drop=True)
            P = {}
            for c in ['unk', 'lora_unk', 'mean_cjk', 'lora_mean_cjk', 'lora_selpinyin', 'lora_comp_nbrs']:
                d = last(ROOT / 'results' / 'unk_hant' / m / f'{c}_hant_{v}_affected_step*.json')
                if d:
                    P[c] = d['predictions']
            sets[f'hant_{m}_{v}'] = (list(dh.zh), list(dh.en), 'unk', P)
    w = json.load(open(ROOT / 'results' / 'wmt24pp_preds.json'))
    sets['wmt24pp'] = (w['zh'], w['en'], 'nllb-3.3B|untouched', w['preds'])
    rows, dump = [], []
    for name, (zh, en, ref, P) in sets.items():
        S = {}
        for sysname, preds in P.items():
            items = [dict(src=mark(z, unknown), ref=e, hyp=h) for z, e, h in zip(zh, en, preds)]
            S[sysname] = judge(items)
            dump += [dict(set=name, system=sysname, idx=k, p_yes=float(S[sysname][k])) for k in range(len(items))]
            rows.append(dict(set=name, system=sysname, n=len(zh), correct=float((S[sysname] > 0.5).mean())))
            print(name, sysname, rows[-1]['correct'], flush=True)
        bi = np.random.default_rng(0).integers(0, len(zh), (10_000, len(zh)))
        fam = []
        for sysname, s in S.items():
            if sysname == ref:
                continue
            d = (s > 0.5).astype(float) - (S[ref] > 0.5).astype(float); bm = d[bi].mean(1)
            fam.append(dict(set=name, system=f'{sysname}-{ref}', n=len(zh), correct=float(d.mean()), p=float(2 * norm.sf(abs(d.mean()) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
        f = pd.DataFrame(fam); f['p_holm'] = holm(f.p.values); rows += f.to_dict('records')
    pd.DataFrame(rows).to_csv(ROOT / 'results' / 'judge_extra.csv', index=False)
    with open(ROOT / 'results' / 'judge_extra_items.jsonl', 'w') as fo:
        for d in dump:
            fo.write(json.dumps(d) + '\n')


if __name__ == '__main__':
    main()
