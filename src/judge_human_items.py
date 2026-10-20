"""judge_human_items.py — Run the LLM word judge (JUDGE_MODEL env; default Qwen2.5-32B) on exactly the human-evaluation
items: for every item in human_eval/word_eval/items.csv and every system (key.csv), the source with the SAME 【】
marking the annotators see, the reference, and that system's output. Used to calibrate the judges against the human
labels (ANALYSIS_PLAN.md amendment 3). Output: results/judge_human_items{JTAG}.csv"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import llm_word_judge as J

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / 'human_eval' / 'word_eval'
items = list(csv.DictReader(open(D / 'items.csv', encoding='utf-8'))) + list(csv.DictReader(open(D / 'items_zerodata.csv', encoding='utf-8')))
key = {r['item']: r for r in csv.DictReader(open(D / 'key.csv', encoding='utf-8'))}
key |= {r['item']: dict(r, seen='zerodata') for r in csv.DictReader(open(D / 'key_zerodata.csv', encoding='utf-8'))}  # rows 101-160
tok = AutoTokenizer.from_pretrained(J.JUDGE, padding_side='left')
model = AutoModelForCausalLM.from_pretrained(J.JUDGE, torch_dtype=torch.bfloat16, device_map='cuda').eval()
yes = [tok.encode(w, add_special_tokens=False)[0] for w in ['yes', 'Yes']]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ['no', 'No']]
cells = []
for it in items:
    k = key[it['item']]
    for pos in [p for p in 'ABCD' if k.get(p)]:  # zero-data rows (amendment 6) have only A, B
        cells.append(dict(item=int(it['item']), kind=k['kind'], seen=k['seen'], position=pos, system=k[pos],
                          src=it['chinese (word in 【】)'], ref=it['reference'], hyp=it[f'output_{pos}']))
prompts = [tok.apply_chat_template(J.messages(c), tokenize=False, add_generation_prompt=True) for c in cells]
sc = []
for i in range(0, len(prompts), 16):
    enc = tok(prompts[i:i + 16], return_tensors='pt', padding=True).to('cuda')
    with torch.no_grad():
        lp = model(**enc).logits[:, -1].float().log_softmax(-1)
    py, pn = lp[:, yes].exp().sum(1), lp[:, no].exp().sum(1); sc += (py / (py + pn)).cpu().tolist()
out = pd.DataFrame([{k: v for k, v in c.items() if k not in ('src', 'ref', 'hyp')} | {'p_yes': s} for c, s in zip(cells, sc)])
out.to_csv(ROOT / 'results' / f'judge_human_items{J.JTAG}.csv', index=False)
print(out.assign(ok=out.p_yes > .5).groupby(['kind', 'system']).ok.mean().round(3).to_string())
