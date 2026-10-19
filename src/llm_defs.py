"""llm_defs.py — Short English definitions of CJK characters written by an LLM (Qwen2.5-7B-Instruct, greedy), a richer
meaning source than the first CC-CEDICT gloss for the zero-data prior. One definition per character for every
character NLLB knows or that is unknown in the test pool (the prior's fit set and targets), plus the forgetting
pilots' characters. Prompt asks for the meaning only (no pinyin, no examples), at most about 12 words.
Output: data/llm_defs.json {char: definition}"""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
PROMPT = ('What does the Chinese character {c} mean? Answer with a short English definition of its most common meanings '
          '(at most 12 words). Do not give pinyin, examples, or explanations.')
ntok = AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M')
known = [c for c in U.cjk_range() if ntok.unk_token_id not in ntok(c, add_special_tokens=False)['input_ids']]
held = U.load_heldout(); test_unk = sorted({c for z in held.zh for c in z if c in set(U.cjk_range())} - set(known))
extra = set()
for st in ['zh-nllb', 'ja-nllb']:
    fp = ROOT / 'data' / 'forget' / st / 'meta.json'
    if fp.exists(): extra |= set(json.load(open(fp))['F'])
chars = sorted(set(known) | set(test_unk) | extra)
tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct', padding_side='left')
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-7B-Instruct', torch_dtype=torch.bfloat16, device_map='cuda').eval()
out = {}
prompts = [tok.apply_chat_template([{'role': 'user', 'content': PROMPT.format(c=c)}], tokenize=False, add_generation_prompt=True) for c in chars]
for i in range(0, len(prompts), 64):
    enc = tok(prompts[i:i + 64], return_tensors='pt', padding=True).to('cuda')
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
    for c, t in zip(chars[i:i + 64], tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
        out[c] = t.strip().split('\n')[0].strip().rstrip('.')
    if i % 640 == 0: print(i, len(chars), chars[i], out[chars[i]], flush=True)
json.dump(out, open(ROOT / 'data' / 'llm_defs.json', 'w'), ensure_ascii=False, indent=0)
print('done', len(out))
