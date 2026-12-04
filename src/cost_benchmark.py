"""cost_benchmark.py — Deployment cost on the same GPU: NLLB-600M / NLLB-3.3B with the frozen fix (new rows from
results/unk_v3_rows/<m>/mean_cjk_newrows.pt) vs Qwen2.5-1.5B / 7B-Instruct zero-shot (prompt of qwen_heldout.py), all
greedy, batch 32, max 256 new tokens, bf16 for every model, on the 1,914 NLLB-affected held-out sentences.
Reports parameters, peak GPU memory, wall-clock seconds and sentences/second (after a warm-up batch).
Output: results/cost_benchmark.json (also records the GPU name)."""
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
PROMPT = eval(re.search(r'^PROMPT = (".*")$', (ROOT / 'src' / 'llm_decomp_zeroshot.py').read_text(), re.M).group(1))
cfg = U.MODELS['nllb-600M']; ntok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
oov = {c for c in U.cjk_range() if ntok.unk_token_id in ntok(c, add_special_tokens=False)['input_ids']}
h = U.load_heldout(); src = [z for z in h.zh if oov & set(z)]
res = dict(gpu=torch.cuda.get_device_name(0), n_sentences=len(src), batch=32)


def timed(fn):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time(); fn(); torch.cuda.synchronize()
    return time.time() - t, torch.cuda.max_memory_allocated() / 2**30


for m in ['nllb-600M', 'nllb-3.3B']:
    c = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(c['id'], **c['tok_kw'])
    model = AutoModelForSeq2SeqLM.from_pretrained(c['id'], torch_dtype=torch.bfloat16).cuda().eval()
    R = torch.load(ROOT / 'results' / 'unk_v3_rows' / m / 'mean_cjk_newrows.pt'); start = R['start']
    model.resize_token_embeddings(start + len(R['chars']))
    with torch.no_grad(): model.get_input_embeddings().weight[start:] = R['rows'].to(model.device, torch.bfloat16)
    newmap = dict(zip(R['chars'], range(start, start + len(R['chars']))))
    U.translate(model, tok, src[:32], c['bos'], newmap)  # warm-up
    sec, mem = timed(lambda: U.translate(model, tok, src, c['bos'], newmap))  # noqa: F821
    res[m + '+fix'] = dict(params=sum(p.numel() for p in model.parameters()), peak_gib=mem, seconds=sec, sent_per_s=len(src) / sec)
    print(m, res[m + '+fix'], flush=True); del model; torch.cuda.empty_cache()
for mid in ['Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-7B-Instruct']:
    tok = AutoTokenizer.from_pretrained(mid, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    prompts = [tok.apply_chat_template([{'role': 'user', 'content': PROMPT.format(src=x)}], tokenize=False, add_generation_prompt=True) for x in src]
    def run(ps):
        for i in range(0, len(ps), 32):
            enc = tok(ps[i:i + 32], return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad(): model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)  # noqa: F821
    run(prompts[:32])
    sec, mem = timed(lambda: run(prompts))
    res[mid.split('/')[-1]] = dict(params=sum(p.numel() for p in model.parameters()), peak_gib=mem, seconds=sec, sent_per_s=len(src) / sec)
    print(mid, res[mid.split('/')[-1]], flush=True); del model; torch.cuda.empty_cache()
json.dump(res, open(ROOT / 'results' / 'cost_benchmark.json', 'w'), indent=1)
