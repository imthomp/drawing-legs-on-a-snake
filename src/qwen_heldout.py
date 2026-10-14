"""qwen_heldout.py — Byte-fallback LLM reference point on the coverage experiments: Qwen2.5-7B-Instruct, zero-shot,
on the held-out sentences NLLB cannot represent (same subset, prompt as llm_decomp_zeroshot.py, greedy).
Output: results/unk_v3/nllb-3.3B/qwen_heldout_affected_step0.json (same format as other conditions, so COMET,
MetricX and name recovery treat it as one more system on the NLLB-affected set)."""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import unk_embedding_init as U
import re

ROOT = Path(__file__).resolve().parent.parent
# same prompt as llm_decomp_zeroshot.py (read from source; importing it would load finetune_experiment_v8)
PROMPT = eval(re.search(r'^PROMPT = (".*")$', (ROOT / 'src' / 'llm_decomp_zeroshot.py').read_text(), re.M).group(1))


def main(model_id='Qwen/Qwen2.5-7B-Instruct'):
    cfg = U.MODELS['nllb-3.3B']
    ntok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    oov = {c for c in U.cjk_range() if ntok.unk_token_id in ntok(c, add_special_tokens=False)['input_ids']}
    h = U.load_heldout()
    h = h[[bool(oov & set(s)) for s in h['zh']]].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(model_id, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    prompts = [tok.apply_chat_template([{'role': 'user', 'content': PROMPT.format(src=x)}], tokenize=False,
                                       add_generation_prompt=True) for x in h['zh']]
    preds = []
    for i in range(0, len(prompts), 32):
        enc = tok(prompts[i:i + 32], return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
        preds += [t.strip() for t in tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)]
    del model; torch.cuda.empty_cache()
    from comet import download_model, load_from_checkpoint
    comet = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    sc = comet.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(h['zh'], preds, h['en'])],
                       batch_size=64, gpus=1, progress_bar=False).scores
    tag = 'qwen' if model_id.endswith('7B-Instruct') else 'qwen' + re.search(r'-([0-9.]+)B-', model_id).group(1).replace('.', '')  # qwen05, qwen15, qwen3
    json.dump({'predictions': preds, 'comet_scores': list(map(float, sc)), 'model': model_id},
              open(ROOT / 'results' / 'unk_v3' / 'nllb-3.3B' / f'{tag}_heldout_affected_step0.json', 'w'), ensure_ascii=False)
    print(len(preds), 'COMET', np.mean(sc), '|', preds[0][:100])


if __name__ == '__main__':
    import sys
    main(*sys.argv[1:2])  # optional model id: size-matched byte-fallback references (Qwen2.5-0.5B/1.5B/3B-Instruct)
