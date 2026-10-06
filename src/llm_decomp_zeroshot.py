"""
llm_decomp_zeroshot.py — Does sub-character decomposition hurt an LLM translator too? (zero-shot, prompted)

Same newstest sample, same input transforms as finetune_experiment_v8 (CJK-only); the prompt is fixed
across representations (the model is not told which encoding is used — the analogue of feeding a
decomposed string to an MT model). Greedy decoding. COMET wmt22-comet-da against the original source.
Output: results/predictions_llm_zs/{model}_{rep}_preds.json, results/llm_zs_results.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import finetune_experiment_v8 as V   # apply_rep, load_data, COMET

ROOT = Path(__file__).resolve().parent.parent
PROMPT = "Translate the following Chinese text into English. Output only the English translation.\n\n{src}"
REPS = ['baseline', 'morphemes', 'sentencepiece', 'radicals', 'cangjie', 'wubi', 'pinyin', 'byte', 'random_index']


def main(model_id, short):
    tok = AutoTokenizer.from_pretrained(model_id, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    test, _, _, _ = V.load_data()
    srcs, refs = test['chinese'].tolist(), test['english'].tolist()
    out_dir = ROOT / 'results' / 'predictions_llm_zs'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rep in REPS:
        inp = V.apply_rep(srcs, rep)
        prompts = [tok.apply_chat_template([{'role': 'user', 'content': PROMPT.format(src=x)}],
                                           tokenize=False, add_generation_prompt=True) for x in inp]
        preds = []
        for i in range(0, len(prompts), 32):
            enc = tok(prompts[i:i + 32], return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
            preds += [t.strip() for t in tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)]
        sc = V.COMET.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
                             batch_size=64, gpus=1, progress_bar=False).scores
        rows.append(dict(model=short, rep=rep, comet=float(np.mean(sc))))
        json.dump({'model': short, 'rep': rep, 'sources': srcs, 'inputs': inp, 'predictions': preds,
                   'references': refs, 'comet_scores': list(map(float, sc))},
                  open(out_dir / f'{short}_{rep}_preds.json', 'w'), ensure_ascii=False)
        print(f'  {short} {rep:14s} COMET={np.mean(sc):.4f}', flush=True)
        pd.DataFrame(rows).to_csv(ROOT / 'results' / f'llm_zs_results_{short}.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_id', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--short', default='qwen2.5-7b')
    a = ap.parse_args()
    main(a.model_id, a.short)
