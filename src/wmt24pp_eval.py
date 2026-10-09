"""wmt24pp_eval.py — Contamination-controlled comparison on WMT24++ (google/wmt24pp, en-zh_CN; released 2025, after
Qwen2.5's training cutoff). Direction: the Chinese human translation is the SOURCE and the English original the
reference (translationese source; stated in the paper). Affected segments only (contain an NLLB-unknown char).
Systems: NLLB-{600M,3.3B} untouched; NLLB + frozen new embeddings (rows from results/unk_v3_rows/<m>/mean_cjk_newrows.pt,
trained on the WMT19 mined pairs); Qwen2.5-7B-Instruct zero-shot (same prompt as llm_decomp_zeroshot.py).
Metrics: name targets, content-word targets (same definitions as the main experiments), COMET-22.
Output: results/wmt24pp_eval.csv, results/wmt24pp_preds.json"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

import content_words as CW
import name_recovery as N
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
PROMPT = eval(re.search(r'^PROMPT = (".*")$', (ROOT / 'src' / 'llm_decomp_zeroshot.py').read_text(), re.M).group(1))


def main():
    w = load_dataset('google/wmt24pp', 'en-zh_CN', split='train')
    w = [r for r in w if not r['is_bad_source']]
    cfg0 = U.MODELS['nllb-3.3B']; ntok = AutoTokenizer.from_pretrained(cfg0['id'], **cfg0['tok_kw'])
    unknown = {c for c in U.cjk_range() if ntok.unk_token_id in ntok(c, add_special_tokens=False)['input_ids']}
    zh = [r['target'] for r in w if unknown & set(r['target'])]; en = [r['source'] for r in w if unknown & set(r['target'])]
    names = [N.targets(z, e, unknown) for z, e in zip(zh, en)]
    citems = CW.content_items(zh, en, unknown)
    P = {}
    for m in ['nllb-600M', 'nllb-3.3B']:
        cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
        bf = m == 'nllb-3.3B'
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf):
            P[f'{m}|untouched'] = U.translate(model, tok, zh, cfg['bos'])
        R = torch.load(ROOT / 'results' / 'unk_v3_rows' / m / 'mean_cjk_newrows.pt')
        model.resize_token_embeddings(R['start'] + len(R['chars']))
        with torch.no_grad():
            model.get_input_embeddings().weight[R['start']:] = R['rows'].to(model.get_input_embeddings().weight)
        newmap = dict(zip(R['chars'], range(R['start'], R['start'] + len(R['chars']))))
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf):
            P[f'{m}|new_embeddings'] = U.translate(model, tok, zh, cfg['bos'], newmap)
        del model; torch.cuda.empty_cache()
    qid = 'Qwen/Qwen2.5-7B-Instruct'
    qt = AutoTokenizer.from_pretrained(qid, padding_side='left')
    qm = AutoModelForCausalLM.from_pretrained(qid, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    prompts = [qt.apply_chat_template([{'role': 'user', 'content': PROMPT.format(src=x)}], tokenize=False, add_generation_prompt=True) for x in zh]
    out = []
    for i in range(0, len(prompts), 32):
        enc = qt(prompts[i:i + 32], return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad():
            g = qm.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=qt.eos_token_id)
        out += [t.strip() for t in qt.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)]
    P['qwen2.5-7b|zero-shot'] = out
    del qm; torch.cuda.empty_cache()
    from comet import download_model, load_from_checkpoint
    comet = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    rows = []
    ntot = sum(len(t) for t in names)
    for k, pr in P.items():
        sc = comet.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(zh, pr, en)], batch_size=64, gpus=1, progress_bar=False).scores
        nh = sum(sum(bool(re.search(rf'\b{re.escape(w_)}\b', pr[i])) for w_ in names[i]) for i in range(len(zh)))
        ch = np.mean([any(CW.gloss_re(g).search(pr[i]) for g in tg) for i, _, _, tg in citems]) if citems else float('nan')
        rows.append(dict(system=k, n_segments=len(zh), name_targets=ntot, names=nh / max(ntot, 1), content_items=len(citems),
                         content=float(ch), comet=float(np.mean(sc))))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / 'results' / 'wmt24pp_eval.csv', index=False)
    json.dump({'zh': zh, 'en': en, 'preds': P}, open(ROOT / 'results' / 'wmt24pp_preds.json', 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
