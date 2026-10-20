"""lowres_targets.py — Does the fix help when the target is a low-resource language? The new rows sit on the source side,
so the rows trained on Chinese-English pairs (results/unk_v3_rows/<model>/mean_cjk_newrows.pt, frozen model) are applied
unchanged with a different forced target tag. FLORES+ devtest (multi-parallel), sentences whose Chinese contains a
character unknown to the model; targets Swahili, Yoruba, Amharic, Zulu, Lao, and French as a high-resource control.
Systems: untouched NLLB, NLLB + fix, Qwen2.5-7B-Instruct zero-shot (the size-unmatched LLM alternative).
  translate MODEL      NLLB untouched and + fix, all targets
  qwen                 Qwen2.5-7B on the union of affected sentences
  score                chrF++ (corpus; paired bootstrap over sentences, 2000 resamples) and COMET-22 where XLM-R covers
                       the target; writes results/lowres/lowres_stats.json
Usage: PYTHONPATH=src python src/lowres_targets.py translate nllb-600M | qwen | score"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results' / 'lowres'; OUT.mkdir(parents=True, exist_ok=True)
TGT = {'swh_Latn': 'Swahili', 'yor_Latn': 'Yoruba', 'amh_Ethi': 'Amharic', 'zul_Latn': 'Zulu', 'lao_Laoo': 'Lao', 'fra_Latn': 'French'}
COMET_OK = {'swh_Latn', 'amh_Ethi', 'lao_Laoo', 'fra_Latn'}  # XLM-R pretraining languages (Yoruba, Zulu absent)
NLLB = ['nllb-600M', 'nllb-3.3B']


def flores(lang):
    f = sorted(glob.glob(str(Path.home() / '.cache/huggingface/hub/datasets--openlanguagedata--flores_plus/snapshots/*/devtest' / f'{lang}.jsonl')))[0]
    return [json.loads(l)['text'] for l in open(f, encoding='utf-8')]


def affected(m):
    from transformers import AutoTokenizer
    import unk_embedding_init as U
    cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
    return [i for i, z in enumerate(flores('cmn_Hans')) if unknown & set(z)]


def translate_nllb(m):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import unk_embedding_init as U
    cfg = U.MODELS[m]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    if m == 'nllb-3.3B': model = model.to(torch.bfloat16)
    idx = affected(m); zh = flores('cmn_Hans'); src = [zh[i] for i in idx]
    R = torch.load(ROOT / 'results' / 'unk_v3_rows' / m / 'mean_cjk_newrows.pt'); start = R['start']
    newmap = dict(zip(R['chars'], range(start, start + len(R['chars']))))
    res = {'idx': idx}
    for t in TGT: res[f'untouched|{t}'] = U.translate(model, tok, src, t)
    model.resize_token_embeddings(start + len(R['chars']))
    with torch.no_grad(): model.get_input_embeddings().weight[start:] = R['rows'].to(model.get_input_embeddings().weight)
    for t in TGT: res[f'fix|{t}'] = U.translate(model, tok, src, t, newmap); print(m, t, flush=True)
    json.dump(res, open(OUT / f'preds_{m}.json', 'w'), ensure_ascii=False)


def translate_qwen():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = 'Qwen/Qwen2.5-7B-Instruct'; tok = AutoTokenizer.from_pretrained(mid, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).cuda().eval()
    idx = sorted(set().union(*[json.load(open(OUT / f'preds_{m}.json'))['idx'] for m in NLLB])); zh = flores('cmn_Hans')
    res = {'idx': idx}
    for t, name in TGT.items():
        prompts = [tok.apply_chat_template([{'role': 'user', 'content': f'Translate the following Chinese text into {name}. Output only the {name} translation.\n\n{zh[i]}'}],
                                           tokenize=False, add_generation_prompt=True) for i in idx]
        out = []
        for b in range(0, len(prompts), 16):
            enc = tok(prompts[b:b + 16], return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad(): g = model.generate(**enc, max_new_tokens=256, do_sample=False)
            out += [s.strip() for s in tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)]
        res[f'qwen7b|{t}'] = out; print('qwen', t, flush=True)
    json.dump(res, open(OUT / 'preds_qwen7b.json', 'w'), ensure_ascii=False)


def score():
    from sacrebleu.metrics import CHRF
    chrf = CHRF(word_order=2); rng = np.random.default_rng(0)
    Q = json.load(open(OUT / 'preds_qwen7b.json')); qpos = {i: k for k, i in enumerate(Q['idx'])}
    comet = None
    try:
        from comet import download_model, load_from_checkpoint
        comet = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    except Exception as e: print('COMET unavailable:', e)
    zh = flores('cmn_Hans'); stats = {}
    for m in NLLB:
        P = json.load(open(OUT / f'preds_{m}.json')); idx = P['idx']; stats[m] = {'n': len(idx)}
        for t in TGT:
            ref = flores(t); refs = [ref[i] for i in idx]
            hyp = {'untouched': P[f'untouched|{t}'], 'fix': P[f'fix|{t}'], 'qwen7b': [Q[f'qwen7b|{t}'][qpos[i]] for i in idx]}
            # sentence-level chrF++ statistics, so the corpus score can be bootstrapped exactly
            st = {s: np.array([chrf._extract_corpus_statistics([h], [[r]])[0] for h, r in zip(hs, refs)]) for s, hs in hyp.items()}
            corp = lambda a: chrf._compute_score_from_stats(list(a.sum(0))).score
            B = rng.integers(0, len(idx), (2000, len(idx)))
            row = {s: corp(a) for s, a in st.items()}
            for a_, b_ in [('fix', 'untouched'), ('fix', 'qwen7b')]:
                d = np.array([corp(st[a_][b]) - corp(st[b_][b]) for b in B])
                row[f'{a_}-{b_}'] = row[a_] - row[b_]; row[f'{a_}-{b_}_ci'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                row[f'{a_}-{b_}_p'] = float(2 * min((d <= 0).mean(), (d >= 0).mean()))
            if comet is not None and t in COMET_OK:
                for s, hs in hyp.items():
                    row[f'comet_{s}'] = float(comet.predict([{'src': zh[i], 'mt': h, 'ref': r} for i, h, r in zip(idx, hs, refs)], batch_size=32, gpus=1, progress_bar=False).system_score)
            stats[m][t] = row; print(m, t, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    json.dump(stats, open(OUT / 'lowres_stats.json', 'w'), indent=1)


if __name__ == '__main__':
    {'translate': lambda: translate_nllb(sys.argv[2]), 'qwen': translate_qwen, 'score': score}[sys.argv[1]]()
