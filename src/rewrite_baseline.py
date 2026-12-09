"""rewrite_baseline.py — Follow-up i (notes/prereg_recipe_baseline.md): an LLM rewrites each judged test sentence so it
no longer contains a held-out character, and the cell's zero-data model (held-out rows at the mean initialization)
translates the rewrite. Stages:
  prompts    CPU, project venv: data/rewrite_prompts.jsonl ({char: "<model><sp>|<i>", prompt}) for every cell
  (generate  vLLM env: src/llm_generate.py Qwen/Qwen2.5-32B-Instruct data/rewrite_prompts.jsonl data/rewrite_raw.jsonl)
  translate  GPU, project venv, per cell: post-process (fallback to the original), translate, write
             results/unk_v3_zs<sp>/<m>/zs_preds_rewrite.json and results/rewrite/<m><sp>.json
Usage: PYTHONPATH=src python src/rewrite_baseline.py prompts [--limit N]
       PYTHONPATH=src python src/rewrite_baseline.py translate --model nllb-600M --suffix _s3 [--bf16]"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CELLS = [(m, sp) for m in ['nllb-600M', 'nllb-3.3B'] for sp in ['_s3', '_s4']]
PROMPT = ('The Chinese sentence below will be translated into English by a machine translation system that cannot read '
          'these characters: {chars}. Rewrite the sentence in Simplified Chinese so that it means exactly the same thing '
          'but contains none of those characters. Use a synonym or a paraphrase; if a character is part of a name, or of a '
          'term with no synonym, write that part in pinyin with tone marks (for example 赣州 -> Gànzhōu) or describe it '
          'with other characters. Never change any other part of a name. Keep everything else unchanged. Answer with only '
          'the rewritten sentence.\n\nSentence: {zh}')  # amended after the smoke run (notes/prereg_recipe_baseline.md)


def heldout(m, sp):
    return json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars']


def sentences(m, sp):
    """The judged sentences of a cell, in the order of zs_preds_<variant>.json (same selection as llm_word_judge)."""
    from heldout_chars import test_pool
    H = set(heldout(m, sp))
    hz = test_pool('simp')
    return [z for z in hz.zh if H & set(z)]


def prompt(zh, H):
    """H: held-out characters in code-point order; only those in the sentence are named, in that order."""
    return PROMPT.format(chars='、'.join(c for c in H if c in zh), zh=zh)


def clean(raw, original, H):
    """First non-empty line without surrounding quotes/whitespace; the original if empty or a held-out char remains.
    Returns (sentence, fell_back)."""
    lines = [x.strip() for x in (raw or '').splitlines() if x.strip()]
    s = lines[0].strip().strip('"“”「」\'').strip() if lines else ''
    if s.lower().startswith('sentence:'):
        s = s[len('sentence:'):].strip()
    if not s or set(s) & set(H):
        return original, True
    return s, False


def stage_prompts(limit=None):
    rows = []
    for m, sp in CELLS:
        H = sorted(heldout(m, sp))
        for i, z in enumerate(sentences(m, sp)[:limit]):
            rows.append({'char': f'{m}{sp}|{i}', 'prompt': prompt(z, H)})
    with open(ROOT / 'data' / 'rewrite_prompts.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(len(rows), 'prompts')


def stage_translate(m, sp, bf16, limit=None):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    import unk_embedding_init as U
    out = ROOT / 'results' / f'unk_v3_zs{sp}' / m
    H = sorted(heldout(m, sp))
    zs = sentences(m, sp)[:limit]
    raw = {}
    for line in open(ROOT / 'data' / 'rewrite_raw.jsonl', encoding='utf-8'):
        r = json.loads(line)
        raw[r['char']] = r['raw']
    srcs, fb = [], 0
    for i, z in enumerate(zs):
        s, f = clean(raw.get(f'{m}{sp}|{i}'), z, H)
        srcs.append(s); fb += f
    cfg = U.MODELS[m]
    tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    R = torch.load(out / 'mean_cjk_newrows.pt'); Z = torch.load(out / 'zs_inits.pt')
    assert sorted(Z['chars']) == H
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    start = R['start']; model.resize_token_embeddings(start + len(R['chars']))
    W = model.get_input_embeddings().weight
    newmap = dict(zip(R['chars'], range(start, start + len(R['chars']))))
    with torch.no_grad():
        W[start:] = R['rows'].to(W)
        W[torch.tensor([newmap[c] for c in Z['chars']], device=W.device)] = Z['inits']['mean'].to(W)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
        preds = U.translate(model, tok, srcs, cfg['bos'], newmap)
    if limit is None:
        ref = json.load(open(out / 'zs_preds_mean.json'))['predictions']
        assert len(ref) == len(preds), (len(ref), len(preds))
        json.dump({'variant': 'rewrite', 'predictions': preds}, open(out / 'zs_preds_rewrite.json', 'w'), ensure_ascii=False)
    d = ROOT / 'results' / 'rewrite'; d.mkdir(exist_ok=True)
    json.dump({'model': m, 'split': sp, 'limit': limit, 'original': zs, 'rewritten': srcs, 'fallback': fb,
               'changed': sum(a != b for a, b in zip(zs, srcs)), 'predictions': preds},
              open(d / f'{m}{sp}{"_smoke" if limit else ""}.json', 'w'), ensure_ascii=False, indent=1)
    print(m, sp, len(zs), 'sentences, fallback', fb, 'changed', sum(a != b for a, b in zip(zs, srcs)), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['prompts', 'translate'])
    ap.add_argument('--model'); ap.add_argument('--suffix'); ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--limit', type=int, default=None, help='smoke tests only'); a = ap.parse_args()
    if a.stage == 'prompts':
        stage_prompts(a.limit)
    else:
        stage_translate(a.model, a.suffix, a.bf16, a.limit)


if __name__ == '__main__':
    main()
