"""
train_unk_embeddings.py — Train ONLY the new embedding rows for <unk> characters (NLLB, frozen model).

For each init (unk = no new embeddings; random; mean_cjk; comp_nbrs; comp_phon):
  - add new rows for every <unk>-mapped CJK char (ids appended after the vocab), init as chosen
  - freeze every parameter except the embedding matrix; zero gradients on all pre-existing rows
  - mask new ids out of the (tied) output logits so training only shapes their INPUT meaning
  - train on data/unk_train_pairs.jsonl (same data order for every init), evaluating at checkpoints
Eval: affected sentences of the newstest sample and the unseen-char set; full newstest at the end.
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
CFG = None  # set from --model
LORA_LR = 5e-5
EVAL_AT = [0, 250, 1000, 3000]
BS, MICRO, LR, MAX_LEN = 16, 8, 5e-4, 128


def run_tag(init, lora, decomp, seed, suffix='', untagged_seed=False):
    """Output file prefix. untagged_seed: leave the seed out (seed replicates write to their own --out directories)."""
    return ('lora_' if lora else '') + ({'all': 'selrad', 'known': 'selradknown', 'pinyin': 'selpinyin', 'gloss': 'selgloss', 'variant': 'selvariant'}[decomp] if decomp and init == 'unk'
                                       else 'compemb' if decomp else init) + (f'_s{seed}' if seed and not untagged_seed else '') + suffix


def main(init, lora, decomp=None, seed=0):
    tag = run_tag(init, lora, decomp, seed, TAG_SUFFIX, UNTAGGED_SEED)
    from comet import download_model, load_from_checkpoint
    comet = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(CFG['id'], **CFG['tok_kw'])
    new_chars = [c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']]
    newset = set(new_chars)
    assert not decomp or init == 'unk' or decomp == 'all'  # gloss/variant substitution: init unk only, 'new rows with decomposition = rows for unknown components'
    if decomp:  # Saunders-style: <unk>-mapped chars -> components (or pinyin), in training and evaluation sources
        from selective_heldout import decompose, to_pinyin, unknown_components
        oov = newset
        if decomp == 'pinyin':
            D = lambda x: to_pinyin(x, oov)
        elif decomp == 'gloss':  # meaning analogue of pinyin substitution: unknown char -> its CC-CEDICT gloss
            import content_words as CW
            from selective_heldout import to_gloss
            _ced = CW.load_cedict(); D = lambda x: to_gloss(x, oov, _ced)
        elif decomp == 'variant':  # unknown char -> a Unihan variant the model knows (e.g. traditional/simplified form)
            from selective_heldout import to_variant
            _var = U.load_variants(); _kn = lambda c: tok.unk_token_id not in tok(c, add_special_tokens=False)['input_ids']
            D = lambda x: to_variant(x, oov, _kn, _var)
        else:
            D = lambda x: decompose(x, oov, decomp == 'known')
        if init != 'unk':  # component-embedding arm: new rows go to the UNKNOWN COMPONENTS, not the unknown chars
            new_chars = unknown_components(oov, lambda c: tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids'])
            print(f'  component-embedding arm: {len(new_chars)} new rows for unknown components', flush=True)
    else:
        D = lambda x: x
    model = AutoModelForSeq2SeqLM.from_pretrained(CFG['id']).cuda()
    E0 = model.get_input_embeddings().weight.detach().clone().cpu()
    start = E0.shape[0]
    newmap = dict(zip(new_chars, range(start, start + len(new_chars)))) if init != 'unk' else None
    W = model.get_input_embeddings().weight

    sets = U.load_eval_sets()
    evals = {}
    for split, df in sets.items():
        m = [bool(newset & set(s)) for s in df['zh']]
        evals[f'{split}_affected'] = df[m].reset_index(drop=True)
    evals_final = {'newstest_all': sets['newstest']}
    if EVAL_HANT:  # breadth: real traditional-script test sets (FLORES+ cmn_Hant, yue_Hant), affected sentences only
        for v in ['cmn', 'yue']:
            df = U.load_hant(v)
            evals[f'hant_{v}_affected'] = df[[bool(newset & set(s)) for s in df['zh']]].reset_index(drop=True)

    if init != 'unk':
        inits, _, _ = U.build_inits(E0, tok, new_chars)
        if init == 'random':
            target = next(iter(inits['mean_cjk'].values())).norm()
            g = torch.Generator().manual_seed(0)
            vecs = torch.randn(len(new_chars), E0.shape[1], generator=g)
            vecs = vecs / vecs.norm(dim=1, keepdim=True) * target
        else:
            vecs = torch.stack([inits[init][c] for c in new_chars])
        model.resize_token_embeddings(start + len(new_chars))
        W = model.get_input_embeddings().weight
        with torch.no_grad():
            W[start:] = vecs.to(W)
        if INIT_OVERRIDE:  # few-shot curve: start chosen chars (e.g. held-out ones) from precomputed rows (zero_shot_inits.py)
            Z = torch.load(INIT_OVERRIDE[0])
            idx = [newmap[c] for c in Z['chars'] if c in newmap]
            rows_ = Z['inits'][INIT_OVERRIDE[1]][[k for k, c in enumerate(Z['chars']) if c in newmap]]
            with torch.no_grad():
                W[torch.tensor(idx, device=W.device)] = rows_.to(W)
            print(f'  init override: {len(idx)} rows from {INIT_OVERRIDE[1]}', flush=True)
        if getattr(model.config, 'tie_word_embeddings', True):  # untied models (e.g. MADLAD/T5): output rows are masked anyway
            assert model.lm_head.weight.data_ptr() == W.data_ptr()

    def evaluate(step, which):
        model.eval()
        out = []
        for name, df in which.items():
            srcs, refs = df['zh'].tolist(), df['en'].tolist()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=BF16):
                preds = U.translate(model, tok, [D(x) for x in srcs], CFG['bos'], newmap)
            sc = comet.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
                               batch_size=64, gpus=1, progress_bar=False).scores
            out.append(dict(init=tag, step=step, eval=name, n=len(srcs), comet=float(np.mean(sc))))
            json.dump({'predictions': preds, 'comet_scores': list(map(float, sc))},
                      open(OUT / f'{tag}_{name}_step{step}.json', 'w'), ensure_ascii=False)
            print(f"  [{tag}] step {step:5d} {name:18s} COMET={np.mean(sc):.4f}", flush=True)
        model.train()
        return out

    rows = evaluate(0, evals) if (init == 'unk' and not lora) or 0 in EVAL_AT else []
    if init == 'unk' and not lora:
        rows += evaluate(0, evals_final)
        pd.DataFrame(rows).to_csv(OUT / f'{tag}_results.csv', index=False)
        return

    groups = []
    if init != 'unk':
        # only the NEW embedding rows may change; new ids masked from the tied output layer
        rowmask = torch.zeros(W.shape[0], 1, device=W.device)
        rowmask[start:] = 1
        model.lm_head.register_forward_hook(lambda mod, inp, out: out.index_fill(-1, torch.arange(start, out.shape[-1], device=out.device), -1e4))
    if lora:
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=16, lora_alpha=32,
                                                 lora_dropout=0.1, target_modules=['q_proj', 'v_proj']))
    for n_, p in model.named_parameters():
        p.requires_grad_(lora and 'lora_' in n_)
    if lora:
        groups.append({'params': [p for n_, p in model.named_parameters() if 'lora_' in n_], 'lr': LORA_LR})
    if init != 'unk':
        W.requires_grad_(True)
        W.register_hook(lambda g: g * rowmask)
        groups.append({'params': [W], 'lr': LR})
    opt = torch.optim.Adam(groups)
    print(f"  trainable tensors: {sum(len(g['params']) for g in groups)} (lora={lora}, new_rows={init != 'unk'})", flush=True)

    pairs = [json.loads(l) for l in open(ROOT / 'data' / DATA, encoding='utf-8')]
    random.Random(seed).shuffle(pairs)
    steps = min(max(EVAL_AT), math.ceil(EPOCHS * len(pairs) / BS))
    print(f"  {len(pairs)} training pairs; training {steps} steps", flush=True)
    model.train()
    for step in range(1, steps + 1):
        b = pairs[((step - 1) * BS) % len(pairs):][:BS]
        opt.zero_grad(set_to_none=True)
        # micro-batches of MICRO with gradient accumulation (logits over ~280k vocab are large)
        for k in range(0, len(b), MICRO):
            mb = b[k:k + MICRO]
            src = [U.encode(tok, D(x['zh']), newmap)[:MAX_LEN] for x in mb]
            lab = [tok(text_target=x['en'], max_length=MAX_LEN, truncation=True)['input_ids'] for x in mb]
            L, T = max(map(len, src)), max(map(len, lab))
            ids = torch.full((len(mb), L), tok.pad_token_id); att = torch.zeros((len(mb), L), dtype=torch.long)
            y = torch.full((len(mb), T), -100)
            for j, (s, l) in enumerate(zip(src, lab)):
                ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; y[j, :len(l)] = torch.tensor(l)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=BF16):
                loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=y.cuda()).loss
            (loss * len(mb) / len(b)).backward()
        opt.step()
        if step % 50 == 0:
            print(f"  step {step} loss {loss.item():.3f}", flush=True)
        if step in EVAL_AT or step == steps:
            rows += evaluate(step, evals)
            pd.DataFrame(rows).to_csv(OUT / f'{tag}_results.csv', index=False)
    assert torch.equal(W[:start].detach().cpu(), E0), "pre-existing embeddings changed!"
    if newmap:  # save the learned rows for interpretability analysis (embedding_neighbors.py)
        torch.save({'chars': list(newmap), 'rows': W[start:].detach().float().cpu(), 'start': start}, OUT / f'{tag}_newrows.pt')
    rows += evaluate(steps, evals_final)
    pd.DataFrame(rows).to_csv(OUT / f'{tag}_results.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', choices=['unk', 'random', 'mean_cjk', 'comp_nbrs', 'comp_phon', 'pinyin_str', 'pinyin_shuf', 'mean_pinyin'], required=True)
    ap.add_argument('--data', default='unk_train_pairs.jsonl')
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--eval_at', type=int, nargs='*', default=[0, 250, 1000, 3000])
    ap.add_argument('--out', default='unk_train')
    ap.add_argument('--model', choices=list(U.MODELS), default='nllb-600M')
    ap.add_argument('--lora', action='store_true')
    ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--micro', type=int, default=8)
    ap.add_argument('--decompose', choices=['all', 'known', 'pinyin', 'gloss', 'variant'], default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval_hant', action='store_true')
    ap.add_argument('--init_override', nargs=2, metavar=('ZS_INITS_PT', 'VARIANT'), default=None)
    ap.add_argument('--tag_suffix', default='')
    ap.add_argument('--untagged_seed', action='store_true', help='keep the seed out of the output names (notes/prereg_seeds.md)')
    a = ap.parse_args()
    CFG = U.MODELS[a.model]
    BF16, MICRO = a.bf16, a.micro
    EVAL_HANT = a.eval_hant
    INIT_OVERRIDE = a.init_override
    TAG_SUFFIX = a.tag_suffix
    UNTAGGED_SEED = a.untagged_seed
    DATA, EPOCHS, EVAL_AT = a.data, a.epochs, a.eval_at
    OUT = ROOT / 'results' / a.out
    OUT.mkdir(parents=True, exist_ok=True)
    main(a.init, a.lora, a.decompose, a.seed)
