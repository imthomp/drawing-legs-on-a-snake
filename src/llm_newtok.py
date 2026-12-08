"""llm_newtok.py — Follow-up experiment d (notes/prereg_followup_experiments.md): does the NLLB result transfer to adding
vocabulary to a decoder-only LLM? Each held-out character of an NLLB-600M split is replaced, wherever it occurs, by a
fresh token (one of the model's unused embedding rows), so the model cannot read it. Everything is frozen except the
new rows (input and, for untied models, output), as in the NLLB experiments. Arms:
  native         the original text (the model reads the character through its own tokens; context only, not trained)
  mean           new rows = mean of the model's single-CJK-character rows; no training
  gloss          new rows = mean of the subword rows of the character's CC-CEDICT entry; no training (definition start)
  def10          from mean, trained on (character -> sense) pairs (data/definition_pairs.jsonl)
  synth10        from mean, trained on the first 10 LLM-written usage pairs (data/llm_teacher_pairs.jsonl)
  gloss_synth10  from gloss, trained on the same usage pairs
  real50         from mean, trained on every mined real pair of the held-out characters (the split's few50 data);
                 the reference for the recovered share
Training: every pair gives a zh->en and an en->zh chat example; loss on the answer only; Adam lr 1e-3, batch 16,
3 epochs, rows masked so only the new rows move. Evaluation, greedy: reading = zh->en of the split's judged sentences
(judged later by src/llm_word_judge.py --preds_dir); writing = en->zh of the same sentences, scored by
src/llm_newtok_analyze.py (recall / precision of the new tokens, chrF).
Output: results/llm_newtok/<model>/<split>/{read,write}_<arm>.json and zs_preds_<arm>.json (judge format).
Usage: PYTHONPATH=src python src/llm_newtok.py --llm qwen2.5-1.5b --split _s1 [--arms ...] [--limit N]"""
import argparse
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLMS = {'qwen2.5-1.5b': 'Qwen/Qwen2.5-1.5B-Instruct', 'qwen2.5-7b': 'Qwen/Qwen2.5-7B-Instruct',
        'llama3.1-8b': 'meta-llama/Llama-3.1-8B-Instruct'}
ARMS = ['native', 'mean', 'gloss', 'def10', 'synth10', 'gloss_synth10', 'real50']
TRAIN = {'def10': ('mean', 'def'), 'synth10': ('mean', 'synth'), 'gloss_synth10': ('gloss', 'synth'), 'real50': ('mean', 'real')}
LR, BS, EPOCHS, MAX_SIDE, GEN_BS, MAX_NEW = 1e-3, 16, 3, 160, 48, 384  # MAX_SIDE: longest zh or en side kept, in tokens
MAX_TRAIN_TOKENS = 3072  # padded tokens per forward pass; larger batches are split (gradient accumulation, same update)


def micro_batches(batch, max_tokens):
    """Split a batch of (prompt, answer) id lists into consecutive chunks whose padded size (rows x longest) stays
    within max_tokens; a batch that fits is returned whole."""
    out, cur, longest = [], [], 0
    for p, q in batch:
        n = len(p) + len(q)
        if cur and max(longest, n) * (len(cur) + 1) > max_tokens:
            out.append(cur); cur, longest = [], 0
        cur.append((p, q)); longest = max(longest, n)
    return out + [cur] if cur else out
READ = 'Translate the following Chinese text into English. Output only the translation.\n\n{x}'
WRITE = 'Translate the following English text into Simplified Chinese. Output only the translation.\n\n{x}'
NODE_MODEL = 'nllb-600M'  # the held-out character sets and judged sentences come from this model's splits


def is_cjk(c):
    return '一' <= c <= '鿿' or '㐀' <= c <= '䶿'


def placeholder(c):
    return f'<|newzh_{ord(c):x}|>'


def replace(text, H):
    """text with every held-out character replaced by its placeholder token."""
    return ''.join(placeholder(c) if c in H else c for c in text)


def unreplace(text, H):
    for c in H:
        text = text.replace(placeholder(c), c)
    return text


def arm_pairs(source, split, H):
    """Training pairs (zh, en) of an arm's source for the split's held-out characters."""
    jl = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]
    if source == 'real':
        base = sum(1 for _ in open(ROOT / 'data' / f'unk_train_pairs_k50_zs_{NODE_MODEL}{split}.jsonl', encoding='utf-8'))
        rows = jl(ROOT / 'data' / f'unk_train_pairs_k50_zs_{NODE_MODEL}{split}_few50.jsonl')[base:]
        return [(r['zh'], r['en']) for r in rows if H & set(r['zh'])]
    f = {'def': 'definition_pairs.jsonl', 'synth': 'llm_teacher_pairs.jsonl'}[source]
    return [(r['zh'], r['en']) for r in jl(ROOT / 'data' / f) if r['char'] in H and r['rank'] < 10]


def enable_row_training(mats, mask):
    """Make the embedding matrices trainable with gradients masked to the new rows; returns the hook handles.
    requires_grad must be set before register_hook (a hook on a frozen tensor raises)."""
    for M in mats:
        M.requires_grad_(True)
    return [M.register_hook(lambda g: g * mask) for M in mats]


def chat(tok, user):
    return tok.apply_chat_template([{'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True)


def examples(tok, pairs, H):
    """(prompt ids, answer ids) for both directions of every pair, held-out characters replaced. Prompts are never cut
    (the chat template and instruction stay intact); a pair whose zh or en side exceeds MAX_SIDE tokens is dropped,
    the same rule for every arm. Returns (examples, dropped pairs)."""
    out, dropped = [], 0
    for zh, en in pairs:
        z = replace(zh, H)
        if max(len(tok(z, add_special_tokens=False)['input_ids']), len(tok(en, add_special_tokens=False)['input_ids'])) > MAX_SIDE:
            dropped += 1
            continue
        for user, ans in [(READ.format(x=z), en), (WRITE.format(x=en), z)]:
            p = tok(chat(tok, user), add_special_tokens=False)['input_ids']
            a = tok(ans + tok.eos_token, add_special_tokens=False)['input_ids']
            out.append((p, a))
    return out, dropped


class NewTok:
    """One LLM with fresh rows for a split's held-out characters: tokenizer, frozen model, starts, row training and
    generation (optionally with a logit bias on the new tokens). Used by main() and by src/llm_newtok_calib.py."""

    def __init__(self, llm, split, seed=0, limit=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        import content_words as CW
        from heldout_chars import test_pool
        self.seed = seed
        torch.manual_seed(seed); random.seed(seed)
        self.out_dir = ROOT / 'results' / 'llm_newtok' / llm / split.lstrip('_'); self.out_dir.mkdir(parents=True, exist_ok=True)
        H = sorted(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{NODE_MODEL}{split}.json'))['heldout_chars'])
        self.H, self.Hs = H, set(H)
        pool = test_pool('simp')
        test = pool[[bool(self.Hs & set(z)) for z in pool.zh]].reset_index(drop=True)
        self.test = test.iloc[:limit] if limit else test
        tok = AutoTokenizer.from_pretrained(LLMS[llm], padding_side='left')
        if tok.pad_token is None:
            tok.pad_token = '<|finetune_right_pad_id|>' if '<|finetune_right_pad_id|>' in tok.get_vocab() else tok.eos_token
        n_old = len(tok)
        tok.add_tokens([placeholder(c) for c in H])
        self.new_ids = torch.tensor(tok.convert_tokens_to_ids([placeholder(c) for c in H]))
        model = AutoModelForCausalLM.from_pretrained(LLMS[llm], torch_dtype=torch.float32, device_map='cuda').eval()
        if len(tok) > model.get_input_embeddings().weight.shape[0]:  # no spare rows (Llama): add rows; their values are set per arm
            model.resize_token_embeddings(len(tok), mean_resizing=False)
        E_in, E_out = model.get_input_embeddings().weight, model.get_output_embeddings().weight
        self.tied = E_in.data_ptr() == E_out.data_ptr()
        assert self.new_ids.min().item() == n_old and self.new_ids.max().item() < E_in.shape[0], 'new tokens must follow the original vocabulary'
        for p in model.parameters():
            p.requires_grad_(False)
        self.tok, self.model, self.E_in = tok, model, E_in
        cjk_ids = [i for i in range(n_old) if (s := tok.decode([i])) and len(s) == 1 and is_cjk(s)]
        ced = CW.load_cedict()
        self.mats = [E_in] if self.tied else [E_in, E_out]
        self.starts = {'mean': [M[cjk_ids].mean(0).expand(len(H), -1).clone() for M in self.mats]}
        gl = []
        for c in H:
            ids = tok('; '.join(ced.get(c, [])), add_special_tokens=False)['input_ids'] if ced.get(c) else cjk_ids
            gl.append(ids)
        self.starts['gloss'] = [torch.stack([M[ids].mean(0) for ids in gl]) for M in self.mats]
        self.meta = {'llm': LLMS[llm], 'split': split, 'heldout': len(H), 'tied': self.tied, 'test_sentences': len(self.test),
                     'gloss_missing': sum(not ced.get(c) for c in H), 'cjk_rows': len(cjk_ids), 'arms': {}}

    def set_rows(self, rows):
        import torch
        with torch.no_grad():
            for M, R in zip(self.mats, rows):
                M[self.new_ids] = R.to(device=M.device, dtype=M.dtype)  # saved rows load on the CPU

    def get_rows(self):
        return [M[self.new_ids].detach().clone().cpu() for M in self.mats]

    def train(self, pairs):
        import numpy as np
        import torch
        tok, model, mats = self.tok, self.model, self.mats
        ex, dropped = examples(tok, pairs, self.Hs)
        mask = torch.zeros(self.E_in.shape[0], 1, device='cuda'); mask[self.new_ids] = 1
        hooks = enable_row_training(mats, mask)
        opt = torch.optim.Adam(mats, lr=LR)
        losses, t0 = [], time.time()
        for ep in range(EPOCHS):
            random.Random(self.seed + ep).shuffle(ex)
            for i in range(0, len(ex), BS):
                b = ex[i:i + BS]
                n_lab = sum(len(q) for _, q in b)
                opt.zero_grad(set_to_none=True); total = 0.0
                for mb in micro_batches(b, MAX_TRAIN_TOKENS):  # one optimizer step per batch of BS, as before
                    ids, att, lab = pad_batch(mb, tok.pad_token_id)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss
                    w = sum(len(q) for _, q in mb) / n_lab  # token-weighted, so the summed loss is the batch's mean
                    (loss * w).backward(); total += loss.item() * w
                opt.step()
                losses.append(total)
            print(f'  epoch {ep} loss {np.mean(losses[-200:]):.4f} ({time.time() - t0:.0f}s)', flush=True)
        for h in hooks:
            h.remove()
        for M in mats:
            M.requires_grad_(False)
        return {'examples': len(ex), 'pairs_dropped_too_long': dropped, 'steps': len(losses), 'final_loss': float(np.mean(losses[-100:])), 'seconds': time.time() - t0}

    def generate(self, users, bias=0.0, max_new=MAX_NEW):
        """Greedy outputs; bias (<= 0) is added to the new tokens' logits at every step."""
        import torch
        from transformers import LogitsProcessorList
        tok, new_ids = self.tok, self.new_ids.cuda()

        def add_bias(_, scores):
            scores[:, new_ids] += bias
            return scores
        procs = LogitsProcessorList([add_bias] if bias else [])
        outs = []
        for i in range(0, len(users), GEN_BS):
            enc = tok([chat(tok, u) for u in users[i:i + GEN_BS]], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, logits_processor=procs)
            outs += tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        return [o.strip() for o in outs]

    def evaluate(self, name, native=False, bias=0.0):
        """Reading and writing outputs for the current rows -> zs_preds_<name>.json and write_<name>.json."""
        H, Hs, test = self.H, self.Hs, self.test
        rz = list(test.zh) if native else [replace(z, Hs) for z in test.zh]
        read = self.generate([READ.format(x=z) for z in rz], bias)
        write_raw = self.generate([WRITE.format(x=e) for e in test.en], bias)
        json.dump({'arm': name, 'predictions': read}, open(self.out_dir / f'zs_preds_{name}.json', 'w'), ensure_ascii=False)
        json.dump({'arm': name, 'src_en': list(test.en), 'ref_zh': list(test.zh), 'raw': write_raw,
                   'predictions': [unreplace(w, Hs) for w in write_raw],
                   'new_token_emissions': [emissions(w, H) for w in write_raw]},
                  open(self.out_dir / f'write_{name}.json', 'w'), ensure_ascii=False)


def emissions(raw, H):
    """Held-out characters written through their new tokens in a raw output, one entry per occurrence."""
    return [c for c in H if placeholder(c) in raw for _ in range(raw.count(placeholder(c)))]


def pad_batch(mb, pad_id):
    """Right-padded input ids, attention mask and labels (-100 outside the answers) for (prompt, answer) id lists."""
    import torch
    L = max(len(p) + len(q) for p, q in mb)
    ids = torch.full((len(mb), L), pad_id); lab = torch.full((len(mb), L), -100); att = torch.zeros((len(mb), L), dtype=torch.long)
    for k, (p, q) in enumerate(mb):
        s = p + q; ids[k, :len(s)] = torch.tensor(s); lab[k, len(p):len(s)] = torch.tensor(q); att[k, :len(s)] = 1
    return ids, att, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', choices=list(LLMS), default='qwen2.5-1.5b'); ap.add_argument('--split', default='_s1')
    ap.add_argument('--arms', nargs='+', default=ARMS); ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    X = NewTok(a.llm, a.split, a.seed, a.limit)
    meta = X.meta
    if set(a.arms) != set(ARMS) and (X.out_dir / 'meta.json').exists():  # a partial rerun keeps the other arms' records
        meta['arms'] = json.load(open(X.out_dir / 'meta.json'))['arms']
    for arm in a.arms:
        print(arm, flush=True)
        info = {}
        if arm != 'native':
            start, source = TRAIN.get(arm, (arm, None))
            X.set_rows(X.starts[start])
            if source:
                pairs = arm_pairs(source, a.split, X.Hs)
                info = X.train(pairs) | {'pairs': len(pairs), 'chars_covered': len({c for z, _ in pairs for c in z if c in X.Hs})}
        X.evaluate(arm, native=arm == 'native')
        meta['arms'][arm] = info
        print(arm, 'done', info, flush=True)
        json.dump(meta, open(X.out_dir / 'meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
