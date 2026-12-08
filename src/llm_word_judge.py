"""llm_word_judge.py — Dictionary-independent check of word-level correctness (validates the CC-CEDICT / pinyin metrics).
Judge: Qwen2.5-32B-Instruct. One prompt per (sentence, system): Chinese source with the relevant unknown characters
marked 【】, English reference, one candidate; "Is the marked word or name translated correctly? yes/no". Score =
P(yes) / (P(yes) + P(no)) from next-token logits; judged correct if > 0.5. Systems judged independently (no order
effects). Two sets:
  zs   — zero-data experiment (results/unk_v3_zs/nllb-3.3B/zs_preds_<variant>.json; held-out chars marked)
  main — NLLB-3.3B remedies (unk, lora_selpinyin, lora_mean_cjk, mean_cjk; all NLLB-unknown chars marked)
Each sentence is also tagged name_only (every marked char's reading is a syllable of a name target) for subset results.
Paired bootstrap over sentences vs the reference system (mean / unk), SE-based p, Holm within set.
Output: results/llm_word_judge.csv, results/llm_word_judge_items.jsonl"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pypinyin import Style, pinyin
from scipy.stats import norm
from transformers import AutoModelForCausalLM, AutoTokenizer

import name_recovery as N
import unk_embedding_init as U
from analyze_v8 import holm

ROOT = Path(__file__).resolve().parent.parent
JUDGE = __import__('os').environ.get('JUDGE_MODEL', 'Qwen/Qwen2.5-32B-Instruct')  # second judge: google/gemma-2-27b-it
JTAG = '' if JUDGE.startswith('Qwen/Qwen2.5-32B') else '_' + JUDGE.split('/')[-1]  # output-file suffix for non-default judges


MAX_BATCH_TOKENS = 16384



def sub_batch(rows, seq_len, limit=None):
    """Rows per forward pass: the whole batch unless its padded size exceeds the token limit."""
    limit = limit or MAX_BATCH_TOKENS
    return rows if rows * seq_len <= limit else max(1, limit // seq_len)


def messages(it):
    """Chat messages for one item; models without a system role (Gemma) get the system text prepended to the user turn."""
    if 'gemma' in JUDGE.lower():
        return [{'role': 'user', 'content': SYS + '\n\n' + TMPL.format(**it)}]
    return [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': TMPL.format(**it)}]
SYS = ("You are a careful bilingual Chinese-English translation evaluator. You judge ONE thing only: whether the "
       "Chinese word or name marked with 【】 is translated correctly in the candidate English translation.")
TMPL = ("Chinese source (marked word in 【】):\n{src}\n\nEnglish reference translation:\n{ref}\n\nCandidate translation:\n{hyp}\n\n"
        "Is the marked word or name translated correctly in the candidate (correct meaning, or an acceptable "
        "romanization/English name for a name)? Ignore every other part of the sentence. Answer yes or no.")


def mark(z, chars):
    return ''.join('【' + c + '】' if c in chars else c for c in z)


def name_only(z, e, chars):
    T = N.targets(z, e, chars)
    syl = {s for w in T for seg in N.pinyin_segmentations(w.lower()) for s in seg}
    reads = [{re.sub(r'[^a-z]', '', r) for r in pinyin(c, style=Style.NORMAL, heteronym=True)[0]} for c in set(z) & chars]
    return bool(reads) and all(r & syl for r in reads)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--zs_variants', nargs='*'); ap.add_argument('--only_zs', action='store_true'); ap.add_argument('--tag', default=''); ap.add_argument('--model', default='nllb-3.3B'); ap.add_argument('--suffix', default=''); ap.add_argument('--zs_ref', default='mean')
    ap.add_argument('--preds_dir', default=None, help='read zs_preds_<variant>.json from here (default results/unk_v3_zs<suffix>/<model>)')
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(JUDGE, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(JUDGE, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ['yes', 'Yes']]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ['no', 'No']]

    def judge(items):
        out = []
        prompts = [tok.apply_chat_template(messages(it),
                                           tokenize=False, add_generation_prompt=True) for it in items]
        for i in range(0, len(prompts), 16):
            enc = tok(prompts[i:i + 16], return_tensors='pt', padding=True)
            # batches of 16 as always; only a batch over MAX_BATCH_TOKENS (long degenerate outputs) is split, so
            # every earlier judgment (all far below the limit) is reproduced exactly
            k = sub_batch(*enc['input_ids'].shape)
            for a in range(0, enc['input_ids'].shape[0], k):
                sub = {n: t[a:a + k].to('cuda') for n, t in enc.items()}
                with torch.no_grad():
                    lp = model(**sub).logits[:, -1].float().log_softmax(-1)
                py = lp[:, yes].exp().sum(1); pn = lp[:, no].exp().sum(1)
                out += (py / (py + pn)).cpu().tolist()
        return np.array(out)

    cfg = U.MODELS['nllb-3.3B']; ntok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    unknown = {c for c in U.cjk_range() if ntok.unk_token_id in ntok(c, add_special_tokens=False)['input_ids']}
    held = U.load_heldout()
    rows, dump = [], []
    sets = {}
    H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{a.model}{a.suffix}.json'))['heldout_chars'])
    from heldout_chars import test_pool
    hz = test_pool('hant' if 'hant' in a.suffix else 'simp')
    dz = hz[[bool(H & set(z)) for z in hz.zh]].reset_index(drop=True)
    sets['zs'] = (dz, H, a.zs_ref, {v: json.load(open(Path(a.preds_dir or ROOT / 'results' / f'unk_v3_zs{a.suffix}' / a.model) / f'zs_preds_{v}.json'))['predictions']
                                  for v in (a.zs_variants or ['mean', 'gloss_pinyin', 'pinyin', 'gloss', 'radical', 'shuffled_gloss'])})
    dm = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
    if not a.only_zs:
      sets['main'] = (dm, unknown, 'unk', {c: N.final('nllb-3.3B', c) for c in ['unk', 'lora_selpinyin', 'lora_mean_cjk', 'mean_cjk']})
    for name, (df, chars, ref, P) in sets.items():
        no_flag = np.array([name_only(z, e, chars) for z, e in zip(df.zh, df.en)])
        S = {}
        for sysname, preds in P.items():
            assert len(preds) == len(df), (sysname, len(preds), len(df))
            items = [dict(src=mark(z, chars), ref=e, hyp=h) for z, e, h in zip(df.zh, df.en, preds)]
            S[sysname] = judge(items)
            for k, it in enumerate(items):
                dump.append(dict(set=name, system=sysname, idx=k, name_only=bool(no_flag[k]), p_yes=float(S[sysname][k]), **it))
            print(name, sysname, 'correct', (S[sysname] > 0.5).mean().round(3), flush=True)
        bi = np.random.default_rng(0).integers(0, len(df), (10_000, len(df)))
        fam = []
        for sysname, s in S.items():
            for sub, mk in [('all', np.ones(len(df), bool)), ('name_only', no_flag), ('other', ~no_flag)]:
                rows.append(dict(set=name, system=sysname, subset=sub, n=int(mk.sum()), correct=float((s[mk] > 0.5).mean())))
                if sysname != ref:
                    d = ((s > 0.5).astype(float) - (S[ref] > 0.5).astype(float)) * mk
                    bm = d[bi].sum(1) / mk[bi].sum(1); dd = d.sum() / mk.sum()
                    fam.append(dict(set=name, system=f'{sysname}-{ref}', subset=sub, n=int(mk.sum()), correct=float(dd),
                                    p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
        f = pd.DataFrame(fam); f['p_holm'] = holm(f.p.values); rows += f.to_dict('records')
    pd.DataFrame(rows).to_csv(ROOT / 'results' / f'llm_word_judge{a.tag}{JTAG}.csv', index=False)
    with open(ROOT / 'results' / f'llm_word_judge_items{a.tag}{JTAG}.jsonl', 'w', encoding='utf-8') as fo:
        for d in dump:
            fo.write(json.dumps(d, ensure_ascii=False) + '\n')
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
