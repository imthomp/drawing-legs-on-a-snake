"""
finetune_experiment_v8.py — Corrected rerun of the main fine-tuning grid (replaces v3/v4 results).

Fixes relative to v3/v4 (see notes/research_log.md, audit 2026-09-29):
  - Labels tokenized with the TARGET tokenizer (text_target=); NLLB tokenizer gets tgt_lang.
  - No pre-padding: labels padded to -100 by DataCollatorForSeq2Seq (no loss on padding).
  - sacreBLEU corpus scores use one reference stream ([refs]), not [[r] for r in refs].
  - Test set = held-out newstest (HF wmt19 zh-en 'validation' split), not WMT19 train sentences.
  - Character-level reps transform CJK ideographs only; digits/Latin/punctuation are kept intact
    (v1 Wubi/Cangjie emitted '<UNK>' for them; byte/random_index/radicals mangled numbers/names).
  - selective_radicals decomposes only chars the model tokenizer maps to <unk>, without
    space-separating the rest of the sentence.
  - train_size 0 = zero-shot (no fine-tuning), run once (seed task 0).

Usage (SLURM array, task index -> seed):
    PYTHONPATH=src python src/finetune_experiment_v8.py --save_predictions --extract_states
"""
import argparse
import json
import os
import pathlib
import shutil
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
from datasets import load_dataset, Dataset
from transformers import (
    MarianMTModel, MarianTokenizer, AutoTokenizer, AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq,
)
from sacrebleu import corpus_bleu, sentence_bleu
from sacrebleu.metrics import CHRF
from peft import get_peft_model, LoraConfig, TaskType
from encoder import LinguisticEncoder

REPRESENTATIONS = ['baseline', 'morphemes', 'sentencepiece', 'radicals', 'cangjie', 'wubi',
                   'pinyin', 'byte', 'random_index', 'selective_radicals']
TRAIN_SIZES = [0, 50, 250, 1000]
ALL_SEEDS = [42, 123, 456, 789, 999]
MODELS = ['opus-mt', 'nllb-600M']
TEST_SIZE, VAL_SIZE, POOL_SIZE = 500, 100, 3000

MODEL_CONFIGS = {
    'opus-mt':   {'model_id': 'Helsinki-NLP/opus-mt-zh-en', 'family': 'marian'},
    'nllb-600M': {'model_id': 'facebook/nllb-200-distilled-600M', 'family': 'nllb',
                  'src_lang': 'zho_Hans', 'tgt_lang': 'eng_Latn'},
    'nllb-3.3B': {'model_id': 'facebook/nllb-200-3.3B', 'family': 'nllb',
                  'src_lang': 'zho_Hans', 'tgt_lang': 'eng_Latn'},
}
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.1, target_modules=['q_proj', 'v_proj'])
TRAIN = dict(lr=5e-5, batch_size=4, epochs=5, max_length=128)

DATA = pathlib.Path(__file__).resolve().parent.parent / 'data'
ENC = LinguisticEncoder(ids_path=str(DATA / 'ids.txt'), wubi_path=str(DATA / 'wubi.txt'),
                        cangjie_path=str(DATA / 'cangjie.txt'),
                        sp_model_path=str(DATA / 'zh_sp.model'))

from comet import download_model, load_from_checkpoint
COMET = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))


# ── Representations ───────────────────────────────────────────────────────────

def is_cjk(ch):
    return 0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF


def map_cjk(text, fn):
    """Apply fn to each CJK ideograph (fn returns a list of units); keep non-CJK runs intact."""
    units, buf = [], ''
    for ch in text:
        if is_cjk(ch):
            if buf.strip():
                units.append(buf.strip())
            buf = ''
            units.extend(fn(ch))
        else:
            buf += ch
    if buf.strip():
        units.append(buf.strip())
    return ' '.join(units)


def radical_units(ch):
    out = ENC.to_radicals(ch).split()
    return out or [ch]


_OOV = {}


def oov_chars(model_key, tok):
    """CJK chars the tokenizer maps to <unk>."""
    if model_key not in _OOV:
        unk = tok.unk_token_id
        _OOV[model_key] = {chr(cp) for cp in range(0x4E00, 0xA000)
                           if unk in tok(chr(cp), add_special_tokens=False)['input_ids']}
        print(f"  [{model_key}] {len(_OOV[model_key])} CJK chars map to <unk>")
    return _OOV[model_key]


def apply_rep(texts, rep, model_key=None, tok=None):
    if rep == 'baseline':
        return list(texts)
    if rep == 'morphemes':
        return [ENC.segment_morphemes(t) for t in texts]
    if rep == 'sentencepiece':
        return [ENC.to_sentencepiece(t) for t in texts]
    if rep == 'pinyin':
        return [ENC.to_pinyin(t) for t in texts]
    if rep == 'radicals':
        return [map_cjk(t, radical_units) for t in texts]
    if rep == 'wubi':
        return [map_cjk(t, lambda c: [ENC.wubi_map.get(c, c)]) for t in texts]
    if rep == 'cangjie':
        return [map_cjk(t, lambda c: [ENC.cangjie_map.get(c, c)]) for t in texts]
    if rep == 'byte':
        return [map_cjk(t, lambda c: [f"{b:02x}" for b in c.encode('utf-8')]) for t in texts]
    if rep == 'random_index':
        return [map_cjk(t, lambda c: [ENC.to_random_index(c)]) for t in texts]
    if rep == 'selective_radicals':
        oov = oov_chars(model_key, tok)
        return [''.join((' ' + ' '.join(radical_units(c)) + ' ') if c in oov else c for c in t)
                for t in texts]
    raise ValueError(rep)


# ── Model / data ──────────────────────────────────────────────────────────────

def load_model_tok(model_key):
    cfg = MODEL_CONFIGS[model_key]
    if cfg['family'] == 'marian':
        return (MarianMTModel.from_pretrained(cfg['model_id']),
                MarianTokenizer.from_pretrained(cfg['model_id']))
    return (AutoModelForSeq2SeqLM.from_pretrained(cfg['model_id']),
            AutoTokenizer.from_pretrained(cfg['model_id'], src_lang=cfg['src_lang'],
                                          tgt_lang=cfg['tgt_lang']))


def load_data():
    test = load_dataset('wmt19', 'zh-en', split='validation')
    test = pd.DataFrame([{'chinese': e['translation']['zh'], 'english': e['translation']['en']}
                         for e in test]).sample(n=TEST_SIZE, random_state=42).reset_index(drop=True)
    tr = load_dataset('wmt19', 'zh-en', split=f'train[:{POOL_SIZE}]')
    tr = pd.DataFrame([{'chinese': e['translation']['zh'], 'english': e['translation']['en']}
                       for e in tr]).sample(frac=1, random_state=42).reset_index(drop=True)
    val, pool = tr.iloc[:VAL_SIZE].copy(), tr.iloc[VAL_SIZE:].reset_index(drop=True)
    assert not set(test.chinese) & set(tr.chinese), "test/train overlap"
    unseen = pd.read_csv(DATA / 'unseen_char_test.csv')
    print(f"✓ test={len(test)} (newstest, held out) val={len(val)} pool={len(pool)} unseen={len(unseen)}")
    return test, val, pool, unseen


def check_labels(tok, model_key, tgt):
    """Fail loudly if target tokenization is wrong (the v1-v6 bug)."""
    ids = tok(text_target=tgt)['input_ids']
    toks = tok.convert_ids_to_tokens(ids)
    print(f"  label check: {toks[:12]}")
    if model_key.startswith('nllb'):
        assert toks[0] == 'eng_Latn', toks
    else:
        # target SPM yields whole-word pieces; source SPM fragments English into short pieces
        assert np.mean([len(t.lstrip('▁')) for t in toks[:-1]]) > 2.5, toks
    # Exact round-trip is too strict: NLLB maps some punctuation (e.g. ’) to <unk>.
    unk_frac = np.mean([i == tok.unk_token_id for i in ids])
    assert unk_frac < 0.05, (unk_frac, toks)


# ── Train / translate / score ─────────────────────────────────────────────────

def fine_tune(train_df, val_df, rep, model_key, out_dir, seed):
    model, tok = load_model_tok(model_key)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, **LORA))
    check_labels(tok, model_key, train_df['english'].iloc[0])

    def ds(df):
        return Dataset.from_dict({'src': apply_rep(df['chinese'].tolist(), rep, model_key, tok),
                                  'tgt': df['english'].tolist()})

    def prep(b):
        enc = tok(b['src'], max_length=TRAIN['max_length'], truncation=True)
        enc['labels'] = tok(text_target=b['tgt'], max_length=TRAIN['max_length'],
                            truncation=True)['input_ids']
        return enc

    tr = ds(train_df).map(prep, batched=True, remove_columns=['src', 'tgt'])
    vl = ds(val_df).map(prep, batched=True, remove_columns=['src', 'tgt'])
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=out_dir, eval_strategy='epoch', save_strategy='epoch',
            learning_rate=TRAIN['lr'], per_device_train_batch_size=TRAIN['batch_size'],
            per_device_eval_batch_size=TRAIN['batch_size'], num_train_epochs=TRAIN['epochs'],
            weight_decay=0.01, save_total_limit=1, fp16=True, load_best_model_at_end=True,
            metric_for_best_model='eval_loss', report_to='none', logging_steps=10, seed=seed),
        train_dataset=tr, eval_dataset=vl,
        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
        processing_class=tok,
    )
    trainer.train()
    return model, tok


def translate(model, tok, srcs, model_key):
    kw = {'max_length': TRAIN['max_length'], 'num_beams': 1}
    if model_key.startswith('nllb'):
        kw['forced_bos_token_id'] = tok.convert_tokens_to_ids('eng_Latn')
    model.eval()
    out = []
    for i in range(0, len(srcs), 32):
        inp = tok(srcs[i:i + 32], return_tensors='pt', padding=True, truncation=True,
                  max_length=TRAIN['max_length']).to(model.device)
        with torch.no_grad():
            gen = model.generate(**inp, **kw)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return out


def score(preds, refs, srcs):
    cb = corpus_bleu(preds, [refs])
    comet = COMET.predict([{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
                          batch_size=64, gpus=1, progress_bar=False).scores
    return {'corpus_bleu': cb.score, 'bp': cb.bp, 'sys_len': cb.sys_len, 'ref_len': cb.ref_len,
            'chrf': CHRF().corpus_score(preds, [refs]).score,
            'sent_bleus': [sentence_bleu(p, [r]).score for p, r in zip(preds, refs)],
            'comet_scores': [float(x) for x in comet], 'comet': float(np.mean(comet))}


def encoder_states(model, tok, texts):
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    enc = base.get_encoder()
    out = []
    for i in range(0, len(texts), 32):
        inp = tok(texts[i:i + 32], return_tensors='pt', padding=True, truncation=True,
                  max_length=TRAIN['max_length']).to(base.device)
        with torch.no_grad():
            hs = enc(**inp).last_hidden_state
        m = inp['attention_mask'].unsqueeze(-1).float()
        out.append(((hs * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.vstack(out)


def run(args):
    test, val, pool, unseen = load_data()
    rows = []
    for model_key in MODELS:
        for seed in args.seeds:
            train_pool = pool.sample(n=max(TRAIN_SIZES), random_state=seed).reset_index(drop=True)
            for n in TRAIN_SIZES:
                if n == 0 and seed != ALL_SEEDS[0]:
                    continue  # zero-shot is deterministic; run once
                for rep in REPRESENTATIONS:
                    tag = f"{model_key}_{rep}_{n}_s{seed}"
                    if (pathlib.Path(args.predictions_dir) / f"{tag}_preds.json").exists():
                        print(f"  skip {tag} (done)")
                        continue
                    print(f"\n── {tag}", flush=True)
                    out_dir = f"models_v8/{tag}"
                    if n == 0:
                        model, tok = load_model_tok(model_key)
                    else:
                        model, tok = fine_tune(train_pool.iloc[:n], val, rep, model_key, out_dir, seed)
                    model = model.cuda()
                    for split, df, suffix in [('test', test, ''), ('unseen', unseen, '_unseen')]:
                        srcs = df['chinese'].tolist()
                        inp = apply_rep(srcs, rep, model_key, tok)
                        preds = translate(model, tok, inp, model_key)
                        sc = score(preds, df['english'].tolist(), srcs)
                        print(f"   [{split}] BLEU={sc['corpus_bleu']:.2f} chrF={sc['chrf']:.2f} "
                              f"COMET={sc['comet']:.4f} len={sc['sys_len'] / sc['ref_len']:.2f}", flush=True)
                        rows.append(dict(model=model_key, rep=rep, train_size=n, seed=seed, split=split,
                                         **{k: v for k, v in sc.items() if not isinstance(v, list)}))
                        if args.save_predictions:
                            p = pathlib.Path(args.predictions_dir) / f"{tag}{suffix}_preds.json"
                            p.parent.mkdir(parents=True, exist_ok=True)
                            json.dump({'model': model_key, 'rep': rep, 'train_size': n, 'seed': seed,
                                       'split': split, 'sources': srcs, 'inputs': inp,
                                       'predictions': preds, 'references': df['english'].tolist(),
                                       **sc}, open(p, 'w'), ensure_ascii=False)
                    if args.extract_states:
                        st = pathlib.Path(args.states_dir) / f"{tag}_states.npz"
                        st.parent.mkdir(parents=True, exist_ok=True)
                        np.savez(st, states=encoder_states(model, tok, apply_rep(
                            test['chinese'].tolist(), rep, model_key, tok)),
                            sources=np.array(test['chinese'].tolist(), dtype=object))
                    pd.DataFrame(rows).to_csv(f"results/v8_results{args.suffix}{args.tag}.csv", index=False)
                    del model, tok
                    torch.cuda.empty_cache()
                    shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--save_predictions', action='store_true')
    ap.add_argument('--extract_states', action='store_true')
    ap.add_argument('--predictions_dir', default='results/predictions_v8')
    ap.add_argument('--states_dir', default='results/probing_v8')
    ap.add_argument('--seeds', type=int, nargs='*')
    ap.add_argument('--models', nargs='*')
    ap.add_argument('--reps', nargs='*')
    ap.add_argument('--sizes', type=int, nargs='*')
    ap.add_argument('--tag', default='')
    ap.add_argument('--max_len', type=int, default=None)
    a = ap.parse_args()
    task = int(os.environ.get('SLURM_ARRAY_TASK_ID', -1))
    if a.models: MODELS = a.models
    if a.reps: REPRESENTATIONS = a.reps
    if a.sizes: TRAIN_SIZES = a.sizes
    if a.max_len: TRAIN['max_length'] = a.max_len
    a.seeds = a.seeds or ([ALL_SEEDS[task]] if task >= 0 else ALL_SEEDS)
    a.suffix = f"_s{a.seeds[0]}" if len(a.seeds) == 1 else ''
    run(a)
