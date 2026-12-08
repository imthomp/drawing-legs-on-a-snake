"""
finetune_v7b_naive.py — Naive model experiment with opus-mt-fr-en.

opus-mt-fr-en knows how to translate (pretrained on French→English) but has
no Chinese semantic knowledge. Chinese characters tokenize as individual tokens
with embeddings trained on French text — meaningless for Chinese. English
glosses from CC-CEDICT give the model semantic content it can actually read.

Hypothesis: gloss_all helps opus-mt-fr-en substantially because it has no
other way to understand Chinese input. Contrast with NLLB-600M (expert) where
glosses hurt — the model already encodes that knowledge.

Conditions:
  baseline  — raw Chinese characters
  gloss_all — CC-CEDICT English definition prepended for every CJK character

Output: results/legacy/v7b_results_FINAL_s{seed}.csv
"""
import os
import shutil
import warnings
warnings.filterwarnings('ignore')

os.environ.update({
    'HF_HUB_OFFLINE':         '1',
    'TRANSFORMERS_OFFLINE':   '1',
    'HF_DATASETS_OFFLINE':    '1',
    'TOKENIZERS_PARALLELISM': 'false',
})

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import (
    MarianTokenizer, MarianMTModel,
    Seq2SeqTrainer, Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)
from sacrebleu import corpus_bleu, sentence_bleu
from sacrebleu.metrics import CHRF

try:
    from peft import get_peft_model, LoraConfig, TaskType
    _PEFT_AVAILABLE = True
except ImportError:
    _PEFT_AVAILABLE = False

PROJECT_DIR = Path(__file__).resolve().parents[2]

print("=" * 70)
print("SUBCHAR-MT v7b — NAIVE MODEL: opus-mt-fr-en")
print("=" * 70)
print(f"PyTorch {torch.__version__}  CUDA={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

COMET_MODEL = None
try:
    from comet import download_model, load_from_checkpoint
    COMET_MODEL = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    print("✓ COMET loaded")
except Exception as e:
    print(f"⚠ COMET unavailable: {e}")

# ── Config ────────────────────────────────────────────────────────────────────

REPRESENTATIONS = ['baseline', 'gloss_all']
TRAIN_SIZES     = [50, 100, 250, 500, 1000]
ALL_SEEDS       = [42, 123, 456, 789, 999]

MODEL_ID    = 'Helsinki-NLP/opus-mt-fr-en'
LORA_MODS   = ['q_proj', 'v_proj']

_CEDICT_PATH = PROJECT_DIR / 'data' / 'cedict_ts.u8'


# ── CC-CEDICT ─────────────────────────────────────────────────────────────────

def load_cedict(path):
    glosses = {}
    if not os.path.exists(path):
        return glosses
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split(' ', 2)
            if len(parts) < 3 or len(parts[1]) != 1:
                continue
            simp = parts[1]
            defs = parts[2]
            start, end = defs.find('/'), defs.find('/', defs.find('/') + 1)
            if start >= 0 and end > start:
                first_def = defs[start+1:end].strip()
                if not first_def.startswith('CL:') and len(first_def) < 60:
                    glosses[simp] = first_def
    print(f"  CC-CEDICT: {len(glosses)} single-char entries")
    return glosses


_CEDICT = load_cedict(_CEDICT_PATH)


# ── Representation ────────────────────────────────────────────────────────────

def apply_rep(texts, rep):
    if rep == 'baseline':
        return texts
    out = []
    for t in texts:
        seen = {}
        glosses = []
        for ch in t:
            if '一' <= ch <= '鿿' and ch in _CEDICT and ch not in seen:
                seen[ch] = True
                glosses.append(f'{ch}: {_CEDICT[ch]}')
                if len(glosses) >= 10:
                    break
        out.append(('[' + '; '.join(glosses) + '] ' + t) if glosses else t)
    return out


# ── Fine-tuning ───────────────────────────────────────────────────────────────

def fine_tune(train_df, val_df, rep, out_dir, seed):
    tok   = MarianTokenizer.from_pretrained(MODEL_ID)
    model = MarianMTModel.from_pretrained(MODEL_ID)

    if _PEFT_AVAILABLE:
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM, r=16, lora_alpha=32,
            lora_dropout=0.1, target_modules=LORA_MODS))

    def make_ds(df):
        return Dataset.from_list([
            {'src': apply_rep([r['chinese']], rep)[0], 'tgt': r['english']}
            for _, r in df.iterrows()])

    def preprocess(examples):
        mi = tok(examples['src'], max_length=128,
                 truncation=True, padding='max_length')
        lb = tok(text_target=examples['tgt'], max_length=128,
                 truncation=True, padding='max_length')
        mi['labels'] = lb['input_ids']
        return mi

    tr = make_ds(train_df).map(preprocess, batched=True, remove_columns=['src','tgt'])
    vl = make_ds(val_df).map(preprocess,   batched=True, remove_columns=['src','tgt'])

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=out_dir, eval_strategy='epoch', save_strategy='epoch',
            learning_rate=5e-5, per_device_train_batch_size=4,
            per_device_eval_batch_size=4, num_train_epochs=5, weight_decay=0.01,
            save_total_limit=1, predict_with_generate=True, fp16=True,
            load_best_model_at_end=True, metric_for_best_model='eval_loss',
            report_to='none', logging_steps=10, seed=seed,
        ),
        train_dataset=tr, eval_dataset=vl,
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
    )
    trainer.train()
    return model, tok


# ── Translation ───────────────────────────────────────────────────────────────

def translate(model, tok, sources, batch_size=32):
    model.eval()
    preds = []
    for i in range(0, len(sources), batch_size):
        batch = sources[i:i+batch_size]
        enc   = tok(batch, return_tensors='pt', padding=True,
                    truncation=True, max_length=128).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=128)
        preds.extend(tok.batch_decode(out, skip_special_tokens=True))
    return preds


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(preds, refs, srcs=None):
    sent_bleus = [sentence_bleu(p, [r]).score for p, r in zip(preds, refs)]
    res = {
        'bleu':     corpus_bleu(preds, [[r] for r in refs]).score,
        'bleu_std': float(np.std(sent_bleus)),
        'chrf':     CHRF().corpus_score(preds, [[r] for r in refs]).score,
    }
    if srcs and COMET_MODEL:
        try:
            out = COMET_MODEL.predict(
                [{'src': s, 'mt': p, 'ref': r}
                 for s, p, r in zip(srcs, preds, refs)],
                batch_size=32, gpus=1)
            res['comet']     = float(np.mean(out.scores))
            res['comet_std'] = float(np.std(out.scores))
        except Exception as e:
            print(f"  ⚠ COMET failed: {e}")
            res['comet'] = res['comet_std'] = None
    else:
        res['comet'] = res['comet_std'] = None
    return res


# ── Run ───────────────────────────────────────────────────────────────────────

def run(seeds, suffix):
    ds = load_dataset('wmt19', 'zh-en', split='train')
    pairs = [{'chinese': ex['translation']['zh'], 'english': ex['translation']['en']}
             for ex in ds]
    df_all = pd.DataFrame(pairs)

    np.random.seed(0)
    idx       = np.random.permutation(len(df_all))
    test_df   = df_all.iloc[idx[:500]].reset_index(drop=True)
    val_df    = df_all.iloc[idx[500:600]].reset_index(drop=True)
    remaining = df_all.iloc[idx[600:]].reset_index(drop=True)
    print(f"✓ {len(test_df)} test | {len(val_df)} val | {len(remaining)} pool\n")

    all_results = []

    for seed in seeds:
        train_pool = remaining.sample(
            n=max(TRAIN_SIZES), random_state=seed).reset_index(drop=True)

        for train_size in TRAIN_SIZES:
            train_df = train_pool.iloc[:train_size]

            for rep in REPRESENTATIONS:
                out_dir = f"./models_v7b/opus-mt-fr-en_{rep}_{train_size}_s{seed}"
                print(f"\n  {rep} | n={train_size} | seed={seed}")

                model, tok = fine_tune(train_df, val_df, rep, out_dir, seed)
                model = model.cuda()

                src   = apply_rep(test_df['chinese'].tolist(), rep)
                preds = translate(model, tok, src)
                scores = evaluate(preds, test_df['english'].tolist(),
                                  srcs=test_df['chinese'].tolist())
                print(f"    BLEU={scores['bleu']:.2f}  chrF={scores['chrf']:.2f}"
                      + (f"  COMET={scores['comet']:.4f}" if scores['comet'] else ""))

                all_results.append(dict(
                    model='opus-mt-fr-en', representation=rep,
                    train_size=train_size, seed=seed,
                    bleu=scores['bleu'], bleu_std=scores['bleu_std'],
                    chrf=scores['chrf'],
                    comet=scores['comet'], comet_std=scores['comet_std'],
                ))
                pd.DataFrame(all_results).to_csv(
                    f'results/legacy/v7b_results_intermediate{suffix}.csv', index=False)

                del model, tok
                torch.cuda.empty_cache()
                if os.path.exists(out_dir):
                    shutil.rmtree(out_dir)

    out_path = f'results/legacy/v7b_results_FINAL{suffix}.csv'
    pd.DataFrame(all_results).to_csv(out_path, index=False)
    print(f"\n✓ Saved {out_path}")


if __name__ == '__main__':
    task = int(os.environ.get('SLURM_ARRAY_TASK_ID', -1))
    if task >= 0:
        seeds  = [ALL_SEEDS[task]]
        suffix = f'_s{ALL_SEEDS[task]}'
        print(f'Array task {task} → seed {seeds[0]}\n')
    else:
        seeds  = ALL_SEEDS
        suffix = ''
    run(seeds, suffix)
