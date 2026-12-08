"""
finetune_experiment_v6.py — Constructive intervention experiments.

Three candidate solutions tested against the raw-character baseline:
  gloss_train    — CC-CEDICT glosses prepended to rare-character sentences
                   at *both* training and evaluation time (tests whether
                   explicit semantic context in training data helps)
  domain_sp      — SentencePiece retrained on the in-domain training pool
                   with a smaller vocabulary (vocab_size=2000), vs. the
                   existing model trained on 100k WMT19 with vocab_size=8000
  selective_oov  — Radical decomposition applied only to characters that
                   the model's own tokenizer cannot encode as a single token
                   (Saunders et al. 2020 approach)
  baseline       — Raw characters (control / comparison point)

Output: results/legacy/v6_results_FINAL_s{seed}.csv (one per seed, aggregated by aggregate_v6.py)
"""
import os
import shutil
import tempfile
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
print("=" * 80)
print("SUBCHAR-MT v6 — CONSTRUCTIVE INTERVENTIONS")
print("=" * 80)

import torch
from datasets import load_dataset, Dataset
from transformers import (
    MarianMTModel, MarianTokenizer,
    AutoTokenizer, AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments, Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)
from sacrebleu import corpus_bleu, sentence_bleu
from sacrebleu.metrics import CHRF
from encoder import LinguisticEncoder

try:
    from peft import get_peft_model, LoraConfig, TaskType
    _PEFT_AVAILABLE = True
except ImportError:
    _PEFT_AVAILABLE = False

print(f"✓ PyTorch {torch.__version__}  CUDA={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")

# ── Config ─────────────────────────────────────────────────────────────────────

REPRESENTATIONS = ['baseline', 'gloss_train', 'domain_sp', 'selective_oov']
TRAIN_SIZES     = [50, 100, 250, 500, 1000]
ALL_SEEDS       = [42, 123, 456, 789, 999]

MODEL_CONFIGS = {
    'opus-mt': {
        'model_id': 'Helsinki-NLP/opus-mt-zh-en', 'family': 'marian',
        'label': 'opus-mt', 'use_lora': True, 'lora_modules': ['q_proj', 'v_proj'],
    },
    'nllb-600M': {
        'model_id': 'facebook/nllb-200-distilled-600M', 'family': 'nllb',
        'label': 'NLLB-600M', 'src_lang': 'zho_Hans', 'tgt_lang': 'eng_Latn',
        'use_lora': True, 'lora_modules': ['q_proj', 'v_proj'],
    },
}

_DATA_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data')
_IDS_PATH    = os.path.join(_DATA_DIR, 'ids.txt')
_SP_MODEL    = os.path.join(_DATA_DIR, 'zh_sp.model')
_CEDICT_PATH = os.path.join(_DATA_DIR, 'cedict_ts.u8')
_DOM_SP_PATH = os.path.join(_DATA_DIR, 'zh_sp_domain.model')

_ENCODER = LinguisticEncoder(
    ids_path      = _IDS_PATH if os.path.exists(_IDS_PATH) else None,
    sp_model_path = _SP_MODEL if os.path.exists(_SP_MODEL) else None,
)

COMET_MODEL = None
try:
    from comet import download_model, load_from_checkpoint
    COMET_MODEL = load_from_checkpoint(download_model('Unbabel/wmt22-comet-da'))
    print("✓ COMET loaded\n")
except Exception as e:
    print(f"⚠ COMET unavailable: {e}\n")


# ── CC-CEDICT loader ───────────────────────────────────────────────────────────

def load_cedict(path):
    glosses = {}
    if not os.path.exists(path):
        print(f"  ⚠ CC-CEDICT not found at {path}")
        return glosses
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split(' ', 2)
            if len(parts) < 3:
                continue
            simp = parts[1]
            if len(simp) != 1:
                continue
            defs = parts[2]
            start = defs.find('/')
            end   = defs.find('/', start + 1)
            if start >= 0 and end > start:
                first_def = defs[start+1:end].strip()
                if not first_def.startswith('CL:') and len(first_def) < 60:
                    glosses[simp] = first_def
    print(f"  CC-CEDICT: {len(glosses)} single-character entries loaded")
    return glosses


_CEDICT = load_cedict(_CEDICT_PATH)


# ── Character frequency from training pool ─────────────────────────────────────

def build_char_freq(sentences):
    freq = {}
    for s in sentences:
        for ch in s:
            if '一' <= ch <= '鿿':
                freq[ch] = freq.get(ch, 0) + 1
    return freq


# ── Gloss prefix builder ───────────────────────────────────────────────────────

def build_gloss_prefix(sentence, rare_chars, cedict, max_glosses=5):
    """Return "[char: def; ...]" prefix for rare characters found in sentence."""
    seen = []
    for ch in sentence:
        if ch in rare_chars and ch in cedict and ch not in [x[0] for x in seen]:
            seen.append((ch, cedict[ch]))
            if len(seen) >= max_glosses:
                break
    if not seen:
        return sentence
    gloss = '[' + '; '.join(f'{ch}: {d}' for ch, d in seen) + '] '
    return gloss + sentence


# ── Domain SP training ─────────────────────────────────────────────────────────

def train_domain_sp(sentences, out_path, vocab_size=2000):
    """Train a SentencePiece model on the given sentences and save to out_path."""
    try:
        import sentencepiece as spm
    except ImportError:
        print("  ⚠ sentencepiece not installed — domain_sp will fall back to existing model")
        return False
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt',
                                     encoding='utf-8', delete=False) as f:
        tmp = f.name
        for s in sentences:
            f.write(s.strip() + '\n')
    prefix = out_path.replace('.model', '')
    spm.SentencePieceTrainer.train(
        input=tmp,
        model_prefix=prefix,
        vocab_size=min(vocab_size, max(100, len(set(''.join(sentences))))),
        model_type='unigram',
        character_coverage=0.9995,
        pad_id=3, unk_id=0, bos_id=1, eos_id=2,
        shuffle_input_sentence=True,
    )
    os.unlink(tmp)
    print(f"  ✓ Domain SP trained → {out_path}")
    return True


# ── OOV character set per model ────────────────────────────────────────────────

def build_oov_chars(tokenizer):
    """Return set of CJK chars that don't encode to a single non-UNK token."""
    unk_id = getattr(tokenizer, 'unk_token_id', None)
    oov = set()
    for cp in range(0x4E00, 0x9FFF):
        ch = chr(cp)
        ids = tokenizer.encode(ch, add_special_tokens=False)
        if len(ids) != 1 or ids[0] == unk_id:
            oov.add(ch)
    return oov


# ── Representation functions ───────────────────────────────────────────────────

def apply_rep(texts, rep, rare_chars=None, dom_sp=None, oov_chars=None):
    if rep == 'baseline':
        return texts

    if rep == 'gloss_train':
        return [build_gloss_prefix(t, rare_chars or set(), _CEDICT) for t in texts]

    if rep == 'domain_sp':
        if dom_sp is not None:
            return [' '.join(dom_sp.encode(t, out_type=str)) for t in texts]
        return texts  # fallback to baseline if model unavailable

    if rep == 'selective_oov':
        results = []
        for text in texts:
            parts = []
            for ch in text:
                if '一' <= ch <= '鿿' and oov_chars and ch in oov_chars:
                    parts.append(_ENCODER.to_radicals(ch))
                else:
                    parts.append(ch)
            results.append(''.join(parts))
        return results

    return texts


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model_tok(model_key):
    cfg = MODEL_CONFIGS[model_key]
    if cfg['family'] == 'marian':
        tok = MarianTokenizer.from_pretrained(cfg['model_id'])
        mdl = MarianMTModel.from_pretrained(cfg['model_id'])
    else:
        tok = AutoTokenizer.from_pretrained(cfg['model_id'], src_lang=cfg['src_lang'])
        mdl = AutoModelForSeq2SeqLM.from_pretrained(cfg['model_id'])
    return mdl, tok


# ── Inference ─────────────────────────────────────────────────────────────────

def translate(model, tok, srcs, model_key, max_length=128):
    cfg = MODEL_CONFIGS[model_key]
    gen_kw = {'max_length': max_length}
    if cfg['family'] == 'nllb':
        gen_kw['forced_bos_token_id'] = tok.convert_tokens_to_ids(cfg['tgt_lang'])
    model.eval()
    preds = []
    for i in range(0, len(srcs), 32):
        batch  = srcs[i:i+32]
        inputs = tok(batch, return_tensors='pt', padding=True,
                     truncation=True, max_length=max_length)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kw)
        preds.extend(tok.decode(t, skip_special_tokens=True) for t in out)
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
                [{'src': s, 'mt': p, 'ref': r} for s, p, r in zip(srcs, preds, refs)],
                batch_size=32, gpus=1)
            res['comet']     = float(np.mean(out.scores))
            res['comet_std'] = float(np.std(out.scores))
        except Exception as e:
            print(f"  ⚠ COMET failed: {e}")
            res['comet'] = res['comet_std'] = None
    else:
        res['comet'] = res['comet_std'] = None
    return res


# ── Fine-tuning ───────────────────────────────────────────────────────────────

def fine_tune(train_df, val_df, rep, model_key, out_dir, seed,
              rare_chars=None, dom_sp=None, oov_chars=None):
    cfg = MODEL_CONFIGS[model_key]
    model, tok = load_model_tok(model_key)
    if cfg.get('use_lora') and _PEFT_AVAILABLE:
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM, r=16, lora_alpha=32,
            lora_dropout=0.1, target_modules=cfg['lora_modules']))

    def make_ds(df):
        return Dataset.from_list([
            {'src': apply_rep([r['chinese']], rep, rare_chars, dom_sp, oov_chars)[0],
             'tgt': r['english']}
            for _, r in df.iterrows()])

    def preprocess(examples):
        mi = tok(examples['src'], max_length=128, truncation=True, padding='max_length')
        lb = tok(examples['tgt'], max_length=128, truncation=True, padding='max_length')
        mi['labels'] = lb['input_ids']
        return mi

    tr = make_ds(train_df).map(preprocess, batched=True, remove_columns=['src', 'tgt'])
    vl = make_ds(val_df).map(preprocess,   batched=True, remove_columns=['src', 'tgt'])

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
        processing_class=tok,
    )
    trainer.train()
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    return model, tok


# ── Main ──────────────────────────────────────────────────────────────────────

def run(seeds, suffix):
    print("Loading WMT19 zh-en (3000 examples)...")
    ds  = load_dataset('wmt19', 'zh-en', split='train')
    df  = pd.DataFrame([{'chinese': ex['translation']['zh'],
                          'english': ex['translation']['en']}
                         for ex in ds.select(range(3000))])
    sh  = df.sample(frac=1, random_state=42).reset_index(drop=True)
    test_df   = sh.iloc[:500].copy()
    val_df    = sh.iloc[500:600].copy()
    remaining = sh.iloc[600:].copy().reset_index(drop=True)
    print(f"✓ {len(test_df)} test | {len(val_df)} val | {len(remaining)} pool\n")

    # ── Build rare-character set (freq < 5 in full 3000-sentence pool) ─────────
    pool_freq  = build_char_freq(remaining['chinese'].tolist())
    rare_chars = {ch for ch, cnt in pool_freq.items() if cnt < 5}
    print(f"  Rare characters (freq<5 in pool): {len(rare_chars)}")

    # ── Train domain SP on the full training pool ──────────────────────────────
    dom_sp = None
    try:
        import sentencepiece as spm
        if not os.path.exists(_DOM_SP_PATH):
            print("  Training domain SentencePiece on training pool...")
            ok = train_domain_sp(remaining['chinese'].tolist(), _DOM_SP_PATH, vocab_size=2000)
        else:
            ok = True
            print(f"  Domain SP already exists at {_DOM_SP_PATH}")
        if ok:
            dom_sp = spm.SentencePieceProcessor()
            dom_sp.Load(_DOM_SP_PATH)
            sample = remaining['chinese'].iloc[0]
            print(f"  Domain SP sample: '{sample[:10]}' → {dom_sp.encode(sample[:10], out_type=str)}")
    except Exception as e:
        print(f"  ⚠ Domain SP unavailable: {e} — domain_sp will equal baseline")

    # ── Build OOV sets per model (expensive but done once) ─────────────────────
    print("\n  Building OOV character sets per model...")
    oov_sets = {}
    for model_key in MODEL_CONFIGS:
        cfg = MODEL_CONFIGS[model_key]
        if cfg['family'] == 'marian':
            tok = MarianTokenizer.from_pretrained(cfg['model_id'])
        else:
            tok = AutoTokenizer.from_pretrained(cfg['model_id'], src_lang=cfg['src_lang'])
        oov_sets[model_key] = build_oov_chars(tok)
        print(f"  {model_key}: {len(oov_sets[model_key])} OOV CJK chars in U+4E00–U+9FFE")
        del tok

    all_results = []

    for model_key in MODEL_CONFIGS:
        cfg = MODEL_CONFIGS[model_key]
        oov_chars = oov_sets[model_key]
        print(f"\n{'='*70}\nMODEL: {cfg['label']}\n{'='*70}")

        for seed in seeds:
            train_pool = remaining.sample(
                n=max(TRAIN_SIZES), random_state=seed
            ).reset_index(drop=True)

            for train_size in TRAIN_SIZES:
                train_df = train_pool.iloc[:train_size]

                for rep in REPRESENTATIONS:
                    out_dir = f"./models_v6/{model_key}_{rep}_{train_size}_s{seed}"
                    print(f"\n  {rep} | n={train_size} | seed={seed}")

                    model, tok = fine_tune(
                        train_df, val_df, rep, model_key, out_dir, seed,
                        rare_chars=rare_chars, dom_sp=dom_sp, oov_chars=oov_chars,
                    )
                    model = model.cuda()

                    src   = apply_rep(test_df['chinese'].tolist(), rep,
                                      rare_chars, dom_sp, oov_chars)
                    preds = translate(model, tok, src, model_key)
                    scores = evaluate(preds, test_df['english'].tolist(),
                                      srcs=test_df['chinese'].tolist())
                    print(f"    BLEU={scores['bleu']:.2f}  chrF={scores['chrf']:.2f}"
                          + (f"  COMET={scores['comet']:.4f}" if scores['comet'] else ""))

                    all_results.append(dict(
                        model=model_key, representation=rep,
                        train_size=train_size, seed=seed,
                        bleu=scores['bleu'], bleu_std=scores['bleu_std'],
                        chrf=scores['chrf'],
                        comet=scores['comet'], comet_std=scores['comet_std'],
                    ))
                    pd.DataFrame(all_results).to_csv(
                        f'results/legacy/v6_results_intermediate{suffix}.csv', index=False)

                    del model, tok
                    torch.cuda.empty_cache()
                    if os.path.exists(out_dir):
                        shutil.rmtree(out_dir)

    out_path = f'results/legacy/v6_results_FINAL{suffix}.csv'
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
