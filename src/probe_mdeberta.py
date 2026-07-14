"""
probe_mdeberta.py — Probe mDeBERTa-v3-base for Kangxi radical prediction.
Adds a third multilingual encoder to the generalist-MLM comparison.

Reads:  data/kRSUnicode.txt  (same source as probe_radicals.py)
Writes: results/probing/mdeberta_probe_results.json
"""
import json, sys
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / 'src'))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import torch
from transformers import AutoTokenizer, AutoModel

RESULTS_DIR = PROJECT_DIR / 'results' / 'probing'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUT_FILE = RESULTS_DIR / 'mdeberta_probe_results.json'

# ── 1. Load radical labels from kRSUnicode.txt (same as probe_radicals.py) ───
KRSUNI_PATH = PROJECT_DIR / 'data' / 'kRSUnicode.txt'

def load_radical_map(path):
    radical_map = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) != 3 or parts[1] != 'kRSUnicode':
                continue
            try:
                cp = int(parts[0][2:], 16)
                if not (0x4E00 <= cp <= 0x9FFF):  # same CJK range as probe_radicals.py
                    continue
                rs_clean = parts[2].split()[0].replace("'", "")
                radical = int(rs_clean.split('.')[0])
                char = chr(cp)
                if char not in radical_map:
                    radical_map[char] = radical
            except (ValueError, IndexError):
                continue
    # remap to 0-indexed classes
    radicals = sorted(set(radical_map.values()))
    r2idx = {r: i for i, r in enumerate(radicals)}
    result = {c: r2idx[r] for c, r in radical_map.items()}
    print(f"  Radical map: {len(result)} chars, {len(radicals)} unique radicals")
    return result

print("Loading radical labels from kRSUnicode.txt...")
char2radical = load_radical_map(KRSUNI_PATH)

# ── 2. Sample 3000 chars spanning all radicals ────────────────────────────────
# Use WMT19 freq file if available; otherwise stratified sample to match
# the 204-radical setup used in probe_generalist_models.py.
FREQ_FILE = PROJECT_DIR / 'data' / 'wmt19_char_freqs.json'
if FREQ_FILE.exists():
    with open(FREQ_FILE) as f:
        freq = json.load(f)
    chars = [c for c, _ in sorted(freq.items(), key=lambda x: -x[1])
             if c in char2radical][:3000]
else:
    # Stratified sample: pick chars so all radicals are represented, then fill
    # to 3000 uniformly at random. Seed 42 for reproducibility.
    import random
    rng = random.Random(42)
    all_chars = list(char2radical.keys())
    by_radical = {}
    for c in all_chars:
        r = char2radical[c]
        by_radical.setdefault(r, []).append(c)
    # one char per radical first (guarantees coverage)
    stratified = [rng.choice(v) for v in by_radical.values()]
    remaining = [c for c in all_chars if c not in set(stratified)]
    rng.shuffle(remaining)
    chars = stratified + remaining[:max(0, 3000 - len(stratified))]
    chars = chars[:3000]

labels = np.array([char2radical[c] for c in chars])
print(f"Using {len(chars)} characters, {len(set(labels))} radicals")

# ── 3. Encode with mDeBERTa ───────────────────────────────────────────────────
MODEL_NAME = 'microsoft/mdeberta-v3-base'
print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)
print(f"Using device: {device}")

def encode_chars(char_list, batch_size=128):
    all_vecs = []
    for i in range(0, len(char_list), batch_size):
        batch = char_list[i:i+batch_size]
        enc = tokenizer(batch, return_tensors='pt', padding=True,
                        truncation=True, max_length=8)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        # mean-pool last hidden state
        hidden = out.last_hidden_state  # (B, T, D)
        mask = enc['attention_mask'].unsqueeze(-1).float()
        vecs = (hidden * mask).sum(1) / mask.sum(1)
        all_vecs.append(vecs.cpu().float().numpy())
        if (i // batch_size) % 10 == 0:
            print(f"  encoded {i+len(batch)}/{len(char_list)}")
    return np.concatenate(all_vecs, axis=0)

print("Encoding characters...")
X = encode_chars(chars)

# ── 4. Linear probe (5-fold stratified CV) ───────────────────────────────────
print("Running 5-fold probe...")
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
accs = []
for fold, (tr, te) in enumerate(kf.split(X, labels)):
    clf = LogisticRegression(max_iter=1000, C=1.0, n_jobs=-1)
    clf.fit(X[tr], labels[tr])
    preds = clf.predict(X[te])
    acc = accuracy_score(labels[te], preds)
    accs.append(acc)
    print(f"  fold {fold+1}: acc={acc:.4f}")

mean_acc = float(np.mean(accs))
std_acc  = float(np.std(accs))
n_classes = len(set(labels))
chance = 1.0 / n_classes
mult   = mean_acc / chance

# Scrambled control
scrambled_accs = []
rng = np.random.default_rng(0)
for fold, (tr, te) in enumerate(kf.split(X, labels)):
    shuffled = rng.permutation(labels)
    clf = LogisticRegression(max_iter=500, C=1.0, n_jobs=-1)
    clf.fit(X[tr], shuffled[tr])
    preds = clf.predict(X[te])
    scrambled_accs.append(accuracy_score(shuffled[te], preds))

results = {
    'model': MODEL_NAME,
    'n_chars': len(chars),
    'n_classes': n_classes,
    'chance': chance,
    'mean_acc': mean_acc,
    'std_acc': std_acc,
    'mult_chance': mult,
    'fold_accs': accs,
    'scrambled_mean': float(np.mean(scrambled_accs)),
}

print(f"\nResults for {MODEL_NAME}:")
print(f"  Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
print(f"  Chance:   {chance:.4f}")
print(f"  Multiple: {mult:.1f}×")
print(f"  Scrambled: {results['scrambled_mean']:.4f}")

with open(OUT_FILE, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {OUT_FILE}")
