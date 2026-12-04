"""
probe_confusion.py — Confusion matrix and character drift test for the Kangxi radical probe.

Uses cached embeddings (no GPU needed).
Outputs:
  results/probing/probe_confusion_matrix.csv   — full n_radical × n_radical confusion matrix
  results/probing/probe_top_confusions.csv     — top confused pairs with type annotation
  results/probing/probe_drift_results.csv      — drift character nearest-neighbor analysis
  figures/probe_confusion_heatmap.pdf          — heatmap of top-30 radical submatrix

Usage:
    PYTHONPATH=src python src/probe_confusion.py [--model mBERT]
"""
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

PROJECT_DIR = Path(__file__).resolve().parent.parent
KRSUNI_PATH = PROJECT_DIR / 'data' / 'kRSUnicode.txt'
OUT_DIR     = PROJECT_DIR / 'results' / 'probing'
FIG_DIR     = PROJECT_DIR / 'figures'

# ── Radical display names ─────────────────────────────────────────────────────
# Subset of frequently-probed radicals for figure labels; rest use "R{n}"
RADICAL_NAMES = {
    1: '一', 2: '丨', 3: '丶', 4: '丿', 5: '乙', 6: '亅',
    7: '二', 8: '亠', 9: '人/亻', 10: '儿', 11: '入', 12: '八',
    13: '冂', 14: '冖', 15: '冫', 16: '几', 17: '凵', 18: '刀/刂',
    19: '力', 20: '勹', 21: '匕', 22: '匚', 23: '匸', 24: '十',
    25: '卜', 26: '卩', 27: '厂', 28: '厶', 29: '又', 30: '口',
    31: '囗', 32: '土', 33: '士', 34: '夂', 35: '夊', 36: '夕',
    37: '大', 38: '女', 39: '子', 40: '宀', 41: '寸', 42: '小',
    43: '尢', 44: '尸', 45: '屮', 46: '山', 47: '巛', 48: '工',
    49: '己', 50: '巾', 51: '干', 52: '幺', 53: '广', 54: '廴',
    55: '廾', 56: '弋', 57: '弓', 58: '彐', 59: '彡', 60: '彳',
    61: '心/忄', 62: '戈', 63: '戶', 64: '手/扌', 65: '支', 66: '攴',
    67: '文', 68: '斗', 69: '斤', 70: '方', 71: '无', 72: '日',
    73: '曰', 74: '月', 75: '木', 76: '欠', 77: '止', 78: '歹',
    79: '殳', 80: '毋', 81: '比', 82: '毛', 83: '氏', 84: '气',
    85: '水/氵', 86: '火/灬', 87: '爪', 88: '父', 89: '爻', 90: '爿',
    91: '片', 92: '牙', 93: '牛', 94: '犬/犭', 95: '玄', 96: '玉/王',
    97: '瓜', 98: '瓦', 99: '甘', 100: '生', 101: '用', 102: '田',
    103: '疋', 104: '疒', 105: '癶', 106: '白', 107: '皮', 108: '皿',
    109: '目', 110: '矛', 111: '矢', 112: '石', 113: '示/礻', 114: '禸',
    115: '禾', 116: '穴', 117: '立', 118: '竹/⺮', 119: '米', 120: '糸/纟',
    121: '缶', 122: '网', 123: '羊', 124: '羽', 125: '老', 126: '而',
    127: '耒', 128: '耳', 129: '聿', 130: '肉/月', 131: '臣', 132: '自',
    133: '至', 134: '臼', 135: '舌', 136: '舛', 137: '舟', 138: '艮',
    139: '色', 140: '艹', 141: '虍', 142: '虫', 143: '血', 144: '行',
    145: '衣/衤', 146: '覀', 147: '見/见', 148: '角', 149: '言/讠',
    150: '谷', 151: '豆', 152: '豕', 153: '豸', 154: '貝/贝', 155: '赤',
    156: '走', 157: '足/⻊', 158: '身', 159: '車/车', 160: '辛',
    161: '辰', 162: '辵/辶', 163: '邑/阝(right)', 164: '酉', 165: '釆',
    166: '里', 167: '金/钅', 168: '長/长', 169: '門/门', 170: '阜/阝(left)',
    171: '隶', 172: '隹', 173: '雨', 174: '青', 175: '非', 176: '面',
    177: '革', 178: '韋/韦', 179: '韭', 180: '音', 181: '頁/页',
    182: '風/风', 183: '飛/飞', 184: '食/饣', 185: '首', 186: '香',
    187: '馬/马', 188: '骨', 189: '高', 190: '髟', 191: '鬥',
    192: '鬯', 193: '鬲', 194: '鬼', 195: '魚/鱼', 196: '鳥/鸟',
    197: '鹵/卤', 198: '鹿', 199: '麥/麦', 200: '麻', 201: '黄',
    202: '黍', 203: '黑', 204: '黹', 205: '黽', 206: '鼎', 207: '鼓',
    208: '鼠', 209: '鼻', 210: '齊/齐', 211: '齒/齿', 212: '龍/龙',
    213: '龜/龟', 214: '龠',
}

def radical_label(n):
    return RADICAL_NAMES.get(n, f'R{n}')

# ── Confusion type annotation for notable pairs ───────────────────────────────
# frozenset({a, b}) → 'visual' | 'semantic' | 'script_variant'
# Only annotates pairs that are interpretively interesting.
PAIR_TYPES = {
    frozenset({85, 15}):  'visual',    # 氵water vs 冫ice (both ≤3 dots, left-side)
    frozenset({74, 130}): 'visual',    # 月moon vs 月/肉flesh (identical glyph, diff semantic)
    frozenset({170, 163}): 'visual',   # 阝left-mound vs 阝right-city (identical glyph, diff pos)
    frozenset({30, 149}):  'semantic', # 口mouth vs 言speech (both communication)
    frozenset({85, 173}):  'semantic', # 氵water vs 雨rain (both water-related)
    frozenset({75, 140}):  'semantic', # 木tree vs 艹grass (both plant material)
    frozenset({86, 107}):  'semantic', # 火fire vs 白white — not semantic; skip
    frozenset({61, 9}):    'semantic', # 心heart vs 人person (human emotion/person)
    frozenset({72, 74}):   'visual',   # 日sun vs 月moon (both round, similar stroke count)
    frozenset({64, 9}):    'visual',   # 扌hand vs 亻person (both left-side single-stroke variant)
}

def pair_type(a, b):
    return PAIR_TYPES.get(frozenset({a, b}), 'other')

# ── Drift characters ──────────────────────────────────────────────────────────
# Characters whose current meaning has diverged from their radical's semantic field.
# Format: (char, meaning_en, radical_int, expected_cluster_en)
DRIFT_CHARS = [
    # 氵water (85) — meaning has drifted to law/governance/abstraction
    ('法', 'law/method',    85,  'governance'),
    ('治', 'govern/rule',   85,  'governance'),
    ('派', 'faction/send',  85,  'social'),
    ('活', 'alive/vivid',   85,  'life'),   # borderline — "alive" is not water
    # 玉jade (96) — radical now marks many non-jade objects
    ('球', 'ball/sphere',   96,  'sports/objects'),
    ('理', 'reason/logic',  96,  'abstract'),
    ('现', 'appear/present', 96, 'abstract'),
    ('班', 'class/squad',   96,  'social'),
    # 月moon (74) — radical doubles as 肉flesh; many non-moon characters
    ('朋', 'friend',        74,  'social'),
    ('期', 'period/hope',   74,  'time'),
    ('服', 'clothing/serve', 74, 'clothing'),
    ('有', 'have/possess',  74,  'abstract'),
    # 木wood (75) — many modern manufactured objects
    ('机', 'machine',       75,  'technology'),
    ('校', 'school',        75,  'education'),
    # 目eye (109) — 相 has 木+目 but Kangxi radical is 目; meaning is abstract
    ('相', 'mutually/appearance', 109, 'abstract'),
    # 肉flesh (130) — many abstract capability/quality characters
    ('能', 'ability/can',   130, 'abstract'),
    ('育', 'raise/educate', 130, 'education'),
]

# ── Load radical map ──────────────────────────────────────────────────────────

def load_radical_map(path):
    radical_map = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) != 3 or parts[1] != 'kRSUnicode':
                continue
            codepoint = parts[0]
            rs = parts[2]
            try:
                cp = int(codepoint[2:], 16)
                if not (0x4E00 <= cp <= 0x9FFF):
                    continue
                rs_clean = rs.split()[0].replace("'", "")
                radical = int(rs_clean.split('.')[0])
                char = chr(cp)
                if char not in radical_map:
                    radical_map[char] = radical
            except (ValueError, IndexError):
                continue
    return radical_map

# ── Probe (returns per-sample predictions, not just accuracy) ─────────────────

def run_probe_with_preds(X, y, n_splits=5, seed=42):
    """Return (mean_acc, y_true_all, y_pred_all) across folds."""
    rng = np.random.default_rng(seed)  # noqa: F841
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, y_true_all, y_pred_all = [], [], []
    for tr_idx, te_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed, solver='lbfgs')
        clf.fit(X_tr, y[tr_idx])
        preds = clf.predict(X_te)
        accs.append((preds == y[te_idx]).mean())
        y_true_all.extend(y[te_idx].tolist())
        y_pred_all.extend(preds.tolist())
    return float(np.mean(accs)), np.array(y_true_all), np.array(y_pred_all)


def train_full_probe(X, y, seed=42):
    """Train probe on 80% data, return (clf, scaler) fitted on train split.

    Drops singleton classes so stratified split can succeed.
    """
    from sklearn.model_selection import train_test_split
    from collections import Counter
    counts = Counter(y.tolist())
    keep = np.array([counts[yi] >= 2 for yi in y])
    X_k, y_k = X[keep], y[keep]
    X_tr, X_te, y_tr, y_te = train_test_split(X_k, y_k, test_size=0.2,
                                               stratify=y_k, random_state=seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed, solver='lbfgs')
    clf.fit(X_tr_s, y_tr)
    return clf, scaler

# ── Confusion matrix figure ───────────────────────────────────────────────────

def plot_confusion_heatmap(cm_df, top_n, out_path):
    """Plot a top_n × top_n submatrix heatmap (most-confused radicals)."""
    # Select top_n radicals by total off-diagonal confusion count
    labels = cm_df.index.tolist()
    cm_arr = cm_df.values.copy()
    np.fill_diagonal(cm_arr, 0)  # zero diagonal to rank by off-diagonal mass
    row_mass = cm_arr.sum(axis=1)
    top_idx = np.argsort(row_mass)[::-1][:top_n]
    top_labels = [labels[i] for i in top_idx]

    sub = cm_df.loc[top_labels, top_labels].values.astype(float)
    np.fill_diagonal(sub, 0)  # suppress diagonal in figure

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(sub, aspect='auto', cmap='Blues', interpolation='nearest')
    ax.set_xticks(range(top_n))
    ax.set_yticks(range(top_n))
    ax.set_xticklabels(top_labels, rotation=90, fontsize=7)
    ax.set_yticklabels(top_labels, fontsize=7)
    ax.set_xlabel('Predicted radical', fontsize=9)
    ax.set_ylabel('True radical', fontsize=9)
    ax.set_title(f'Radical probe confusion (top {top_n} radicals by confusion mass)', fontsize=10)
    fig.colorbar(im, ax=ax, label='# misclassified chars')
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {out_path}")

# ── Drift test ────────────────────────────────────────────────────────────────

def drift_analysis(drift_chars, all_chars, reps, labels, clf, scaler, radical_map):
    """
    For each drift character, report:
      - probe prediction (predicted radical)
      - predicted == true_radical? (True = model sees radical, False = model sees something else)
      - top-5 nearest neighbors by cosine similarity
    """
    char_to_idx = {c: i for i, c in enumerate(all_chars)}
    records = []

    norms = np.linalg.norm(reps, axis=1, keepdims=True) + 1e-10
    reps_normed = reps / norms

    for char, meaning, expected_radical, expected_cluster in drift_chars:
        if char not in char_to_idx:
            print(f"  SKIP {char!r} — not in top-3000 chars")
            records.append(dict(
                char=char, meaning=meaning,
                true_radical=expected_radical,
                true_radical_name=radical_label(expected_radical),
                expected_cluster=expected_cluster,
                in_vocab=False,
                pred_radical=None, pred_radical_name=None,
                probe_correct=None,
                top5_neighbors='', top5_radicals='',
            ))
            continue

        idx = char_to_idx[char]
        x = reps[idx]
        x_s = scaler.transform(x.reshape(1, -1))
        pred_radical = clf.predict(x_s)[0]

        # Cosine nearest neighbors (excluding self)
        sims = reps_normed @ reps_normed[idx]
        sims[idx] = -1  # exclude self
        nn_idx = np.argsort(sims)[::-1][:5]
        nn_chars = [all_chars[i] for i in nn_idx]
        nn_radicals = [int(labels[i]) for i in nn_idx]
        nn_str = ''.join(nn_chars)
        nn_rad_str = ' '.join(f'{radical_label(r)}({r})' for r in nn_radicals)

        true_radical = radical_map.get(char, expected_radical)
        records.append(dict(
            char=char, meaning=meaning,
            true_radical=true_radical,
            true_radical_name=radical_label(true_radical),
            expected_cluster=expected_cluster,
            in_vocab=True,
            pred_radical=int(pred_radical),
            pred_radical_name=radical_label(int(pred_radical)),
            probe_correct=(int(pred_radical) == true_radical),
            top5_neighbors=nn_str,
            top5_radicals=nn_rad_str,
        ))
        print(f"  {char} ({meaning}): true={radical_label(true_radical)}({true_radical}), "
              f"pred={radical_label(int(pred_radical))}({pred_radical}), "
              f"correct={int(pred_radical)==true_radical}, neighbors={nn_str}")

    return pd.DataFrame(records)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='mBERT',
                        choices=['mBERT', 'XLM-R-L', 'opus-mt', 'nllb-600M'])
    parser.add_argument('--top-n', type=int, default=30,
                        help='Number of radicals to show in heatmap')
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    npz_path = OUT_DIR / f'radical_reps_{args.model}.npz'
    print(f"Loading embeddings from {npz_path} ...")
    data = np.load(npz_path, allow_pickle=True)
    reps   = data['reps']         # (n_chars, hidden_dim)
    chars  = data['chars'].tolist()
    labels = data['labels']       # (n_chars,) int radical numbers
    if isinstance(chars[0], bytes):
        chars = [c.decode('utf-8') for c in chars]
    print(f"  {len(chars)} chars, {len(np.unique(labels))} radicals, "
          f"reps shape={reps.shape}")

    print("\nLoading radical map...")
    radical_map = load_radical_map(KRSUNI_PATH)

    # ── 1. Confusion matrix via cross-validated predictions ──────────────────
    print(f"\nRunning {args.model} probe (5-fold CV, collecting predictions)...")
    acc, y_true, y_pred = run_probe_with_preds(reps, labels)
    print(f"  Mean accuracy: {acc:.4f}  (chance={1/len(np.unique(labels)):.4f})")

    radical_ids = sorted(np.unique(labels).tolist())
    cm = confusion_matrix(y_true, y_pred, labels=radical_ids)
    cm_df = pd.DataFrame(cm,
                         index=[radical_label(r) for r in radical_ids],
                         columns=[radical_label(r) for r in radical_ids])
    cm_out = OUT_DIR / 'probe_confusion_matrix.csv'
    cm_df.to_csv(cm_out)
    print(f"  Saved confusion matrix → {cm_out}")

    # ── 2. Top confused pairs ─────────────────────────────────────────────────
    cm_offdiag = cm.copy()
    np.fill_diagonal(cm_offdiag, 0)
    pair_records = []
    for i, ri in enumerate(radical_ids):
        for j, rj in enumerate(radical_ids):
            if i >= j:
                continue
            n = int(cm_offdiag[i, j] + cm_offdiag[j, i])
            if n == 0:
                continue
            pair_records.append(dict(
                radical_a=ri, name_a=radical_label(ri),
                radical_b=rj, name_b=radical_label(rj),
                total_confusions=n,
                confusion_type=pair_type(ri, rj),
            ))
    top_pairs = (pd.DataFrame(pair_records)
                 .sort_values('total_confusions', ascending=False)
                 .head(50)
                 .reset_index(drop=True))
    top_pairs_out = OUT_DIR / 'probe_top_confusions.csv'
    top_pairs.to_csv(top_pairs_out, index=False)
    print("\nTop 10 confused radical pairs:")
    print(top_pairs.head(10).to_string(index=False))
    print(f"\n  Saved → {top_pairs_out}")

    # ── 3. Confusion heatmap figure ───────────────────────────────────────────
    fig_out = FIG_DIR / 'probe_confusion_heatmap.pdf'
    plot_confusion_heatmap(cm_df, top_n=args.top_n, out_path=fig_out)

    # ── 4. Train full probe (80/20) for drift test neighbor analysis ──────────
    print("\nTraining probe on 80% split for drift test...")
    clf, scaler = train_full_probe(reps, labels)

    # ── 5. Drift test ──────────────────────────────────────────────────────────
    print("\nRunning drift character analysis...")
    drift_df = drift_analysis(
        DRIFT_CHARS, chars, reps, labels, clf, scaler, radical_map
    )
    drift_out = OUT_DIR / 'probe_drift_results.csv'
    drift_df.to_csv(drift_out, index=False)
    print(f"\n  Saved drift results → {drift_out}")

    # Summary stats for paper
    in_vocab = drift_df[drift_df['in_vocab'] == True]
    n_total = len(in_vocab)
    n_radical = int(in_vocab['probe_correct'].sum())
    n_semantic = n_total - n_radical
    print(f"\nDrift test summary ({args.model}):")
    print(f"  {n_total} drift chars in vocab")
    print(f"  Probe assigns to TRUE radical: {n_radical}/{n_total} ({100*n_radical/max(n_total,1):.0f}%)")
    print(f"  Probe assigns elsewhere:       {n_semantic}/{n_total} ({100*n_semantic/max(n_total,1):.0f}%)")
    print("\nDone.")


if __name__ == '__main__':
    main()
