"""
plot_crossscript_tsne.py — t-SNE of mBERT character embeddings by Kangxi radical family.

Encodes characters from three script partitions (Chinese top-3000, Japanese-exclusive,
Korean-exclusive) through mBERT, projects to 2D via t-SNE, and plots colored by
Kangxi radical family with distinct markers per script group.

If the encoding is truly cross-lingual and radical-structured, characters from the
same radical family should cluster together regardless of which script they appear in.

Output: figures/crossscript_tsne.{pdf,png}
         figures/crossscript_embeddings.npz  (cache for replotting)
"""
import os, warnings, zipfile
warnings.filterwarnings('ignore')
os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'TOKENIZERS_PARALLELISM': 'false', 'HF_DATASETS_OFFLINE': '1'})

from collections import Counter
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR    = PROJECT_DIR / 'data'
FIG_DIR     = PROJECT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH  = FIG_DIR / 'crossscript_embeddings.npz'

MBERT_ID = 'bert-base-multilingual-cased'

# 8 high-frequency radicals with strong cross-script coverage
RADICAL_FAMILIES = [
    (9,   '亻/人 person',  '#e41a1c'),
    (30,  '口 mouth',      '#377eb8'),
    (61,  '忄/心 heart',   '#4daf4a'),
    (64,  '扌/手 hand',    '#984ea3'),
    (75,  '木 wood',       '#ff7f00'),
    (85,  '氵/水 water',   '#a65628'),
    (140, '艹 plant',      '#f781bf'),
    (167, '钅/金 metal',   '#808080'),
]
RADICAL_INDICES = {r[0] for r in RADICAL_FAMILIES}

SCRIPT_MARKERS = {'Chinese': ('o', 18, 0.65), 'Ja-excl': ('^', 22, 0.80), 'Ko-excl': ('s', 20, 0.80)}
MAX_PER_CELL   = 35   # max characters per (radical × script) cell


# ── Data loading ───────────────────────────────────────────────────────────────

def load_radical_map():
    rm = {}
    with open(DATA_DIR / 'kRSUnicode.txt') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) != 3 or parts[1] != 'kRSUnicode':
                continue
            try:
                cp = int(parts[0][2:], 16)
                if not (0x4E00 <= cp <= 0x9FFF):
                    continue
                rs = parts[2].split()[0].replace("'", "")
                radical = int(rs.split('.')[0])
                ch = chr(cp)
                if ch not in rm:
                    rm[ch] = radical
            except (ValueError, IndexError):
                continue
    return rm

def load_language_sets():
    japanese, korean = set(), set()
    with zipfile.ZipFile(DATA_DIR / 'Unihan.zip') as z:
        with z.open('Unihan_Readings.txt') as f:
            for line in f:
                line = line.decode('utf-8').strip()
                if line.startswith('#') or not line:
                    continue
                parts = line.split('\t')
                if len(parts) < 3:
                    continue
                try:
                    cp = int(parts[0][2:], 16)
                    char = chr(cp)
                except ValueError:
                    continue
                if parts[1] == 'kJapaneseOn':
                    japanese.add(char)
                elif parts[1] == 'kKorean':
                    korean.add(char)
    return japanese, korean

def load_chinese_top(n=3000):
    from datasets import load_dataset
    ds = load_dataset('wmt19', 'zh-en', split='train[:50000]')
    freq = Counter()
    for ex in ds:
        for ch in ex['translation']['zh']:
            if 0x4E00 <= ord(ch) <= 0x9FFF:
                freq[ch] += 1
    return {ch for ch, _ in freq.most_common(n)}


# ── Character selection ────────────────────────────────────────────────────────

def select_characters(radical_map, chinese_top, japanese, korean):
    ja_excl = japanese - chinese_top
    ko_excl = korean   - chinese_top
    rng     = np.random.RandomState(42)

    chars, r_labels, s_labels = [], [], []
    for radical_idx, _, _ in RADICAL_FAMILIES:
        in_radical = {ch for ch, r in radical_map.items() if r == radical_idx}
        pools = [
            (sorted(in_radical & chinese_top), 'Chinese'),
            (sorted(in_radical & ja_excl),     'Ja-excl'),
            (sorted(in_radical & ko_excl),     'Ko-excl'),
        ]
        for pool, script in pools:
            if not pool:
                continue
            sel = pool if len(pool) <= MAX_PER_CELL else rng.choice(pool, MAX_PER_CELL, replace=False).tolist()
            for ch in sel:
                chars.append(ch)
                r_labels.append(radical_idx)
                s_labels.append(script)
    return chars, np.array(r_labels), np.array(s_labels)


# ── Embedding extraction ───────────────────────────────────────────────────────

def extract_embeddings(chars, device, batch_size=64):
    from transformers import AutoTokenizer, AutoModel
    tok   = AutoTokenizer.from_pretrained(MBERT_ID)
    model = AutoModel.from_pretrained(MBERT_ID).to(device).eval()
    reps  = []
    with torch.no_grad():
        for i in range(0, len(chars), batch_size):
            batch = chars[i:i+batch_size]
            enc   = tok(batch, return_tensors='pt', padding=True,
                        add_special_tokens=True, truncation=True,
                        max_length=8).to(device)
            out   = model(**enc)
            mask  = enc['attention_mask'].bool()
            for j in range(len(batch)):
                hs = out.last_hidden_state[j][mask[j]]
                reps.append(hs.mean(0).cpu().float().numpy())
    return np.vstack(reps)


# ── Centroid computation ───────────────────────────────────────────────────────

def compute_centroids(X, r_labels, s_labels):
    """
    Compute per-(radical, script) mean embeddings.
    Returns centroids array (n_cells, D), radical list, script list.
    """
    s_arr = np.array(s_labels)
    cents, c_radicals, c_scripts = [], [], []
    for radical_idx, _, _ in RADICAL_FAMILIES:
        for script in ('Chinese', 'Ja-excl', 'Ko-excl'):
            mask = (r_labels == radical_idx) & (s_arr == script)
            if mask.sum() == 0:
                continue
            cents.append(X[mask].mean(0))
            c_radicals.append(radical_idx)
            c_scripts.append(script)
    return np.vstack(cents), np.array(c_radicals), np.array(c_scripts)


# ── Dimensionality reduction ───────────────────────────────────────────────────

def reduce_centroids(C, c_scripts, seed=42):
    """
    Residualize script-origin effect then PCA.

    PC1 of raw centroids captures the Chinese vs. non-Chinese split (80% var),
    which masks any radical-family structure. Subtracting each script group's
    mean removes that dominant axis and lets within-radical consistency appear.
    """
    C_res = C.copy()
    for script in ('Chinese', 'Ja-excl', 'Ko-excl'):
        mask = np.array(c_scripts) == script
        C_res[mask] -= C_res[mask].mean(0)
    pca = PCA(n_components=2, random_state=seed)
    return pca.fit_transform(C_res), pca.explained_variance_ratio_


# ── Plotting ───────────────────────────────────────────────────────────────────

def make_figure(X_2d, r_labels, s_labels, evr, out_stem):
    """
    Centroid plot: 24 points (8 radical families × 3 script origins).
    Same-radical centroids connected by thin lines to show cross-script coherence.
    """
    s_arr = np.array(s_labels)

    MARKER_STYLE = {
        'Chinese': ('o', 110, 1.0),
        'Ja-excl': ('^', 130, 1.0),
        'Ko-excl': ('s', 110, 1.0),
    }

    fig, ax = plt.subplots(figsize=(5.2, 4.4))

    # Draw connecting lines between same-radical centroids first (behind points)
    for radical_idx, _, color in RADICAL_FAMILIES:
        mask = r_labels == radical_idx
        pts  = X_2d[mask]
        if len(pts) < 2:
            continue
        # Connect all pairs within this radical family
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]],
                        color=color, alpha=0.30, linewidth=1.2, zorder=1)

    # Draw centroids on top
    for radical_idx, rname, color in RADICAL_FAMILIES:
        for script, (marker, ms, alpha) in MARKER_STYLE.items():
            mask = (r_labels == radical_idx) & (s_arr == script)
            if mask.sum() == 0:
                continue
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       c=color, marker=marker, s=ms,
                       alpha=alpha, linewidths=0.5, edgecolors='white', zorder=3)

    # Legend: radical families (color patches)
    rad_patches = [mpatches.Patch(facecolor=c, label=name, linewidth=0)
                   for _, name, c in RADICAL_FAMILIES]
    # Legend: script origins (marker shapes)
    script_handles = [
        plt.Line2D([0], [0], marker='o', color='#444', markersize=7,
                   label='Chinese (WMT19)', linestyle='None'),
        plt.Line2D([0], [0], marker='^', color='#444', markersize=8,
                   label='Japanese-excl.', linestyle='None'),
        plt.Line2D([0], [0], marker='s', color='#444', markersize=7,
                   label='Korean-excl.', linestyle='None'),
    ]

    leg1 = ax.legend(handles=rad_patches, title='Radical family', fontsize=6.5,
                     title_fontsize=7, bbox_to_anchor=(1.01, 1.0),
                     loc='upper left', borderaxespad=0, framealpha=0.9,
                     handlelength=1.0)
    leg2 = ax.legend(handles=script_handles, title='Script origin', fontsize=6.5,  # noqa: F841
                     title_fontsize=7, bbox_to_anchor=(1.01, 0.0),
                     loc='lower left', borderaxespad=0, framealpha=0.9)
    ax.add_artist(leg1)

    ax.set_xlabel(f'PC 1 ({evr[0]*100:.1f}% var.)', fontsize=8)
    ax.set_ylabel(f'PC 2 ({evr[1]*100:.1f}% var.)', fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('mBERT radical-family centroids across script origins\n'
                 '(lines connect same-radical centroids; no radical-specific training)',
                 fontsize=7.5)

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        path = f"{out_stem}.{ext}"
        fig.savefig(path, bbox_inches='tight', dpi=200)
        print(f"  Saved {path}")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("\nLoading Unihan data...")
    radical_map = load_radical_map()
    japanese, korean = load_language_sets()
    print("Loading WMT19 Chinese frequencies...")
    chinese_top = load_chinese_top(3000)

    print("\nSelecting characters...")
    chars, r_labels, s_labels = select_characters(radical_map, chinese_top, japanese, korean)
    print(f"  Total: {len(chars)} characters")
    for script in ('Chinese', 'Ja-excl', 'Ko-excl'):
        n = (np.array(s_labels) == script).sum()
        print(f"    {script}: {n}")

    if CACHE_PATH.exists():
        print(f"\nLoading cached embeddings from {CACHE_PATH}")
        cache = np.load(CACHE_PATH, allow_pickle=True)
        X = cache['X']
    else:
        print(f"\nExtracting mBERT embeddings ({len(chars)} chars)...")
        X = extract_embeddings(chars, device)
        np.savez(CACHE_PATH, X=X, chars=np.array(chars),
                 r_labels=r_labels, s_labels=np.array(s_labels))
        print(f"  Saved embeddings to {CACHE_PATH}")

    print("\nComputing per-(radical × script) centroids...")
    C, c_radicals, c_scripts = compute_centroids(X, r_labels, s_labels)
    print(f"  {len(C)} centroids")

    print("\nResidualizing script effect then PCA on centroids...")
    C_2d, evr = reduce_centroids(C, c_scripts)
    print(f"  PC1={evr[0]*100:.1f}%  PC2={evr[1]*100:.1f}%")

    print("\nPlotting...")
    make_figure(C_2d, c_radicals, c_scripts, evr, str(FIG_DIR / 'crossscript_tsne'))
    print("\n✓ Done.")


if __name__ == '__main__':
    main()
