"""content_words.py — Names vs. content words: can a remedy translate an unknown character that is NOT a name?
Content-word targets (CC-CEDICT, data/cedict_ts.u8): for each unknown-character occurrence in an affected held-out
sentence, take the longest non-name CC-CEDICT entry (simplified form) in the source that contains it (name entries =
capitalized pinyin). Its glosses (split on '/' and ';', parentheticals and 'to ' removed, 'CL:'/'variant of'/'surname'
dropped) that occur in the REFERENCE (word boundary, case-insensitive; single-word glosses may take s/es/ed/d/ing) are
the targets; the occurrence counts only if at least one exists. A system recovers it if its output contains one too.
Also: sentence-level COMET on NAME-ONLY sentences (every unknown char's reading is a syllable of a name target) vs the
rest. Writes results/content_words.csv, results/content_words_comet.csv, results/content_words_sample50.csv
(seeded random sample for hand checking)."""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pypinyin import Style, pinyin
from scipy.stats import norm
from transformers import AutoTokenizer

import name_recovery as N
import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
CONDS = ['unk', 'lora_unk', 'mean_cjk', 'lora_mean_cjk', 'lora_comp_nbrs', 'lora_pinyin_str', 'selrad', 'lora_selrad',
         'selpinyin', 'lora_selpinyin', 'lora_compemb', 'qwen', 'lora_pinyin_shuf', 'lora_mean_pinyin', 'selgloss', 'lora_selgloss', 'selvariant', 'lora_selvariant']
PAIRS = [('lora_mean_cjk', 'lora_selpinyin'), ('lora_mean_cjk', 'lora_unk'), ('lora_mean_cjk', 'lora_compemb'),
         ('lora_mean_cjk', 'selpinyin'), ('lora_pinyin_str', 'lora_mean_cjk'), ('lora_pinyin_shuf', 'lora_mean_cjk'), ('lora_mean_pinyin', 'lora_mean_cjk'),
         ('lora_comp_nbrs', 'lora_mean_cjk'), ('mean_cjk', 'unk'), ('lora_mean_cjk', 'unk'), ('lora_selpinyin', 'unk'), ('lora_compemb', 'unk'), ('lora_mean_cjk', 'lora_selgloss'), ('lora_selgloss', 'unk'), ('lora_selvariant', 'unk')]


# English function words: too generic to count as a translation of a specific character
STOP = set('a an the and or but nor of to in on at by for with from as is are was were be been being have has had do does did not no so if than then this that these those it its he she they we you i me him her them us our your their his my which who whom what when where why how all any each both few more most other some such only own same too very can will just also there here up down out over under again further once into about'.split())


def load_cedict(script='simp'):
    d = defaultdict(list)
    for l in open(ROOT / 'data' / 'cedict_ts.u8', encoding='utf-8'):
        if l.startswith('#'):
            continue
        m = re.match(r'(\S+) (\S+) \[([^\]]*)\] /(.*)/\s*$', l)
        if not m:
            continue
        simp, py, gl = (m.group(2) if script == 'simp' else m.group(1)), m.group(3), m.group(4)
        if any(s[:1].isupper() for s in py.split()):  # proper noun entry
            continue
        gs = []
        for g in re.split(r'[/;]', gl):
            g = re.sub(r'\([^)]*\)', '', g).strip()
            if not g or g.startswith(('CL:', 'variant of', 'old variant', 'surname', 'see ', 'used in', 'abbr.')):
                continue
            g = re.sub(r'^to ', '', g).strip().lower()
            if 2 <= len(g) <= 40 and re.fullmatch(r"[a-z][a-z' -]*", g) and g not in STOP:
                gs.append(g)
        if gs:
            d[simp] += gs
    return d


def gloss_re(g):
    return re.compile(r'\b' + re.escape(g) + (r'(?:s|es|ed|d|ing)?' if ' ' not in g else '') + r'\b', re.I)


def content_items(z_list, e_list, unknown, ced=None, maxlen=None):
    """Content-word targets per sentence (same rule as main()); returns [(sentence_idx, char, word, [glosses])]."""
    ced = ced or load_cedict(); maxlen = maxlen or max(map(len, ced))
    items = []
    for i, (z, e) in enumerate(zip(z_list, e_list)):
        names = N.targets(z, e, unknown)
        name_syl = {s for w in names for seg in N.pinyin_segmentations(w.lower()) for s in seg}
        for p, ch in enumerate(z):
            if ch not in unknown:
                continue
            reads = {re.sub(r'[^a-z]', '', r) for r in pinyin(ch, style=Style.NORMAL, heteronym=True)[0]}
            if reads & name_syl:
                continue
            best = next((z[a:a + L] for L in range(min(maxlen, len(z)), 0, -1)
                         for a in range(max(0, p - L + 1), min(p, len(z) - L) + 1) if z[a:a + L] in ced), None)
            if best:
                tg = sorted({g for g in ced[best] if gloss_re(g).search(e)})
                if tg:
                    items.append((i, ch, best, tg))
    return items


def main():
    ced = load_cedict()
    maxlen = max(map(len, ced))
    held = U.load_heldout()
    rows, crow, sample = [], [], []
    for m in ['nllb-3.3B', 'nllb-600M', 'opus-mt', 'm2m100-1.2B']:
        cfg = U.MODELS[m]
        tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        unknown = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
        df = held[[bool(unknown & set(z)) for z in held.zh]].reset_index(drop=True)
        preds = {c: N.final(m, c) for c in CONDS}
        preds = {c: p for c, p in preds.items() if p is not None}
        mined_zh = '\n'.join(json.loads(l)['zh'] for l in open(ROOT / 'data' / ('unk_train_pairs_k50.jsonl' if m.startswith('nllb') else f'unk_train_pairs_k50_{m}.jsonl'), encoding='utf-8'))
        items, name_only = [], []
        for i, (z, e) in enumerate(zip(df.zh, df.en)):
            names = N.targets(z, e, unknown)
            name_syl = {s for w in names for seg in N.pinyin_segmentations(w.lower()) for s in seg}
            all_name = True
            for p, ch in enumerate(z):
                if ch not in unknown:
                    continue
                reads = {re.sub(r'[^a-z]', '', r) for r in pinyin(ch, style=Style.NORMAL, heteronym=True)[0]}
                if not (reads & name_syl):
                    all_name = False
                best = None
                for L in range(min(maxlen, len(z)), 0, -1):
                    for a in range(max(0, p - L + 1), min(p, len(z) - L) + 1):
                        if z[a:a + L] in ced:
                            best = z[a:a + L]; break
                    if best:
                        break
                if not best:
                    continue
                tg = sorted({g for g in ced[best] if gloss_re(g).search(e)})
                if tg and not (reads & name_syl):
                    items.append((i, ch, best, tg))
            name_only.append(all_name)
        idx = sorted({i for i, *_ in items})
        hits = {c: np.array([any(gloss_re(g).search(preds[c][i]) for g in tg) for i, _, _, tg in items], float) for c in preds}
        sent = np.array([i for i, *_ in items])
        uniq = np.unique(sent)
        bi = np.random.default_rng(0).integers(0, len(uniq), (10_000, len(uniq)))
        pos = {s: np.where(sent == s)[0] for s in uniq}
        seen = np.array([w in mined_zh for _, _, w, _ in items])  # word occurs in the mined training pairs (zh side)
        for c in preds:
            rows.append(dict(model=m, cond=c, subset='all', n_items=len(items), n_sents=len(uniq), rate=float(hits[c].mean())))
            for sub, mk in [('seen', seen), ('unseen', ~seen)]:
                if mk.any():
                    rows.append(dict(model=m, cond=c, subset=sub, n_items=int(mk.sum()), n_sents=len(set(sent[mk])), rate=float(hits[c][mk].mean())))
        for a, b in PAIRS:  # sentence-level bootstrap: resample sentences, sum item differences within each
            if a not in hits or b not in hits:
                continue
            for sub, mk in [('all', np.ones(len(items), bool)), ('seen', seen), ('unseen', ~seen)]:
                if not mk.any():
                    continue
                d = (hits[a] - hits[b]) * mk
                us = np.unique(sent[mk]); bb = np.random.default_rng(0).integers(0, len(us), (10_000, len(us)))
                per = np.array([d[pos[x]].sum() for x in us]); cnt = np.array([mk[pos[x]].sum() for x in us])
                bm = per[bb].sum(1) / cnt[bb].sum(1); dd = per.sum() / cnt.sum()
                rows.append(dict(model=m, cond=f'{a}-{b}', subset=sub, n_items=int(mk.sum()), n_sents=len(us), rate=float(dd),
                                 p=float(2 * norm.sf(abs(dd) / bm.std(ddof=1))) if bm.std() > 0 else 1.0))
        # COMET on name-only vs other affected sentences
        no = np.array(name_only)
        for c in preds:
            sc = np.array(json.load(open(sorted((ROOT / 'results' / 'unk_v3' / m).glob(f'{c}_heldout_affected_step*.json'),
                                                key=lambda f: int(re.search(r'step(\d+)', f.name).group(1)))[-1]))['comet_scores'])
            for sub, mask in [('name_only', no), ('other', ~no)]:
                crow.append(dict(model=m, cond=c, subset=sub, n=int(mask.sum()), comet=float(sc[mask].mean())))
        if m == 'nllb-3.3B':
            rng = np.random.default_rng(0)
            for k in rng.choice(len(items), size=min(50, len(items)), replace=False):
                i, ch, w, tg = items[k]
                sample.append(dict(sentence=int(i), char=ch, word=w, glosses='|'.join(tg), zh=df.zh[i], ref=df.en[i],
                                   fix=preds['lora_mean_cjk'][i], judge_target_ok='', judge_fix_ok=''))
        print(m, 'content-word items', len(items), 'in', len(uniq), 'sentences; name-only sentences', int(no.sum()), flush=True)
    pd.DataFrame(rows).to_csv(ROOT / 'results' / 'content_words.csv', index=False)
    pd.DataFrame(crow).to_csv(ROOT / 'results' / 'content_words_comet.csv', index=False)
    pd.DataFrame(sample).to_csv(ROOT / 'results' / 'content_words_sample50.csv', index=False)
    r = pd.DataFrame(rows)
    print(r.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
