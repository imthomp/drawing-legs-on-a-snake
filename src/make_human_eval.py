"""
make_human_eval.py — Human rank evaluation (lab protocol) for the unknown-character fix.

Protocol: N random samples from the held-out sentences that contain a character the model maps to <unk>.
Evaluators see the Chinese source, the English reference, and the two system translations (side randomized),
compare each translation to the reference, and give the better translation 1 and the other 2 (ties allowed:
both 1 or both 2). Rank metric = mean score per system (1–2, lower is better).
Agreement: Fleiss' kappa over {system_a, tie, system_b}; Krippendorff's alpha (ordinal, domain [0,1,2]);
counts of Unanimous / Soft / Hard-with-tie / Hard sentences.

  make : python src/make_human_eval.py --a A_preds.json --b B_preds.json --a_name lora_new_embeddings --b_name lora_only
  score: python src/make_human_eval.py --score human_eval/annotator_*.csv
Outputs: human_eval/items.csv (for evaluators), human_eval/key.csv (hidden), human_eval/INSTRUCTIONS.md,
         human_eval/results.json (after scoring).
"""
import argparse
import json
import random
from pathlib import Path

import krippendorff
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'human_eval'

INSTRUCTIONS = """# Translation ranking — instructions

Each row has a Chinese **source** sentence, an English **reference** translation, and two machine translations
(**translation_1**, **translation_2**). The two come from different systems, in random order.

Compare each machine translation to the reference (use the Chinese source to check meaning when helpful) and
fill in two columns:

- `score_1` and `score_2`: give the **better** translation a **1** and the other a **2**.
- If they are equally good (or equally bad), give them the **same** score (both 1 or both 2).

Judge mainly how well each translation conveys the meaning of the reference/source — names, numbers, places,
and rare characters matter. Use fluency only to break near-ties. If the two translations are identical, give
both a 1.

The optional `comment` column is for anything notable. Please work independently and do not discuss items
with other evaluators until everyone is finished. Save your file as `annotator_<yourname>.csv`.
"""


def make(a_file, b_file, a_name, b_name, n, seed):
    A, B = json.load(open(a_file)), json.load(open(b_file))
    assert A['predictions'] and len(A['predictions']) == len(B['predictions'])
    srcs, refs = A.get('sources'), A.get('references')
    if srcs is None:   # train_unk_embeddings stores predictions only: rebuild the same affected subset
        import unk_embedding_init as U
        from transformers import AutoTokenizer
        cfg = U.MODELS[MODEL]
        tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        new = {c for c in U.cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)['input_ids']}
        df = U.load_eval_sets()[EVAL]
        df = df[[bool(new & set(z)) for z in df['zh']]].reset_index(drop=True)
        assert len(df) == len(A['predictions']), (len(df), len(A['predictions']))
        srcs, refs = df['zh'].tolist(), df['en'].tolist()
        global UNKNOWN
        UNKNOWN = new
    rng = random.Random(seed)
    pick = sorted(rng.sample(range(len(srcs)), min(n, len(srcs))))
    items, key = [], []
    for k, i in enumerate(pick):
        a_first = rng.random() < 0.5
        t1, t2 = (A, B) if a_first else (B, A)
        items.append(dict(id=k + 1, source=srcs[i], reference=refs[i], translation_1=t1['predictions'][i],
                          translation_2=t2['predictions'][i], score_1='', score_2='', comment=''))
        key.append(dict(id=k + 1, src_index=i, translation_1=a_name if a_first else b_name,
                        translation_2=b_name if a_first else a_name,
                        identical=A['predictions'][i].strip() == B['predictions'][i].strip()))
    OUT.mkdir(exist_ok=True)
    clean = lambda t: ' '.join(str(t).split())          # mteval TSV: no tabs/newlines
    # mteval (byu-matrix-lab/mteval) rank batches: header "source<TAB>sysA<TAB>sysB"; the app shows the first
    # column in a box, shuffles translation order per evaluator, hides headers, and exports results keyed by
    # the first column -> prefix [#id] so keys are unique and joinable.
    a_preds = {k['id']: A['predictions'][k['src_index']] for k in key}
    b_preds = {k['id']: B['predictions'][k['src_index']] for k in key}
    with open(OUT / 'mteval_english_reference.tsv', 'w', encoding='utf-8') as f:
        f.write(f'source\t{a_name}\t{b_name}\n')
        for k in key:
            f.write(f"[#{k['id']}] {clean(refs[k['src_index']])}\t{clean(a_preds[k['id']])}\t{clean(b_preds[k['id']])}\n")
    unknown = UNKNOWN or set()
    mark = lambda z: ''.join(f'【{c}】' if c in unknown else c for c in z)
    sub = sorted(random.Random(seed + 1).sample([k['id'] for k in key], min(N_CHECK, len(key))))
    with open(OUT / 'mteval_chinese_check.tsv', 'w', encoding='utf-8') as f:
        f.write(f'source\t{a_name}\t{b_name}\n')
        for i in sub:
            k = key[i - 1]
            f.write(f"[#{i}] {clean(mark(srcs[k['src_index']]))} ‖ Reference: {clean(refs[k['src_index']])}"
                    f"\t{clean(a_preds[i])}\t{clean(b_preds[i])}\n")
    pd.DataFrame(items).to_csv(OUT / 'items.csv', index=False)
    pd.DataFrame(key).to_csv(OUT / 'key.csv', index=False)
    (OUT / 'INSTRUCTIONS.md').write_text(INSTRUCTIONS)
    print(f'sampled {len(pick)} of {len(srcs)} sentences ({sum(k["identical"] for k in key)} with identical outputs)'
          f' → {OUT}/items.csv; key in {OUT}/key.csv')


def read_scores(f, key, a_name, b_name):
    """Return (ids, score_a, score_b) from an mteval results.tsv export or a filled items.csv."""
    if f.endswith('.tsv'):
        d = pd.read_csv(f, sep='\t', quoting=3, dtype=str)
        ids = d['source'].str.extract(r'^\[#(\d+)\]')[0].astype(int)
        assert ids.is_unique, f'{f}: duplicate item ids'
        return ids.values, d[a_name].astype(int).values, d[b_name].astype(int).values
    d = pd.read_csv(f).set_index('id')
    s1, s2 = d.score_1.astype(int), d.score_2.astype(int)
    t1 = key.loc[d.index, 'translation_1'].values
    return d.index.values, np.where(t1 == a_name, s1, s2), np.where(t1 == a_name, s2, s1)


def score(files, a_name, b_name):
    key = pd.read_csv(OUT / 'key.csv').set_index('id')
    per, cats, common = {}, {}, None
    loaded = {}
    for f in files:
        ids, sa, sb = read_scores(f, key, a_name, b_name)
        assert set(np.unique(sa)) <= {1, 2} and set(np.unique(sb)) <= {1, 2}, f'{f}: scores must be 1 or 2'
        loaded[f] = pd.DataFrame({'a': sa, 'b': sb}, index=ids)
        common = set(ids) if common is None else common & set(ids)
    common = sorted(common)
    for f in files:
        d = loaded[f].loc[common]
        sa, sb = d.a.values, d.b.values
        name = Path(f).stem.replace('annotator_', '')
        assert name not in per, f'duplicate evaluator name {name}: rename result files to <evaluator>.tsv'
        wins_a, wins_b, ties = int((sa < sb).sum()), int((sb < sa).sum()), int((sa == sb).sum())
        per[name] = dict(rank_a=float(sa.mean()), rank_b=float(sb.mean()), wins_a=wins_a, wins_b=wins_b, ties=ties,
                         sign_p=float(binomtest(wins_a, wins_a + wins_b).pvalue) if wins_a + wins_b else 1.0)
        cats[name] = np.where(sa < sb, 2, np.where(sb < sa, 0, 1))   # 0=b, 1=tie, 2=a (ordinal)
    C = np.array(list(cats.values()))          # raters × items
    table, _ = aggregate_raters(C.T, n_cat=3)
    kappa = float(fleiss_kappa(table, method='fleiss'))
    alpha = float(krippendorff.alpha(reliability_data=C, level_of_measurement='ordinal', value_domain=[0, 1, 2]))
    kinds = {'unanimous': 0, 'soft': 0, 'hard_with_tie': 0, 'hard': 0}
    for col in C.T:
        s = set(col)
        if len(s) == 1: kinds['unanimous'] += 1
        elif not {0, 2} <= s: kinds['soft'] += 1
        elif 1 in s: kinds['hard_with_tie'] += 1
        else: kinds['hard'] += 1
    avg = {k: float(np.mean([p[k] for p in per.values()])) for k in ['rank_a', 'rank_b', 'wins_a', 'wins_b', 'ties']}
    res = dict(system_a=a_name, system_b=b_name, n_items=int(C.shape[1]), n_raters=int(C.shape[0]),
               average=avg, per_rater=per, fleiss_kappa=kappa, krippendorff_alpha_ordinal=alpha, disagreement=kinds)
    json.dump(res, open(OUT / f'results{TAG}.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--a'); ap.add_argument('--b')
    ap.add_argument('--a_name', default='lora_new_embeddings'); ap.add_argument('--b_name', default='lora_only')
    ap.add_argument('--n', type=int, default=200); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--score', nargs='*')
    ap.add_argument('--model', default='nllb-3.3B'); ap.add_argument('--eval', default='heldout')
    ap.add_argument('--n_check', type=int, default=50)
    ap.add_argument('--tag', default='')
    x = ap.parse_args()
    MODEL, EVAL, N_CHECK, UNKNOWN, TAG = x.model, x.eval, x.n_check, None, x.tag
    score(x.score, x.a_name, x.b_name) if x.score else make(x.a, x.b, x.a_name, x.b_name, x.n, x.seed)
