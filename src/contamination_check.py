"""contamination_check.py — Are the LLM-written examples paraphrases of the test sentences? (written 2026-12-07 before running)

The teacher (Qwen2.5-32B) may have seen FLORES+ / WMT; the generation-time leak guard only drops verbatim 12-character
overlaps. For every held-out sentence of the pilot and confirmation splits (_s1.._s4, both NLLB sizes), we find, among the
LLM-written examples for the held-out characters it contains, the most similar one by
  - longest common substring (characters), and
  - sentence chrF (sacrebleu, example scored against the test sentence).
FIXED BEFORE LOOKING: a test sentence is near-duplicated if its closest example shares >= 8 consecutive characters with it
or reaches chrF >= 50. The robustness check recomputes each cell's judged-correct rates and the pooled recovered shares of
the synthetic variants after dropping near-duplicated sentences, from the judge item files (no retraining).
Extension (2026-12-08, after the main check; descriptive): the same near-duplicate test for the other teacher files
(Gemma teacher, no-dictionary, definitional sentences, definitional sentences without pinyin; ranks 0-9, the ten examples
each arm trains on) against the same held-out sentences, reported as counts only.
Writes results/contamination_check.json. Usage: PYTHONPATH=src python src/contamination_check.py"""
import json
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LCS_MIN, CHRF_MIN = 8, 50.0
CELLS = [(m, s) for m in ['nllb-600M', 'nllb-3.3B'] for s in ['_s1', '_s2', '_s3', '_s4']]
JUDGES = {'qwen': '', 'gemma': '_gemma-2-27b-it'}


def lcs_len(a, b):
    """Length of the longest common substring of a and b."""
    m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size


def closest(sentence, examples, chrf):
    """(max common-substring length, max chrF) of `sentence` against a list of example sentences."""
    if not examples:
        return 0, 0.0
    return max(lcs_len(sentence, e) for e in examples), max(chrf.sentence_score(e, [sentence]).score for e in examples)


def near_duplicate(lcs, chrf_score):
    return lcs >= LCS_MIN or chrf_score >= CHRF_MIN


OTHER_TEACHERS = ['llm_teacher_gemma_pairs.jsonl', 'llm_teacher_nodict_pairs.jsonl', 'llm_teacher_defsent_pairs.jsonl',
                  'llm_teacher_defsentnp_pairs.jsonl']


def load_examples(name, max_rank):
    ex = defaultdict(list)
    for line in open(ROOT / 'data' / name, encoding='utf-8'):
        p = json.loads(line)
        if p['rank'] < max_rank:
            ex[p['char']].append(p['zh'])
    return ex


def test_sentences():
    """{source sentence: held-out characters it contains} over every cell judged for the teacher arms."""
    out = {}
    for m, sp in CELLS:
        H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
        f = ROOT / 'results' / f'llm_word_judge_items_zsteach{sp}_{m}.jsonl'
        if f.exists():
            for line in open(f, encoding='utf-8'):
                z = json.loads(line)['src'].replace('【', '').replace('】', '')
                out[z] = out.get(z, set()) | (set(z) & H)
    return out


def other_teachers(chrf):
    sents, res = test_sentences(), {}
    for name in OTHER_TEACHERS:
        if not (ROOT / 'data' / name).exists():
            continue
        ex = load_examples(name, 10)
        sim = [closest(z, [e for c in hs for e in ex.get(c, [])], chrf) for z, hs in sents.items()]
        res[name] = dict(sentences=len(sim), near_duplicates=sum(near_duplicate(*x) for x in sim),
                         lcs_max=max(x[0] for x in sim), chrf_max=max(x[1] for x in sim))
    return res


def main():
    from sacrebleu.metrics import CHRF
    chrf = CHRF()
    ex = load_examples('llm_teacher_pairs.jsonl', 20)
    out = {'thresholds': {'lcs_min': LCS_MIN, 'chrf_min': CHRF_MIN}, 'cells': {}, 'pooled': {}}
    cache = {}
    all_lcs, all_chrf = [], []
    rates = {j: {} for j in JUDGES}
    for m, sp in CELLS:
        H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
        for j, jt in JUDGES.items():
            f = ROOT / 'results' / f'llm_word_judge_items_zsteach{sp}_{m}{jt}.jsonl'
            if not f.exists():
                continue
            items = [json.loads(l) for l in open(f, encoding='utf-8')]
            by = defaultdict(dict)
            for it in items:
                by[it['idx']][it['system']] = float(it['p_yes'] > .5)
                by[it['idx']]['_src'] = it['src'].replace('【', '').replace('】', '')
            dup = {}
            for idx, d in by.items():
                z = d['_src']
                if z not in cache:
                    exs = [e for c in set(z) & H for e in ex.get(c, [])]
                    cache[z] = closest(z, exs, chrf)
                    all_lcs.append(cache[z][0]); all_chrf.append(cache[z][1])
                dup[idx] = near_duplicate(*cache[z])
            systems = [s for s in next(iter(by.values())) if not s.startswith('_')]
            keep = [i for i in by if not dup[i]]
            r_all = {s: sum(by[i][s] for i in by) / len(by) for s in systems}
            r_keep = {s: sum(by[i][s] for i in keep) / max(len(keep), 1) for s in systems}
            out['cells'][f'{j}|{m}{sp}'] = dict(n=len(by), near_duplicates=sum(dup.values()), rates_all=r_all, rates_clean=r_keep)
            rates[j][f'{m}{sp}'] = (r_all, r_keep)
    for j, cells in rates.items():
        for name, k in [('all', 0), ('clean', 1)]:
            den = sum(r[k]['full50'] - r[k]['mean'] for r in cells.values())
            vs = [v for v in ['synth10_prior', 'synth20_prior', 'synth20_mean', 'gm_full_ctx_py'] if all(v in r[k] for r in cells.values())]
            out['pooled'][f'{j}|{name}'] = {v: sum(r[k][v] - r[k]['mean'] for r in cells.values()) / den for v in vs} | {'cells': len(cells)}
    import numpy as np
    out['similarity'] = dict(sentences=len(all_lcs), lcs_percentiles={q: float(np.percentile(all_lcs, q)) for q in [50, 90, 99, 100]},
                             chrf_percentiles={q: float(np.percentile(all_chrf, q)) for q in [50, 90, 99, 100]},
                             near_duplicate_share=float(np.mean([near_duplicate(a, b) for a, b in zip(all_lcs, all_chrf)])))
    out['other_teachers'] = other_teachers(chrf)
    json.dump(out, open(ROOT / 'results' / 'contamination_check.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'cells'}, indent=1))


if __name__ == '__main__':
    main()
