"""writing_trained.py — Pre-registered reading of follow-up e (notes/prereg_followup_experiments.md, section e):
writing with trained rows. For each arm (all mean start, trained English->Chinese on the zero-data data plus the arm's
pairs) and cell (NLLB-600M / NLLB-3.3B x files _s1/_s2): recall / precision of the held-out characters (clipped counts
per sentence), emissions, chrF; "breaks generation" = precision < 10% or chrF more than 1 point below the mean row of
the same split (results/into_zh/<model>/zs<sp>.json, prediction 'zs'). Reading: def10 and defsent10 break in >= 3 of 4
cells while synth10 and gsynth10 break in none. Writes results/writing_trained.json.
Usage: PYTHONPATH=src python src/writing_trained.py"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS, SPLITS = ['nllb-600M', 'nllb-3.3B'], ['_s1', '_s2']
ARMS = ['def10', 'defsent10', 'defsentnp10', 'synth10', 'nodict10', 'gsynth10']


def scores(hyps, refs, H):
    """Recall, precision (None if never emitted), emissions of the held-out characters."""
    mt = rn = hn = 0
    for h, r in zip(hyps, refs):
        rc, hc = Counter(x for x in r if x in H), Counter(x for x in h if x in H)
        mt += sum(min(v, hc[k]) for k, v in rc.items()); rn += sum(rc.values()); hn += sum(hc.values())
    return mt / rn, (mt / hn if hn else None), hn


def breaks(precision, chrf_drop):
    return (precision is not None and precision < 0.10) or chrf_drop > 1


def main():
    from sacrebleu.metrics import CHRF
    out, broken = {'cells': {}}, Counter()
    for m in MODELS:
        for sp in SPLITS:
            H = set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{sp}.json'))['heldout_chars'])
            zs = json.load(open(ROOT / 'results' / 'into_zh' / m / f'zs{sp}.json', encoding='utf-8'))
            refs = zs['zh_ref']
            base = CHRF().corpus_score(zs['predictions']['zs'], [refs]).score
            cell = {'mean_chrf': base}
            for a in ARMS:
                f = ROOT / 'results' / 'into_zh' / m / f'{a}_mean{sp}.json'
                if not f.exists():
                    continue
                d = json.load(open(f, encoding='utf-8'))
                assert d['zh_ref'] == refs
                hyps = d['predictions']['synth']
                rec, pre, em = scores(hyps, refs, H)
                c = CHRF().corpus_score(hyps, [refs]).score
                cell[a] = {'recall': rec, 'precision': pre, 'emissions': em, 'chrf': c, 'chrf_drop': base - c, 'breaks': breaks(pre, base - c)}
                broken[a] += cell[a]['breaks']
            out['cells'][f'{m}{sp}'] = cell
    out['breaks_in_cells'] = dict(broken)
    out['reading_holds'] = (broken['def10'] >= 3 and broken['defsent10'] >= 3 and broken['synth10'] == 0 and broken['gsynth10'] == 0)
    json.dump(out, open(ROOT / 'results' / 'writing_trained.json', 'w'), indent=1)
    for c, v in out['cells'].items():
        print(c, {a: (round(x['recall'], 3), x['precision'] and round(x['precision'], 3), x['emissions'], round(x['chrf_drop'], 1)) for a, x in v.items() if a != 'mean_chrf'})
    print(out['breaks_in_cells'], 'reading holds:', out['reading_holds'])


if __name__ == '__main__':
    main()
