"""Preregistered reviewer analyses and input audits. Run with PYTHONPATH=src."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from pilot_decision import JUDGES, MODELS

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('_s1', '_s2')
# The prediction writer labels gm_full_ctx_py as "prior".
SWAPS = ('radical', 'pred_struct', 'pred_glyph', 'pinyin', 'gloss', 'gloss_mapped', 'prior')
ARMS = {'synth': 'llm_teacher_pairs.jsonl', 'nodict': 'llm_teacher_nodict_pairs.jsonl', 'def': 'definition_pairs.jsonl'}
SYSTEMS = ('mean', 'gm_full_ctx_py', 'full50', *(f'{arm}10_mean' for arm in ARMS))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def jsonl(path):
    with path.open(encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def information_contrasts(cells):
    """Pool gains over the same model/split cells within each judge."""
    pooled = {}
    for judge, rates in cells.items():
        full = sum(r['full50'] - r['mean'] for r in rates.values())
        require(full > 0, f'{judge}: pooled full-data gain must be positive')
        pooled[judge] = {s: sum(r[s] - r['mean'] for r in rates.values()) / full for s in SYSTEMS}
    comparisons = [('synth10_mean', 'nodict10_mean'), ('def10_mean', 'synth10_mean'), ('def10_mean', 'gm_full_ctx_py')]
    return {
        'pooled': pooled,
        'contrasts': {j: {f'{a}-{b}': r[a] - r[b] for a, b in comparisons} for j, r in pooled.items()},
        'usage_criterion_met': set(pooled) == set(JUDGES) and all(
            r['nodict10_mean'] >= r['def10_mean'] and r['synth10_mean'] > r['def10_mean'] for r in pooled.values()),
    }


def generation_flags(precision, chrf, mean_chrf):
    """Undefined precision for zero emissions is distinct from low precision."""
    return {'low_precision': precision is not None and precision < 0.10, 'chrf_drop': mean_chrf - chrf > 1}


def writing(results, data):
    summary = load(results / 'into_zh_summary.json')
    from sacrebleu.metrics import CHRF
    metric = CHRF()
    cells = {}
    for model in MODELS:
        folder = results / 'into_zh' / model
        for split in SPLITS:
            tag = model + split
            base = load(folder / f'zs{split}.json')
            refs = base['zh_ref']
            chars = set(load(data / f'zs_heldout_chars_{tag}.json')['heldout_chars'])
            predictions = base['predictions']
            require(set(predictions) == {'zs', *SWAPS}, f'{tag}: incomplete swap predictions')
            predictions = {('mean' if s == 'zs' else s): preds for s, preds in predictions.items()}
            for mode in ('synth', 'few50'):
                other = load(folder / f'{mode}{split}.json')
                require(other['en'] == base['en'] and other['zh_ref'] == refs, f'{tag}/{mode}: misaligned data')
                predictions[mode] = other['predictions'][mode]
            require(len(base['en']) == len(refs) > 0, f'{tag}: misaligned references')
            gold = [Counter(c for c in ref if c in chars) for ref in refs]
            reference_count = sum(map(Counter.total, gold))
            require(reference_count > 0, f'{tag}: no target character occurrences')
            ho = summary[model][f'heldout{split}']
            cells[tag] = {}
            for system, preds in predictions.items():
                require(len(preds) == len(refs), f'{tag}/{system}: incomplete predictions')
                emitted = [Counter(c for c in pred if c in chars) for pred in preds]
                emissions = sum(map(Counter.total, emitted))
                matched = sum((h & r).total() for h, r in zip(emitted, gold))
                recall, precision = matched / reference_count, matched / emissions if emissions else None
                chrf = metric.corpus_score(preds, [refs]).score
                for key, value in [('recall', recall), ('precision', precision), ('chrf', chrf)]:
                    expected = ho[system][key]
                    agree = value is expected if value is None or expected is None else math.isclose(
                        value, expected, rel_tol=0, abs_tol=1e-12)
                    require(agree, f'{tag}/{system}: recomputed {key} differs')
                cells[tag][system] = dict(recall=recall, precision=precision, chrf=chrf, emissions=emissions)
            for system in SWAPS:
                metrics = cells[tag][system]
                metrics.update(generation_flags(metrics['precision'], metrics['chrf'], cells[tag]['mean']['chrf']))
    failures = [(tag, s) for tag, cell in cells.items() for s in SWAPS[:4]
                if cell[s]['low_precision'] or cell[s]['chrf_drop']]
    return {'cells': cells, 'non_definition_failures': failures, 'generation_warning_generalizes': bool(failures)}


def information(results, data):
    rates = {j: {} for j in JUDGES}
    pairs = {a: list(jsonl(data / f)) for a, f in ARMS.items()}
    for arm, rows in pairs.items():
        require(len({(r['char'], r['rank']) for r in rows}) == len(rows), f'{arm}: duplicate character/rank')
        require(all(r['char'] in r['zh'] and r['en'].strip() and r['rank'] >= 0 for r in rows),
                f'{arm}: invalid teacher pair')
    require(all(r['zh'] == r['char'] for r in pairs['def']), 'definition-only input must be the target character')
    for model in MODELS:
        for split in SPLITS:
            tag = model + split
            key = f'zsinfo{split}_{model}'
            chars = set(load(data / f'zs_heldout_chars_{tag}.json')['heldout_chars'])
            stem = f'unk_train_pairs_k50_zs_{tag}'
            base = list(jsonl(data / f'{stem}.jsonl'))
            require(not any(chars.intersection(p['zh']) for p in base), f'{tag}: held-out character in training base')
            for arm, source in pairs.items():
                extra = [{'zh': p['zh'], 'en': p['en']} for p in source if p['char'] in chars and p['rank'] < 10]
                require(bool(extra), f'{tag}/{arm}: no selected pairs')
                actual = list(jsonl(data / f'{stem}_{arm}10.jsonl'))
                require(actual == base + extra, f'{tag}/{arm}: training rows differ from preregistered inputs')
            folder = results / f'unk_v3_zs{split}' / model
            preds = {s: load(folder / f'zs_preds_{s}.json')['predictions'] for s in SYSTEMS}
            template = None
            for judge, suffix in JUDGES.items():
                by = {s: {} for s in SYSTEMS}
                for row in jsonl(results / f'llm_word_judge_items_{key}{suffix}.jsonl'):
                    s, i, p = row['system'], row['idx'], row['p_yes']
                    require(s in by and i not in by[s] and 0 <= p <= 1, f'{key}/{judge}: invalid item')
                    by[s][i] = row
                rates[judge][tag] = {}
                with (results / f'llm_word_judge_{key}{suffix}.csv').open() as stream:
                    aggregates = {r['system']: r for r in csv.DictReader(stream) if r['subset'] == 'all'}
                for s, items in by.items():
                    n = len(preds[s])
                    require(n > 0 and set(items) == set(range(n)), f'{key}/{judge}/{s}: missing or extra items')
                    ordered = [items[i] for i in range(n)]
                    alignment = [(r['src'], r['ref']) for r in ordered]
                    if template is None:
                        template = alignment
                    require(alignment == template and [r['hyp'] for r in ordered] == preds[s],
                            f'{key}/{judge}/{s}: misaligned judge inputs')
                    rate = sum(r['p_yes'] > 0.5 for r in ordered) / n
                    require(int(aggregates[s]['n']) == n and math.isclose(rate, float(aggregates[s]['correct']), abs_tol=1e-12),
                            f'{key}/{judge}/{s}: aggregate differs from raw judgments')
                    rates[judge][tag][s] = rate
    return information_contrasts(rates) | {'rates': rates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('section', choices=('writing', 'information'))
    args = parser.parse_args()
    results, data = ROOT / 'results', ROOT / 'data'
    run = writing if args.section == 'writing' else information
    report = run(results, data)
    path = results / f'reviewer_{args.section}.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
