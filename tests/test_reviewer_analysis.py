import csv
import json

from pytest import approx, raises
from sacrebleu.metrics import CHRF

import reviewer_analysis as review
from reviewer_analysis import generation_flags, information_contrasts


def test_reviewer_contrasts_pool_gains_before_dividing_and_require_both_judges():
    first = dict(mean=.1, full50=.2, gm_full_ctx_py=.15, synth10_mean=.19, nodict10_mean=.18, def10_mean=.14)
    second = dict(mean=.2, full50=.5, gm_full_ctx_py=.3, synth10_mean=.43, nodict10_mean=.4, def10_mean=.33)
    rates = {'qwen': {'first': first, 'second': second}, 'gemma': {'first': first, 'second': second}}
    out = information_contrasts(rates)
    assert out['pooled']['qwen']['synth10_mean'] == approx(.8)
    assert out['contrasts']['gemma']['def10_mean-gm_full_ctx_py'] == approx(.05)
    assert out['usage_criterion_met']
    rates['gemma']['second'] = second | {'nodict10_mean': .24}
    assert not information_contrasts(rates)['usage_criterion_met']


def test_writing_thresholds_are_strict_and_no_output_has_undefined_precision():
    assert generation_flags(None, 20, 20) == {'low_precision': False, 'chrf_drop': False}
    assert generation_flags(.1, 19, 20) == {'low_precision': False, 'chrf_drop': False}
    assert generation_flags(.09, 18.9, 20) == {'low_precision': True, 'chrf_drop': True}


def test_writing_audits_predictions_and_applies_failure_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(review, 'MODELS', ['test'])
    monkeypatch.setattr(review, 'SPLITS', ['_s1'])
    folder = tmp_path / 'into_zh' / 'test'
    folder.mkdir(parents=True)
    refs = ['你好甲']
    context = {'en': ['hello'], 'zh_ref': refs}

    def write(path, document):
        path.write_text(json.dumps(document), encoding='utf-8')

    write(tmp_path / 'zs_heldout_chars_test_s1.json', {'heldout_chars': ['甲', '乙']})
    conditions = {s: ['你好'] for s in ('zs', *review.SWAPS)}
    conditions['radical'] = ['你好乙']
    write(folder / 'zs_s1.json', context | {'predictions': conditions})
    for mode in ('synth', 'few50'):
        write(folder / f'{mode}_s1.json', context | {'predictions': {mode: refs}})
    summaries = {('mean' if s == 'zs' else s): {
        'recall': 0, 'precision': 0 if s == 'radical' else None,
        'chrf': CHRF().corpus_score(hyp, [refs]).score,
    } for s, hyp in conditions.items()}
    summaries.update({s: {'recall': 1, 'precision': 1, 'chrf': 100} for s in ('synth', 'few50')})
    write(tmp_path / 'into_zh_summary.json', {'test': {'heldout_s1': summaries}})

    out = review.writing(tmp_path, tmp_path)
    assert out['generation_warning_generalizes']
    assert out['cells']['test_s1']['radical']['emissions'] == 1

    write(folder / 'synth_s1.json', context | {'zh_ref': ['wrong'], 'predictions': {'synth': refs}})
    with raises(ValueError, match='misaligned data'):
        review.writing(tmp_path, tmp_path)


def test_information_audits_raw_judgments_against_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(review, 'MODELS', ['test'])
    monkeypatch.setattr(review, 'SPLITS', ['_s1'])
    folder = tmp_path / 'unk_v3_zs_s1' / 'test'
    folder.mkdir(parents=True)
    (tmp_path / 'zs_heldout_chars_test_s1.json').write_text(json.dumps({'heldout_chars': ['甲']}))
    stem = tmp_path / 'unk_train_pairs_k50_zs_test_s1'
    base = {'zh': '你好', 'en': 'hello'}

    def write_rows(path, rows):
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    write_rows(stem.with_suffix('.jsonl'), [base])
    for arm, filename in review.ARMS.items():
        pair = {'zh': '甲', 'en': 'first'}
        write_rows(tmp_path / filename, [pair | {'char': '甲', 'rank': 0}])
        write_rows(tmp_path / f'{stem.name}_{arm}10.jsonl', [base, pair])
    items = []
    for system in review.SYSTEMS:
        (folder / f'zs_preds_{system}.json').write_text(json.dumps({'predictions': [system]}))
        items.append(dict(system=system, idx=0, p_yes=int(system in ('full50', 'synth10_mean', 'nodict10_mean')),
                          hyp=system, src='【甲】', ref='first'))
    for suffix in review.JUDGES.values():
        write_rows(tmp_path / f'llm_word_judge_items_zsinfo_s1_test{suffix}.jsonl', items)
        with (tmp_path / f'llm_word_judge_zsinfo_s1_test{suffix}.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['system', 'subset', 'n', 'correct'])
            writer.writerows([item['system'], 'all', 1, item['p_yes']] for item in items)

    assert review.information(tmp_path, tmp_path)['usage_criterion_met']
    items[0]['hyp'] = 'different prediction'
    write_rows(tmp_path / 'llm_word_judge_items_zsinfo_s1_test.jsonl', items)
    with raises(ValueError, match='misaligned judge inputs'):
        review.information(tmp_path, tmp_path)
