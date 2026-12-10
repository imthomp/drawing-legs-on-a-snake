"""The zero-data example table: the eligibility rule, and every shown row traces verbatim to the stored outputs."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import zero_data_example as zx  # noqa: E402


def _items(verdicts, name_only=False, src='一【镁】二'):
    return {(0, s): {'idx': 0, 'system': s, 'p_yes': 0.9 if v else 0.1, 'name_only': name_only, 'src': src, 'ref': 'r', 'hyp': 'h'}
            for s, v in verdicts.items()}


def test_eligible_needs_the_pattern_under_both_judges():
    good = {'mean': False, 'gm_full_ctx_py': False, 'synth10_prior': True, 'full50': True}
    assert zx.eligible(_items(good), _items(good), 0)
    gemma_differs = dict(good, mean=True)
    assert not zx.eligible(_items(good), _items(gemma_differs), 0)
    assert not zx.eligible(_items(good, name_only=True), _items(good, name_only=True), 0)
    two = '【镁】【钙】'
    assert not zx.eligible(_items(good, src=two), _items(good, src=two), 0)


def test_tail_requires_the_anchor():
    assert zx.tail('a b containing c', 'containing') == r'\ldots{} containing c'
    with pytest.raises(AssertionError):
        zx.tail('no anchor here', 'containing')


def test_table_rows_trace_to_stored_outputs():
    meta = ROOT / 'results' / 'zs_example.json'
    items = ROOT / 'results' / f'llm_word_judge_items_zsteach{zx.CHOSEN[0]}_{zx.MODEL}.jsonl'
    if not (meta.is_file() and items.is_file()):
        pytest.skip('judge items are not in the repository')
    idx = json.loads(meta.read_text(encoding='utf-8'))['chosen']['idx']
    rec = {r['system']: r for r in map(json.loads, items.read_text(encoding='utf-8').splitlines()) if r['idx'] == idx}
    rows = dict(re.findall(r'^(.+?) & \\ldots\{\} (.+?) \\\\', (ROOT / 'latex' / 'generated' / 'table_zsexample.tex').read_text(encoding='utf-8'), re.M))
    assert rec['mean']['ref'].endswith(rows['Reference'])
    for system, label in zx.SYSTEMS:
        assert rec[system]['hyp'].endswith(rows[label]), label
    assert rec['mean']['src'].replace(f'【{zx.CHOSEN[1]}】', r'\underline{' + zx.CHOSEN[1] + '}').endswith(rows['Source'])
