"""Data audits on the paper's numbers: latex/generated/macros.tex must be exactly the rendering of results/ssot.json, every number
the LaTeX uses must come from it, and the derived headline quantities must follow from their inputs."""
import json
import re
from pathlib import Path

import pytest

from paper_text import read_macros

ROOT = Path(__file__).resolve().parent.parent
LATEX = ROOT / 'latex'
GEN = LATEX / 'generated'  # macros.tex and every table_*.tex (written by scripts/generate_macros_v2.py)
BUILTIN = {'Delta', 'IfFontExistsTF'}  # LaTeX/xeCJK commands that look like data macros


@pytest.fixture(scope='module')
def ssot():
    return json.load(open(ROOT / 'results' / 'ssot.json'))


@pytest.fixture(scope='module')
def macros():
    return read_macros(GEN / 'macros.tex')


def all_tex():
    return sorted(LATEX.glob('*.tex')) + sorted(GEN.glob('*.tex'))


def sources():
    return [f for f in all_tex() if f.name != 'macros.tex']


def tables():
    t = sorted(GEN.glob('table_*.tex'))
    assert len(t) >= 10, 'table files not found: a moved folder would make the table checks pass vacuously'
    return t


def test_macros_are_exactly_the_ssot(ssot, macros):
    assert set(macros) == set(ssot)
    assert [k for k in macros if macros[k] != ssot[k]['display']] == []


def test_every_ssot_entry_names_its_source(ssot):
    assert [k for k, v in ssot.items() if not str(v.get('source', '')).strip()] == []


def test_every_capitalized_macro_used_is_defined(macros):
    alltex = ''.join(f.read_text(encoding='utf-8') for f in all_tex())
    local = set(re.findall(r'\\(?:newcommand|providecommand|def)\{?\\([A-Za-z]+)', alltex))
    missing = {}
    for f in sources():
        used = set(re.findall(r'\\([A-Z][A-Za-z]+)', f.read_text(encoding='utf-8')))
        und = sorted(used - set(macros) - local - BUILTIN)
        if und:
            missing[f.name] = und
    assert missing == {}


def test_human_eval_is_marked_pending_until_labels_exist():
    # the old three-annotator section (archive/sec_human_framing_x.tex) was superseded by the 2026-12-07 redesign
    s = (LATEX / 'main.tex').read_text(encoding='utf-8')
    sec = s[s.index('\\section{Human Evaluation}'):s.index('\\section{Conclusion}')]
    assert '\\PENDINGNOTE{' in sec


def test_information_shares_agree_across_two_independent_scripts():
    """reviewer_analysis.py and coverage_matched.py compute the pooled shares separately; the paper uses both."""
    import json
    R = LATEX.parent / 'results'
    info, cm = json.loads((R / 'reviewer_information.json').read_text()), json.loads((R / 'coverage_matched.json').read_text())
    for j in ('qwen', 'gemma'):
        for s, v in cm[j]['all']['shares'].items():
            assert abs(v['point'] - info['pooled'][j][s]) < 1e-12, (j, s)


def test_table_cells_trace_to_ssot_entries(ssot):
    for f in tables():
        used = set(re.findall(r'\\([A-Z][A-Za-z]+)', f.read_text(encoding='utf-8'))) - BUILTIN
        assert [u for u in used if u not in ssot or not ssot[u].get('source')] == [], f.name


def raw(ssot, k):
    return ssot[k]['raw']


@pytest.mark.parametrize('J', ['', 'G'])
def test_recovered_share_on_confirmatory_splits_follows_from_rates(ssot, J):
    num = den = 0.0
    for M in ['Nllb', 'NllbBig']:
        for SP in ['SplitB', 'SplitC']:
            mean, prior, full = (raw(ssot, f'ZRRef{J}{M}{SP}{x}') for x in ['Mean', 'Prior', 'Full'])
            assert raw(ssot, f'ZRRef{J}{M}{SP}Recovered') == pytest.approx((prior - mean) / (full - mean), abs=1e-12)
            num += prior - mean; den += full - mean
    assert raw(ssot, f'ZRRef{J}RecPooled') == pytest.approx(num / den, abs=1e-12)
    rec = [raw(ssot, f'ZRRef{J}{M}{SP}Recovered') for M in ['Nllb', 'NllbBig'] for SP in ['SplitB', 'SplitC']]
    assert (raw(ssot, f'ZRRef{J}RecMin'), raw(ssot, f'ZRRef{J}RecMax')) == pytest.approx((min(rec), max(rec)), abs=1e-12)


def test_confirmatory_gain_range_is_min_max_of_the_four_cells(ssot):
    d = [raw(ssot, f'ZR{M}{SP}FullCtxPyDelta') for M in ['Nllb', 'NllbBig'] for SP in ['SplitB', 'SplitC']]
    assert (raw(ssot, 'ZRConfMin'), raw(ssot, 'ZRConfMax')) == pytest.approx((min(d), max(d)), abs=1e-12)


@pytest.mark.parametrize('M', ['Nllb', 'NllbBig'])
def test_selection_split_share_uses_the_matched_reference(ssot, M):
    mean, prior, full = raw(ssot, f'ZR{M}Mean'), raw(ssot, f'ZR{M}FullCtxPy'), raw(ssot, f'FS{M}MeanFiftyAll')
    assert raw(ssot, f'ZRRecoveredPy{M}') == pytest.approx((prior - mean) / (full - mean), abs=1e-12)


def test_reference_rates_reuse_the_split_runs(ssot):
    # the reference judge runs re-judge the same mean / prior outputs, so their rates must equal the split runs'
    for M in ['Nllb', 'NllbBig']:
        for SP in ['SplitB', 'SplitC']:
            assert raw(ssot, f'ZRRef{M}{SP}Mean') == pytest.approx(raw(ssot, f'ZR{M}{SP}Mean'), abs=1e-12)
            assert raw(ssot, f'ZRRef{M}{SP}Prior') == pytest.approx(raw(ssot, f'ZR{M}{SP}FullCtxPy'), abs=1e-12)
