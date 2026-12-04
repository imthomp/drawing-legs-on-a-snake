"""LaTeX source parsers (src/paper_text.py)."""
from pathlib import Path

from paper_text import cited_keys, read_macros

ROOT = Path(__file__).resolve().parent.parent


def test_cited_keys_handles_variants_options_and_order(tmp_path):
    f = tmp_path / 'a.tex'
    f.write_text('\\citep{a, b} \\citet[p.~3]{c} \\citealp{a} \\cite*{d} \\citeauthor{e}', encoding='utf-8')
    assert cited_keys([f]) == ['a', 'b', 'c', 'd', 'e']


def test_every_cited_key_is_in_the_bibliography():
    bib = (ROOT / 'latex' / 'custom.bib').read_text(encoding='utf-8')
    keys = cited_keys(sorted((ROOT / 'latex').glob('*.tex')))
    assert keys and [k for k in keys if '{' + k + ',' not in bib.replace(' ', '')] == []


def test_read_macros_keeps_braces_inside_the_display(tmp_path):
    f = tmp_path / 'm.tex'
    f.write_text('\\newcommand{\\XSig}{$^{*}$}\n% comment\n\\newcommand{\\YVal}{12.3\\%}\n', encoding='utf-8')
    assert read_macros(f) == {'XSig': '$^{*}$', 'YVal': '12.3\\%'}
