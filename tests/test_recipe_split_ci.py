"""recipe_analyze.split_ci: names/other difference of synth10_prior minus rewrite, character-clustered bootstrap."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import recipe_analyze as ra  # noqa: E402


def _write(root, m, sp, rows):
    p = root / 'results' / f'llm_word_judge_items_zsrewrite{sp}_{m}.jsonl'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')


def test_split_ci_names_other(tmp_path, monkeypatch):
    monkeypatch.setattr(ra, 'ROOT', tmp_path)
    monkeypatch.setattr(ra, 'RCELLS', [('m', '_a')])
    rows = []
    # names: recipe wrong, rewrite right on every item -> -1; other: recipe right, rewrite wrong -> +1
    for i, (ch, names) in enumerate([('甲', True), ('乙', True), ('丙', False), ('丁', False), ('戊', False)]):
        src = f'x【{ch}】y'
        rows.append({'idx': i, 'src': src, 'name_only': names, 'system': 'synth10_prior', 'p_yes': 0.1 if names else 0.9})
        rows.append({'idx': i, 'src': src, 'name_only': names, 'system': 'rewrite', 'p_yes': 0.9 if names else 0.1})
        rows.append({'idx': i, 'src': src, 'name_only': names, 'system': 'mean', 'p_yes': 0.0})
    _write(tmp_path, 'm', '_a', rows)
    res = ra.split_ci('', n=200)
    assert res['names']['point'] == -1.0 and res['other']['point'] == 1.0
    assert res['names']['ci'][0] == res['names']['ci'][1] == -1.0
    assert res['other']['ci'][0] == res['other']['ci'][1] == 1.0
