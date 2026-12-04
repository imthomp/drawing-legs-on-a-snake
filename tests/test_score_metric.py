"""The release scorer's matching rules (release/score.py): what counts as recovering a name or a content word."""
import json
import sys

from release import score


def test_single_word_gloss_allows_inflection_case_insensitive():
    r = score.gloss_re('cat')
    assert r.search('Two cats sat') and r.search('The CAT')
    w = score.gloss_re('walk')
    assert all(w.search(x) for x in ['walks', 'walked', 'walking', 'WALK'])
    assert not r.search('concatenate') and not r.search('category')


def test_inflection_rule_is_suffix_only_no_spelling_changes():
    # documented limitation behind the paper's content-word numbers: no doubling (catted) and no y->i (carried)
    assert not score.gloss_re('cat').search('catted') and not score.gloss_re('carry').search('carried')


def test_multiword_gloss_matches_exactly_without_suffix():
    r = score.gloss_re('real estate')
    assert r.search('the real estate market')
    assert not r.search('real estates') and not r.search('surreal estate')


def test_regex_metacharacters_in_gloss_are_literal():
    assert score.gloss_re('a.b').search('x a.b y') and not score.gloss_re('a.b').search('axb')


def _run(tmp_path, monkeypatch, rows, hyps, capsys):
    bench = tmp_path / 'bench.jsonl'; out = tmp_path / 'out.jsonl'
    bench.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    out.write_text('\n'.join(json.dumps({'id': i, 'hyp': h}) for i, h in hyps.items()) + '\n', encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['score.py', str(out), '--bench', str(bench)])
    score.main()
    return {ln.split()[0]: ln for ln in capsys.readouterr().out.splitlines()}


def test_names_are_exact_case_sensitive_words_and_split_by_seen(tmp_path, monkeypatch, capsys):
    rows = [{'id': 0, 'name_targets': [{'word': 'Peng', 'in_training_pairs': True}], 'content_targets': []},
            {'id': 1, 'name_targets': [{'word': 'Gan', 'in_training_pairs': False}], 'content_targets': []}]
    res = _run(tmp_path, monkeypatch, rows, {0: 'Director Da Peng spoke.', 1: 'the gang left'}, capsys)
    assert '1 /     2' in res['names'] and '1 /     1' in res['names_seen'] and '0 /     1' in res['names_unseen']


def test_content_word_counts_if_any_gloss_matches(tmp_path, monkeypatch, capsys):
    rows = [{'id': 0, 'name_targets': [], 'content_targets': [{'glosses': ['carry', 'bear'], 'in_training_pairs': True}]}]
    res = _run(tmp_path, monkeypatch, rows, {0: 'they bear it'}, capsys)
    assert '1 /     1' in res['content']


def test_rows_without_output_are_skipped_not_counted_wrong(tmp_path, monkeypatch, capsys):
    rows = [{'id': 0, 'name_targets': [{'word': 'Peng', 'in_training_pairs': True}], 'content_targets': []},
            {'id': 1, 'name_targets': [{'word': 'Gan', 'in_training_pairs': True}], 'content_targets': []}]
    res = _run(tmp_path, monkeypatch, rows, {0: 'Peng'}, capsys)
    assert '1 /     1' in res['names']
