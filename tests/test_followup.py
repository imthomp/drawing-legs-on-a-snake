"""Follow-up experiments a-d (notes/prereg_followup_experiments.md): prompts, data builders, analysis helpers."""
import json
from pathlib import Path

import pytest

import teacher_train_data as T
from cluster_sensitivity import components
from llm_generate import todo_prompts
from llm_newtok import placeholder, replace, unreplace
from llm_newtok_analyze import writing_metrics
from llm_teacher_data import PROMPT, make_prompt

ROOT = Path(__file__).resolve().parent.parent
CED = {'鹏': ['roc (mythical bird)']}


def test_defsent_prompt_keeps_the_dictionary_input_and_asks_for_definitions():
    usage, defsent = make_prompt('鹏', 20, False, CED, 'péng'), make_prompt('鹏', 20, False, CED, 'péng', 'defsent')
    head = PROMPT.split('\n\n')[0].format(ch='鹏', py='péng', gloss='roc (mythical bird)')
    assert usage.startswith(head) and defsent.startswith(head)  # same character, pinyin and entry
    assert 'define' in defsent and 'Do not write example sentences' in defsent and 'define' not in usage


def test_old_no_dict_flag_still_selects_the_nodict_prompt():
    p = make_prompt('鹏', 20, True, CED, 'péng')
    assert 'Dictionary entry' not in p and 'Pinyin' not in p and p == make_prompt('鹏', 20, False, CED, 'péng', 'nodict')


def test_teacher_train_data_start_takes_ranks_eleven_to_twenty(tmp_path, monkeypatch):
    data = tmp_path / 'data'; data.mkdir()
    (data / 'zs_heldout_chars_m_s9.json').write_text(json.dumps({'heldout_chars': ['鹏']}))
    (data / 'unk_train_pairs_k50_zs_m_s9.jsonl').write_text(json.dumps({'zh': '你好', 'en': 'hi'}) + '\n')
    (data / 'p.jsonl').write_text(''.join(json.dumps({'char': '鹏', 'rank': r, 'zh': f'鹏{r}', 'en': str(r)}) + '\n' for r in range(25)))
    monkeypatch.setattr(T, 'ROOT', tmp_path)
    out = T.build('m', '_s9', 10, 'p.jsonl', 'late', 10)
    rows = [json.loads(line) for line in open(out, encoding='utf-8')]
    assert rows[0] == {'zh': '你好', 'en': 'hi'} and [r['en'] for r in rows[1:]] == [str(r) for r in range(10, 20)]
    first = [json.loads(line) for line in open(T.build('m', '_s9', 10, 'p.jsonl', 'early'), encoding='utf-8')]
    assert [r['en'] for r in first[1:]] == [str(r) for r in range(10)]


def test_generate_resumes_by_skipping_answered_characters(tmp_path):
    p, r = tmp_path / 'p.jsonl', tmp_path / 'r.jsonl'
    p.write_text(''.join(json.dumps({'char': c, 'prompt': c}) + '\n' for c in '甲乙丙'))
    assert [x['char'] for x in todo_prompts(p, r)] == list('甲乙丙')
    r.write_text(json.dumps({'char': '乙', 'raw': '[]'}) + '\n')
    assert [x['char'] for x in todo_prompts(p, r)] == ['甲', '丙']


def test_placeholders_round_trip_and_touch_only_heldout_characters():
    H = {'赣', '鹏'}
    z = '赣南的鹏和人'
    r = replace(z, H)
    assert placeholder('赣') in r and '赣' not in r and '人' in r and unreplace(r, H) == z


def test_components_merge_characters_that_share_a_sentence():
    labels = components([['a'], ['a', 'b'], ['c'], ['b', 'd'], [], ['e']])
    assert labels[0] == labels[1] == labels[3] and len({labels[0], labels[2], labels[5]}) == 3 and labels[4] == '?'


def test_writing_metrics_clip_counts_and_separate_own_token_emissions():
    H = {'赣'}
    w = {'ref_zh': ['赣赣南', '江西'], 'predictions': ['赣南赣赣', '赣西'],
         'new_token_emissions': [['赣', '赣', '赣'], []]}  # second sentence: written through the model's own tokens
    m = writing_metrics(w, H)
    assert m['recall'] == 1.0 and m['precision'] == pytest.approx(2 / 3) and m['emissions'] == 3 and m['own_token_emissions'] == 1


def test_row_training_hook_is_registered_after_requires_grad():
    torch = pytest.importorskip('torch')
    from llm_newtok import enable_row_training
    W = torch.zeros(4, 2)  # frozen, as after model.requires_grad_(False)
    mask = torch.tensor([[0.], [0.], [1.], [1.]])
    hooks = enable_row_training([W], mask)  # regression: registering first raised on the frozen tensor
    (W * torch.arange(8.).view(4, 2)).sum().backward()
    assert W.grad[:2].abs().sum() == 0 and W.grad[2:].abs().sum() > 0
    for h in hooks:
        h.remove()


def test_followup_submit_script_never_uses_standby_and_names_jobs_dl():
    s = (ROOT / 'scripts' / 'slurm' / 'submit_followup.sh').read_text()
    assert 'refusing standby' in s and '--prefer safe' in s
    for line in s.splitlines():
        if ' -J ' in line:
            assert ' -J DL_' in line


def test_judge_splits_only_oversized_batches():
    pytest.importorskip('torch')
    from llm_word_judge import MAX_BATCH_TOKENS, sub_batch
    assert sub_batch(16, 845) == 16  # largest NLLB batch seen (13,520 tokens): unchanged, so old verdicts reproduce
    assert sub_batch(16, 3000) == MAX_BATCH_TOKENS // 3000  # regression: long LLM outputs ran out of GPU memory
    assert sub_batch(16, 40000) == 1


def test_pinyin_naming_matches_whole_words_only():
    from pinyin_naming import names_by_pinyin
    assert names_by_pinyin('Ying is a container.', 'ying') and not names_by_pinyin('Flying is fun.', 'ying')


def test_defsent_np_prompt_forbids_pinyin_and_filter_drops_romanized_english():
    from llm_teacher_data import ENGLISH_READINGS, filter_pairs
    p = make_prompt('鹏', 20, False, CED, 'péng', 'defsent_np')
    assert 'Never write the pinyin' in p and p.startswith(make_prompt('鹏', 20, False, CED, 'péng', 'defsent').split('Give a faithful')[0])
    kept, drops = filter_pairs('鹏', [('鹏是一种大鸟。', 'Peng is a large bird.'), ('鹏是传说中的大鸟。', 'The roc is a legendary bird.')], set(), {'peng'})
    assert kept == [('鹏是传说中的大鸟。', 'The roc is a legendary bird.')] and drops['pinyin'] == 1
    assert {'he', 'she', 'an'} <= ENGLISH_READINGS
    _, d = filter_pairs('鹏', [('鹏', 'x')], set())
    assert 'pinyin' not in d  # other modes unchanged


class _Tok:
    """Character-level stand-in tokenizer: one id per character."""
    eos_token = '$'

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [ord(c) for c in text]}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return '<sys>' + msgs[0]['content'] + '<asst>'


def test_newtok_examples_never_cut_the_prompt_and_drop_overlong_pairs():
    import llm_newtok as L
    tok = _Tok()
    long_zh = '赣' + '字' * (L.MAX_SIDE + 5)
    ex, dropped = L.examples(tok, [('赣南', 'Gannan'), (long_zh, 'x')], {'赣'})
    assert dropped == 1 and len(ex) == 2  # regression: 35% of real50 prompts lost their template and instruction
    for p, _ in ex:
        assert ''.join(map(chr, p)).startswith('<sys>Translate')


def test_writing_trained_scores_and_break_rule():
    from writing_trained import breaks, scores
    rec, pre, em = scores(['赣赣赣', '江'], ['赣南', '江'], {'赣'})
    assert rec == 1.0 and pre == pytest.approx(1 / 3) and em == 3
    assert scores(['南'], ['赣南'], {'赣'})[1] is None
    assert breaks(0.05, 0) and breaks(None, 1.5) and not breaks(None, 0.5) and not breaks(0.8, 0.2)


def test_joint_resamples_share_one_character_draw_across_cells():
    np = pytest.importorskip('numpy')
    from recovered_ci import joint_resamples
    ok = {'s': np.array([1., 0., 1., 0.])}
    cl = ['a', 'a', 'b', 'b']
    r1, r2 = joint_resamples([(ok, cl), (ok, cl)], ['s'], 200, np.random.default_rng(0))
    assert np.allclose(r1['s'], r2['s'])  # identical cells get identical resamples under one shared draw
    assert abs(np.nanmean(r1['s']) - 0.5) < 0.05


def test_multi_character_count_uses_distinct_characters():
    np = pytest.importorskip('numpy')
    from cluster_sensitivity import split_components
    ok = {'mean': np.zeros(3)}
    _, comp, sizes = split_components({'c1': (ok, ['a', 'a', 'c'], [['a', 'a'], ['a', 'b'], ['c']]), 'c2': (ok, ['b', 'c', 'c'], [['b'], ['c'], ['c']])})
    assert sizes['c1']['multi'] == 1  # regression: a repeated character was counted as two (24% vs 16%)
    assert comp[0][1][0] == comp[1][1][0]  # 'a' and 'b' joined across cells


def test_newtok_micro_batches_split_only_oversized_batches_and_keep_every_example():
    from llm_newtok import micro_batches
    short = [([1] * 10, [2] * 10)] * 16
    assert micro_batches(short, 3072) == [short]  # 16 x 20 tokens fits: one pass, as in the 1.5B runs
    long = [([1] * 300, [2] * 300)] * 16  # regression: 7B / 8B ran out of memory on long real50 batches
    mbs = micro_batches(long, 3072)
    assert sum(mbs, []) == long and all(len(m) * 600 <= 3072 for m in mbs)


def test_sparsemax_projects_onto_the_simplex_and_focus_weights_pick_nearest_anchors():
    np = pytest.importorskip('numpy')
    from focus_prior import focus_weights, sparsemax
    p = sparsemax(np.array([0.9, 0.85, 0.1, -0.3]))
    assert abs(p.sum() - 1) < 1e-9 and (p >= 0).all() and p[2] == p[3] == 0 and p[0] > p[1]
    assert np.allclose(sparsemax(np.array([5.0, 0.0])), [1, 0])
    aux = {'a': np.array([1., 0.]), 'b': np.array([0., 1.]), 'x': np.array([1., 0.05]), 'y': None}
    aux.pop('y')
    W = focus_weights(aux, ['a', 'b'], ['x', 'y'])
    assert 'y' not in W and W['x'][1][list(W['x'][0]).index(0)] > 0.9  # x sits on anchor a; y has no vector (mean row)


def test_focus_readings_need_both_judges_and_ci_above_zero():
    from focus_analysis import readings
    J = {'qwen': {'point': {'focus_bert': .3, 'synth10_mean-focus_bert': .4}, 'ci': {'focus_bert': [.1, .5], 'synth10_mean-focus_bert': [.2, .6]}},
         'gemma': {'point': {'focus_bert': .2, 'synth10_mean-focus_bert': .3}, 'ci': {'focus_bert': [-.01, .4], 'synth10_mean-focus_bert': [.1, .5]}}}
    assert readings(J) == {'focus_helps': False, 'usage_beats_focus': True}


def test_chuvash_strip_parse_and_first_k():
    from chuvash_fix import BASE, FORMS, first_k, parse_pairs, strip
    assert strip('Ӑнлантарӑр ҫӗршыв') == 'Анлантарар ҫершыв' and set(BASE) == set(FORMS)
    assert parse_pairs('```json\n[{"chv": "Вӑл", "en": "He"}, {"chv": ""}]\n```') == [('Вӑл', 'He')]
    assert parse_pairs('no json here') == [] and parse_pairs('[{"chv": "x",]') == []
    pairs = [{'chv': s} for s in ['а', 'ӑ1', 'ӗ', 'ӑ2', 'ӑ3']]
    assert [p['chv'] for p in first_k(pairs, 'ӑ', 2)] == ['ӑ1', 'ӑ2']


def test_chuvash_submit_script_never_uses_standby_and_names_jobs_dl():
    s = (ROOT / 'scripts' / 'slurm' / 'submit_chuvash.sh').read_text()
    assert 'refusing standby' in s and '--prefer safe' in s
    for line in s.splitlines():
        if ' -J ' in line:
            assert ' -J DL_' in line


def test_chuvash_bootstrap_scores_match_corpus_chrf_and_readings_need_both_models():
    np = pytest.importorskip('numpy')
    from sacrebleu.metrics import CHRF
    from chuvash_analysis import boot_scores, readings
    c = CHRF(word_order=2); h, r = ['the cat sat', 'a dog', 'hi'], ['the cat sat down', 'the dog', 'hello']
    st = np.array(c._extract_corpus_statistics(h, [r]))
    assert abs(boot_scores(st, np.array([[0, 1, 2]]), c)[0] - c.corpus_score(h, [r]).score) < 1e-9
    d = lambda p, lo: {'point': p, 'ci': [lo, p + 1]}
    res = {'a': {'diff': {'parts-mean': d(1, .1), 'usage10_mean-mean': d(2, .5)}, 'chrf': {'usage10_parts': 5, 'parts': 4, 'usage10_mean': 3}},
           'b': {'diff': {'parts-mean': d(1, -.1), 'usage10_mean-mean': d(2, .5)}, 'chrf': {'usage10_parts': 5, 'parts': 4, 'usage10_mean': 3}}}
    assert readings(res) == {'parts_help': False, 'usage_helps': True, 'combine': True}


def test_calibration_bias_maximizes_f1_and_prefers_zero_on_ties():
    from llm_newtok_calib import GRID, fit_bias
    assert GRID[0] == 0.0 and GRID[-1] == -20.0 and len(GRID) == 81
    # two correct new-token positions (margins +5, +1) and two wrong emissions (margins +3, +2)
    m, o, correct = [5, 1, 3, 2], [0, 0, 0, 0], [True, True, False, False]
    b, curve = fit_bias(m, o, correct, n_ref=2)
    assert curve[0.0][:3] == (2, 2, 0)
    assert b == max(k for k, v in curve.items() if v[3] == max(x[3] for x in curve.values()))
    assert curve[b][3] >= curve[0.0][3]
    # nothing emitted at any bias -> F1 0 everywhere -> bias 0
    b0, _ = fit_bias([0.0], [1.0], [False], n_ref=1)
    assert b0 == 0.0


def test_calibration_bias_drops_overproduced_tokens():
    from llm_newtok_calib import fit_bias
    # one true occurrence with margin +8, many false emissions with margins up to +4: the best bias removes them all
    m = [8] + [4, 3, 2, 1]; o = [0] * 5; correct = [True] + [False] * 4
    b, curve = fit_bias(m, o, correct, n_ref=1)
    assert curve[b][:3] == (1, 0, 0) and b == -4.0


def test_calibration_readings_thresholds():
    from llm_newtok_calib_analyze import f1, readings
    assert f1({'precision': None, 'recall': 0.0}) == 0.0 and abs(f1({'precision': 0.5, 'recall': 0.5}) - 0.5) < 1e-12
    cell = lambda brk, fs, fd: {'synth10_cal': {'breaks': brk, 'f1': fs}, 'def10_cal': {'f1': fd}}
    W = {f'c{k}': cell(k == 0, 0.3, 0.1) for k in range(6)}
    R = {'qwen': {'synth10_cal-synth10_raw': {'ci': [-0.029, 0.01]}}, 'gemma': {'synth10_cal-synth10_raw': {'ci': [-0.01, 0.02]}}}
    assert readings(W, R) == {'fixes_writing': True, 'usage_written_best': True, 'keeps_reading': True}
    W['c1']['synth10_cal']['breaks'] = True; W['c2']['synth10_cal']['f1'] = 0.0; W['c3']['synth10_cal']['f1'] = 0.0
    R['gemma']['synth10_cal-synth10_raw']['ci'][0] = -0.031
    assert readings(W, R) == {'fixes_writing': False, 'usage_written_best': False, 'keeps_reading': False}


def test_mono_calib_split_filter_and_select():
    from mono_calib_data import keep, select, sentences
    assert sentences('他来了。你好吗？\n标题\n好！') == ['他来了。', '你好吗？', '标题', '好！']
    ident = lambda s: s
    test_grams = {'一二三四五六七八'}
    assert keep('这是一个足够长的普通简体中文句子。', ident, test_grams)
    assert not keep('太短了。', ident, test_grams)                                    # under 15 characters
    assert not keep('这是一个足够长的普通简体中文句子。', lambda s: s + 'x', test_grams)  # not already Simplified
    assert not keep('他说一二三四五六七八然后离开了这里。', ident, test_grams)          # shares an 8-character substring
    assert not keep('abc def ghi jkl mno pqr 中文', ident, test_grams)                 # under half CJK
    rows = select(['甲乙', '甲丙', '乙丙', '甲甲', '乙'], {'甲', '乙'}, per_char=2)
    # a sentence goes to its first still-needed character in code-point order (乙 U+4E59 < 甲 U+7532), once
    assert rows == [{'char': '乙', 'zh': '甲乙'}, {'char': '乙', 'zh': '乙丙'}, {'char': '甲', 'zh': '甲丙'}, {'char': '甲', 'zh': '甲甲'}]


def test_monocal_f1_counts_and_choice():
    from llm_newtok import placeholder
    from llm_newtok_monocal import GRID, choose, f1_counts
    H = {'甲'}
    p = placeholder('甲')
    # reference has 甲 twice; output emits it three times -> tp 2 (clipped), fp 1, fn 0
    assert f1_counts(['甲乙甲'], [p + p + p], H)[:3] == (2, 1, 0)
    assert f1_counts(['乙'], ['乙'], H) == (0, 0, 0, 0.0)
    assert GRID[0] == 0.0 and all(b <= 0 for b in GRID)
    assert choose({0.0: (1, 3, 0, 0.4), -2.0: (1, 0, 0, 1.0), -4.0: (1, 0, 0, 1.0)}) == -2.0
    assert choose({0.0: (0, 0, 1, 0.0), -1.0: (0, 0, 1, 0.0)}) == 0.0


def test_monocal_readings_thresholds():
    from llm_newtok_monocal_analyze import readings
    cell = lambda brk, fs, fd: {'synth10_mono': {'breaks': brk, 'f1': fs}, 'def10_mono': {'f1': fd}}
    W = {f'c{k}': cell(k == 0, 0.3, 0.1) for k in range(6)}
    R = {j: {'synth10_mono-synth10_raw': {'ci': [-0.02, 0.01]}} for j in ['qwen', 'gemma']}
    assert readings(W, R) == {'fixes_writing': True, 'usage_written_best': True, 'keeps_reading': True}
    W['c1']['synth10_mono']['breaks'] = True; R['qwen']['synth10_mono-synth10_raw']['ci'][0] = -0.05
    assert readings(W, R) == {'fixes_writing': False, 'usage_written_best': True, 'keeps_reading': False}


def test_set_rows_moves_saved_rows_to_the_matrix_device_and_dtype():
    torch = pytest.importorskip('torch')
    from llm_newtok import NewTok
    seen = {}

    class Rows:  # stands in for rows loaded from disk (CPU); records how set_rows converts them
        def to(self, *args, **kw):
            seen.update(kw, args=args)
            return torch.ones(2, 3, dtype=torch.float64)
    X = NewTok.__new__(NewTok)  # no model load: only the matrices and ids set_rows needs
    X.mats, X.new_ids = [torch.zeros(5, 3, dtype=torch.float64)], torch.tensor([3, 4])
    NewTok.set_rows(X, [Rows()])
    assert seen.get('device') == X.mats[0].device and seen.get('dtype') == torch.float64
    assert X.mats[0][3:].eq(1).all()


# --- h / i (notes/prereg_recipe_baseline.md) ---
def test_rewrite_prompt_names_only_present_heldout_chars_in_order():
    import rewrite_baseline as RB
    p = RB.prompt('甲乙丙', ['丁', '丙', '甲'])
    assert 'cannot read these characters: 丙、甲.' in p and p.endswith('Sentence: 甲乙丙')


def test_rewrite_clean_fallbacks():
    import rewrite_baseline as RB
    assert RB.clean('“新句子”\n解释', '原句', ['甲']) == ('新句子', False)
    assert RB.clean('Sentence: 新句子', '原句', ['甲']) == ('新句子', False)
    assert RB.clean('', '原甲句', ['甲']) == ('原甲句', True)
    assert RB.clean(None, '原甲句', ['甲']) == ('原甲句', True)
    assert RB.clean('还有甲', '原甲句', ['甲']) == ('原甲句', True)


def test_recipe_pooled_share_and_contrast():
    import numpy as np

    import recipe_analyze as RA
    ok = {'mean': np.array([0, 0, 0, 0.]), 'full50': np.array([1, 1, 0, 0.]), 'gm_full_ctx_py': np.array([1, 0, 0, 0.]),
          'synth10_prior': np.array([1, 1, 0, 0.]), 'rewrite': np.array([1, 0, 0, 0.])}
    r = RA.pooled([(ok, ['a', 'b', 'c', 'd'])], np.random.default_rng(0))
    assert r['share_synth10_prior']['point'] == 1.0 and r['share_rewrite']['point'] == 0.5
    assert abs(r['synth10_prior-rewrite']['point'] - 0.25) < 1e-12


def test_recipe_readings():
    import recipe_analyze as RA
    W = {c: {'synth10_prior': {'breaks': False}} for c in 'abcd'}
    R = {'qwen': {'synth10_prior-rewrite': {'ci': [0.01, 0.1]}}, 'gemma': {'synth10_prior-rewrite': {'ci': [-0.01, 0.1]}}}
    r = RA.readings(W, R)
    assert r['h1_recipe_safe_to_generate'] and not r['i1_recipe_beats_rewrite'] and not r['i2_rewrite_beats_recipe']
    W['a']['synth10_prior']['breaks'] = True
    R['gemma']['synth10_prior-rewrite']['ci'] = [0.02, 0.1]
    r = RA.readings(W, R)
    assert not r['h1_recipe_safe_to_generate'] and r['i1_recipe_beats_rewrite']


def test_run_tag_seed_default_unchanged_and_untagged():
    import pytest
    pytest.importorskip('torch')  # CI has no torch
    import train_unk_embeddings as T
    assert T.run_tag('mean_cjk', False, None, 0, '_few50') == 'mean_cjk_few50'
    assert T.run_tag('mean_cjk', False, None, 2, '_few50') == 'mean_cjk_s2_few50'  # old behaviour kept
    assert T.run_tag('mean_cjk', False, None, 2, '_few50', untagged_seed=True) == 'mean_cjk_few50'
    assert T.run_tag('unk', True, 'all', 1) == 'lora_selrad_s1'


def test_seeds_pooled_share_and_seed_aware_shapes():
    import numpy as np

    import seeds_analyze as SA
    sys_ = ['mean', 'gm_full_ctx_py', 'full50', 'synth10_prior', 'synth20_prior']
    ok = {'mean': np.zeros(4), 'full50': np.ones(4), 'gm_full_ctx_py': np.array([1, 0, 0, 0.]),
          'synth10_prior': np.array([1, 1, 1, 0.]), 'synth20_prior': np.array([1, 1, 0, 0.])}
    cells = [{'ok': [ok, ok, ok], 'clusters': ['a', 'b', 'c', 'd']}]
    s = SA.summarize(cells, sys_, ['synth10_prior', 'synth20_prior'], [('synth10_prior', 'synth20_prior')], np.random.default_rng(0))
    assert s['share_synth10_prior']['point'] == 0.75 and abs(s['synth10_prior-synth20_prior']['point'] - 0.25) < 1e-12
    rs = SA.seed_aware(cells, sys_, np.random.default_rng(1), n=50)
    assert rs[0]['mean'].shape == (50,) and np.all(rs[0]['full50'] == 1)


def test_seeds_readings_thresholds():
    import seeds_analyze as SA
    def j(share, lo10_20, lo_prior, lo_def):
        return {'confirmation': {'share_synth10_prior': {'point': share}, 'synth10_prior-synth20_prior': {'ci': [lo10_20, 1]},
                                 'synth10_prior-gm_full_ctx_py': {'ci': [lo_prior, 1]}},
                'pilot': {'synth10_mean-def10_mean': {'ci': [lo_def, 1]}}}
    r = SA.readings({'qwen': j(0.77, 0.01, 0.01, 0.1), 'gemma': j(0.86, -0.01, 0.02, 0.1)})
    assert r == {'s1_three_quarters': False, 's2_ten_beats_twenty': False, 's3_usage_beats_definitions': True, 's4_usage_beats_prior': True}
