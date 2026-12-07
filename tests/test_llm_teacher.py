"""Parsing/filtering of LLM-written pairs and safety checks on their submission workflow."""
from pathlib import Path

from llm_teacher_data import filter_pairs, ngrams, parse_pairs

ROOT = Path(__file__).resolve().parent.parent


def test_parse_pairs_tolerates_fences_and_prose():
    text = 'Sure!\n```json\n[{"zh": "他很高兴。", "en": "He is happy."}, {"zh": "", "en": "x"}, {"en": "no zh"}]\n```'
    assert parse_pairs(text) == [('他很高兴。', 'He is happy.')]
    assert parse_pairs('no json here') == [] and parse_pairs('[not json') == []


def test_filter_requires_the_character_and_drops_duplicates():
    kept, drops = filter_pairs('鹏', [('大鹏展翅。', 'a'), ('大鹏展翅。', 'b'), ('没有那个字。', 'c')], set())
    assert kept == [('大鹏展翅。', 'a')] and drops == {'no_char': 1, 'leak': 0, 'dup': 1}


def test_leak_guard_drops_twelve_character_overlap_with_test_sentences():
    test = '国有企业和优势民营企业走进赣南革命老区。'
    leak = ngrams(test)
    copy = test[:14] + '。'  # shares a 12-character substring
    novel = '赣南的橙子很好吃，我们常常买。'
    kept, drops = filter_pairs('赣', [(copy, 'x'), (novel, 'y')], leak)
    assert kept == [(novel, 'y')] and drops['leak'] == 1


def test_submit_script_places_every_gpu_job_and_packages_once_before_judges():
    script = (ROOT / 'scripts' / 'slurm' / 'submit_llm_teacher.sh').read_text()
    # A100 required; only QOS-gated A100 partition/QOS pairs are allowed, chosen once by Slurm's start estimate
    assert '--gres=gpu:a100:1' in script and 'byurc' not in script and '--test-only' in script
    assert '"--partition=dw,dwmatrix --qos=matrix" "--partition=cs --qos=cs"' in script
    assert 'GEN=$(submit_gpu ' in script and 'INIT=$(submit_gpu ' in script and 'J=$(submit_gpu ' in script
    assert 'submit_gpu 100G 0:40:00 --dependency=afterok:$PK_JOB' in script
    assert 'PK_JOB=$(sbatch ' in script and script.index('PK_JOB=$(sbatch ') < script.index('for jm in ')
    assert '$PK_CMD && JUDGE_MODEL=' not in script
    assert '-J snake_' not in script and '-J DL_' in script  # project job-name prefix


def test_no_dict_prompt_omits_pinyin_and_entry():
    from llm_teacher_data import make_prompt
    full = make_prompt('鹏', 5, False, {'鹏': ['roc (bird)']}, 'péng')
    bare = make_prompt('鹏', 5, True, {'鹏': ['roc (bird)']}, 'péng')
    assert 'roc (bird)' in full and 'péng' in full
    assert 'roc' not in bare and 'péng' not in bare and '鹏' in bare


def test_definition_pairs_cycle_senses_and_skip_missing():
    from definition_pairs import definition_pairs
    p = definition_pairs('鹏', ['roc', 'a large bird'], 3)
    assert [(x['zh'], x['en'], x['rank']) for x in p] == [('鹏', 'roc', 0), ('鹏', 'a large bird', 1), ('鹏', 'roc', 2)]
    assert definition_pairs('㤿', [], 10) == []
