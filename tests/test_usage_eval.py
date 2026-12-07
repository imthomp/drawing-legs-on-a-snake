"""Stratified weighting and the pre-registered analysis of the usage human evaluation."""
import math

from usage_eval import analyze, recovered, sample


def lab(mean, prior, defn, usage, full):
    return {'mean': mean, 'gm_full_ctx_py': prior, 'def10_mean': defn, 'synth10_mean': usage, 'full50': full}


def test_recovered_weights_each_stratum():
    labels = {'a': lab(0, 1, 0, 1, 1), 'b': lab(0, 0, 0, 1, 1)}
    # unweighted: prior 1/2, usage 1; with stratum b counted three times: prior 1/4
    r = recovered(labels, {'x': 1.0, 'y': 3.0}, {'a': 'x', 'b': 'y'}, None)
    assert math.isclose(r['gm_full_ctx_py'], 0.25) and math.isclose(r['synth10_mean'], 1.0)


def test_sample_respects_strata_and_reports_weights():
    items = {('c', i): {'judge': {'qwen': {'mean': 0, 'full50': int(i < 10)}, 'gemma': {'mean': 0, 'full50': 0}}} for i in range(40)}
    picked, w, sizes = sample(items, n_d=5, n_a=10, seed=1)
    assert sizes == {'D': 10, 'A': 30} and w == {'D': 2.0, 'A': 3.0} and len(picked) == 15


def test_analyze_detects_a_clear_usage_lead():
    labels, strata, chars = {}, {}, {}
    for i in range(60):
        labels[i] = lab(0, int(i % 2 == 0), 0, 1, 1)
        strata[i], chars[i] = 'D', f'c{i}'
    out = analyze(labels, {'D': 1.0}, strata, chars)
    assert math.isclose(out['shares']['synth10_mean'], 1.0) and out['usage_minus_definition']['ci'][0] > 0 and out['ordering_holds']
