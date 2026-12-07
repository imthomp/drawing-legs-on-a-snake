"""The pre-registered pilot decision rule (src/pilot_decision.py)."""
from pilot_decision import decide, format_cell


def cell(mean, prior, full, s20p, s10p=None, s20m=None):
    return {'mean': mean, 'gm_full_ctx_py': prior, 'full50': full, 'synth20_prior': s20p,
            'synth10_prior': s10p if s10p is not None else s20p, 'synth20_mean': s20m if s20m is not None else s20p}


def rates(q, g):
    return {'qwen': {f'c{k}': c for k, c in enumerate(q)}, 'gemma': {f'c{k}': c for k, c in enumerate(g)}}


def test_go_needs_pooled_shares_and_beating_the_prior_everywhere():
    good = [cell(0.10, 0.14, 0.20, 0.19)] * 4  # 90% recovered, beats prior
    assert decide(rates(good, good))['verdict'] == 'GO'
    one_cell_below_prior = good[:3] + [cell(0.10, 0.195, 0.20, 0.19)]
    assert decide(rates(one_cell_below_prior, good))['verdict'] == 'PARTIAL'


def test_no_when_pooled_share_low_or_not_above_prior():
    low = [cell(0.10, 0.14, 0.20, 0.15)] * 4  # 50% recovered
    assert decide(rates(low, low))['verdict'] == 'NO'
    under_prior = [cell(0.10, 0.18, 0.20, 0.17)] * 4  # 70% but below the prior's 80%
    assert decide(rates(under_prior, under_prior))['verdict'] == 'NO'


def test_pooled_share_is_sum_of_gains_over_sum_of_full_gains():
    out = decide(rates([cell(0.0, 0.0, 0.10, 0.10), cell(0.0, 0.0, 0.30, 0.0)] * 2, [cell(0.0, 0.0, 0.1, 0.1)] * 4))
    assert abs(out['pooled']['qwen']['synth20_prior'] - 0.25) < 1e-12  # (0.1+0+0.1+0) / (0.1+0.3+0.1+0.3)


def test_format_cell_skips_variants_a_run_did_not_include():  # regression: confirmation run had no synth20_mean
    assert format_cell({'synth10_prior': 0.7712, 'gm_full_ctx_py': 0.5}) == {'synth10_prior': 0.77, 'gm_full_ctx_py': 0.5}
