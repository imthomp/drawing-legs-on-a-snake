"""The metric-encoder audit reuses the tested unk_audit helpers; check its encoder list stays well formed."""
from metric_encoder_audit import ENCODERS


def test_encoders_cover_the_metric_families():
    names = ' '.join(ENCODERS)
    assert 'COMET-22' in names and 'CometKiwi-22' in names and 'MetricX' in names
    assert all('/' in mid for mid in ENCODERS.values())
