"""The low-resource-target analysis bootstraps corpus chrF++ by summing per-sentence statistics
(src/lowres_targets.py). That is only valid if summed sentence statistics reproduce sacrebleu's corpus score."""
import numpy as np
import pytest

sacrebleu = pytest.importorskip('sacrebleu')


def test_summed_sentence_statistics_equal_corpus_chrf():
    from sacrebleu.metrics import CHRF
    chrf = CHRF(word_order=2)
    hyps = ['the cat sat on the mat', 'a dog barked', 'Peng visited Jiangxi', '']
    refs = ['the cat sat on a mat', 'the dog barked loudly', 'Da Peng visited south Jiangxi', 'something']
    st = np.array([chrf._extract_corpus_statistics([h], [[r]])[0] for h, r in zip(hyps, refs)])
    assert chrf._compute_score_from_stats(list(st.sum(0))).score == pytest.approx(chrf.corpus_score(hyps, [refs]).score, abs=1e-9)
