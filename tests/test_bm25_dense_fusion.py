import numpy as np
import pytest

from hybrid_search.bm25 import BM25Index, top_k_from_scores
from hybrid_search.dense import DenseIndex
from hybrid_search.fusion import reciprocal_rank_fusion

DOCS = ["blue velvet sofa", "green linen sofa sofa sofa", "oak coffee table", "blue ceramic mug",
        "cast iron skillet for the kitchen"]


@pytest.fixture
def bm25():
    return BM25Index().fit(DOCS)


def test_bm25_ranks_exact_match_first(bm25):
    assert bm25.top_k("blue velvet", 1)[0][0] == 0


def test_bm25_unknown_term_scores_zero(bm25):
    assert np.all(bm25.score("zebra") == 0)


def test_bm25_idf_rarer_term_higher(bm25):
    assert bm25.idf["velvet"] > bm25.idf["blue"]


def test_bm25_tf_saturates(bm25):
    s = bm25.score("sofa")
    # doc 1 has tf=3 but is longer; score must grow sub-linearly vs tf=1 doc
    assert s[1] < 3 * s[0]


def test_bm25_weighted_query(bm25):
    full = bm25.score({"mug": 1.0})
    half = bm25.score({"mug": 0.5})
    assert np.allclose(half, full * 0.5)


def test_top_k_filters_zero_scores():
    assert top_k_from_scores(np.array([0.0, 2.0, 1.0]), 3) == [(1, 2.0), (2, 1.0)]


def test_dense_embeddings_normalised_and_typo_tolerant():
    idx = DenseIndex().fit(DOCS * 3)
    norms = np.linalg.norm(idx.matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    s = idx.score("velvat sofaa")
    assert int(np.argmax(s[:5])) == 0


def test_rrf_basic_order():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert fused[0][0] == 1
    assert {d for d, _ in fused} == {1, 2, 3, 4}


def test_rrf_score_formula():
    fused = dict(reciprocal_rank_fusion([[7], [7]], k=60))
    assert fused[7] == pytest.approx(2 / 61)


def test_rrf_weights_length_checked():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], weights=[1, 2])
