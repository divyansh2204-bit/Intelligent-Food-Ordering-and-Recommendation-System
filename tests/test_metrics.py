import numpy as np
import pytest

from foodrec.metrics import (bootstrap_ci, candidate_recall, hit_rate_at_k, mrr_at_k, ndcg_at_k, paired_bootstrap_diff,
                             per_user_metrics, precision_at_k, recall_at_k)


def test_basic_metrics():
    recs, rel = ["a", "b", "c", "d"], {"b", "d", "z"}
    assert precision_at_k(recs, rel, 2) == 0.5
    assert recall_at_k(recs, rel, 4) == pytest.approx(2 / 3)
    assert mrr_at_k(recs, rel, 4) == 0.5
    assert mrr_at_k(recs, rel, 1) == 0.0
    assert hit_rate_at_k(recs, rel, 1) == 0.0 and hit_rate_at_k(recs, rel, 2) == 1.0
    expected = (1 / np.log2(3) + 1 / np.log2(5)) / (1 + 1 / np.log2(3) + 1 / np.log2(4))
    assert ndcg_at_k(recs, rel, 4) == pytest.approx(expected)


def test_edge_cases():
    assert ndcg_at_k(["a"], {"a"}, 10) == 1.0
    assert np.isnan(recall_at_k(["a"], set(), 5))
    assert candidate_recall(["a", "b"], {"b", "c"}) == 0.5
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)
    m = per_user_metrics([["a"], ["x"]], [{"a"}, {"y"}], [1])
    assert m["recall@1"].tolist() == [1.0, 0.0]


def test_bootstrap():
    v = np.r_[np.ones(50), np.zeros(50), np.nan]
    mean, lo, hi = bootstrap_ci(v, 500, 0)
    assert mean == 0.5 and lo < 0.5 < hi
    d, lo, hi = paired_bootstrap_diff(np.ones(100), np.zeros(100), 200, 0)
    assert d == 1.0 and lo == 1.0
