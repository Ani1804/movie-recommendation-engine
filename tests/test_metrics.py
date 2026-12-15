import numpy as np
import pytest
from scipy.sparse import csr_matrix

from recsys import metrics as M


def truth(rows):
    n = len(rows)
    m = np.zeros((n, 6))
    for u, items in enumerate(rows):
        m[u, items] = 1
    return csr_matrix(m)


def test_hand_computed_case():
    # user0 relevant {1,4}; list [1,2,3,4] -> hits at ranks 1 and 4
    t, top = truth([[1, 4]]), np.array([[1, 2, 3, 4]])
    r = M.ranking_metrics(top, t, 4)
    assert r["recall"][0] == 1.0 and r["precision"][0] == 0.5 and r["hit"][0] == 1.0
    dcg = 1 + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3)
    assert r["ndcg"][0] == pytest.approx(dcg / idcg)
    assert r["map"][0] == pytest.approx((1 / 1 + 2 / 4) / 2)
    assert r["mrr"][0] == 1.0


def test_miss_and_mrr():
    t, top = truth([[5]]), np.array([[0, 1, 5]])
    r = M.ranking_metrics(top, t, 3)
    assert r["mrr"][0] == pytest.approx(1 / 3) and r["recall"][0] == 1.0
    assert M.ranking_metrics(np.array([[0, 1, 2]]), t, 3)["ndcg"][0] == 0


def test_recall_caps_at_k():
    t, top = truth([[0, 1, 2, 3]]), np.array([[0, 1]])
    assert M.ranking_metrics(top, t, 2)["ndcg"][0] == pytest.approx(1.0)


def test_coverage_diversity_novelty_bias():
    top = np.array([[0, 1], [1, 2]])
    assert M.coverage(top, 6) == 0.5
    v = np.eye(6, dtype=np.float32)
    assert M.intra_list_diversity(top, v).tolist() == [1.0, 1.0]
    same = np.ones((6, 2), np.float32) / np.sqrt(2)
    assert M.intra_list_diversity(top, same)[0] == pytest.approx(0.0, abs=1e-6)
    pop = np.array([100, 10, 1, 1, 1, 1], float)
    assert M.novelty(np.array([[2]]), pop) > M.novelty(np.array([[0]]), pop)
    assert M.popularity_bias(np.array([[0]]), pop) == 1.0
