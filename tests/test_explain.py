import numpy as np

from recsys.explain import explain
from recsys.rerank import mmr


def test_explain_picks_most_similar_history_item():
    F = np.array([[1, 0], [0.9, 0.1], [0, 1], [1, 0.05]], np.float32)
    T = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1], [1, 0.5, 0]], np.float32)
    e = explain(np.array([1, 2]), 3, F, T, ["a", "b", "c"])
    assert e["because"] == 1
    assert e["tags"][0] == "a" and "c" not in e["tags"]
    assert explain(np.array([1, 2]), 3, F, T, ["a", "b", "c"]) == e


def test_mmr_lambda_one_is_relevance_order_and_diversifies():
    z = np.array([[1, 0], [1, 0], [0, 1], [0.7, 0.7]], np.float32)
    pool, sc = np.array([[0, 1, 2, 3]]), np.array([[1.0, 0.9, 0.5, 0.2]], np.float32)
    assert mmr(pool, sc, z, 1.0, 3).tolist() == [[0, 1, 2]]
    assert mmr(pool, sc, z, 0.5, 2).tolist()[0][1] != 1  # near-duplicate of item 0 is skipped


def test_fold_in_matches_implicit_recalculate_user():
    from scipy.sparse import csr_matrix

    from recsys.als import ALS
    from recsys.coldstart import fold_in

    rng = np.random.default_rng(0)
    X = csr_matrix((rng.random((60, 40)) < 0.2).astype(np.float32))
    m = ALS(factors=8, regularization=0.05, iterations=5, alpha=10).fit(X)
    picks = np.array([[1, 5, 7, 20]])
    row = csr_matrix((np.ones(4, np.float32), (np.zeros(4, int), picks[0])), shape=(1, 40))
    ref = m.model.recalculate_user(0, row)
    np.testing.assert_allclose(fold_in(m.V, picks, 10, 0.05), ref[None], atol=1e-3)
