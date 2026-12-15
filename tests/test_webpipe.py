import numpy as np
from scipy.sparse import csr_matrix

from recsys import webpipe as wp
from recsys.coldstart import fold_in as batch_fold_in


def make(n=60, f=8, d=6, g=4, seed=0) -> wp.WebData:
    r = np.random.default_rng(seed)
    V = r.normal(size=(n, f)).astype(np.float32).astype(np.float64)
    z = r.normal(size=(n, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    S = csr_matrix(np.round(np.abs(r.normal(size=(n, n))) * (r.random((n, n)) < 0.1), 3))
    return wp.WebData(V=V, YtY=V.T @ V, alpha=10.0, reg=0.05, S=S, z=z,
                      G=(r.random((n, g)) < 0.4).astype(np.float64), genres=list("abcd"),
                      year=r.integers(1950, 2020, n).astype(float), lc=np.round(r.random(n) * 9, 2),
                      mr=np.round(3 + r.random(n), 1), tags=np.abs(r.normal(size=(n, 5))) * (r.random((n, 5)) < 0.5),
                      tag_names=list("tuvwx"))


def test_fold_in_matches_batch_version():
    W = make()
    picks = np.array([3, 17, 40])
    a = wp.fold_in(W, picks)
    b = batch_fold_in(W.V.astype(np.float32), picks[None], W.alpha, W.reg)[0]
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_candidates_exclude_picks_and_are_deterministic():
    W = make()
    picks = np.array([1, 2, 3])
    c1, c2 = wp.candidates(W, picks), wp.candidates(W, picks)
    assert not set(c1["cand"]) & set(picks)
    assert (c1["cand"] == c2["cand"]).all() and len(c1["cand"]) <= wp.MAX_TOTAL
    X = wp.features(W, picks, c1)
    assert X.shape == (len(c1["cand"]), len(wp.feature_names(W.genres))) and np.isfinite(X).all()


def test_mmr_first_pick_is_top_and_no_repeats():
    W = make()
    pool = np.arange(20)
    out = wp.mmr_one(pool, np.linspace(1, 0, 20), W.z, 0.7, 10)
    assert out[0] == 0 and len(set(out)) == 10
