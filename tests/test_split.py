import numpy as np
import pandas as pd

from recsys.split import filter_positives, temporal_split


def _synthetic(n_users=30, n_items=40, per_user=25, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        items = rng.choice(n_items, per_user, replace=False)
        ts = np.sort(rng.integers(0, 10_000, per_user))
        rows += [(u, int(i), int(t)) for i, t in zip(items, ts, strict=True)]
    return pd.DataFrame(rows, columns=["userId", "movieId", "ts"])


def test_counts_and_disjoint_and_ordered():
    pos = temporal_split(_synthetic(), valid_n=5, test_n=5)
    for _, g in pos.groupby("userId"):
        tr, va, te = (g[g["split"] == k] for k in (0, 1, 2))
        assert len(va) == 5 and len(te) == 5
        assert not set(tr["movieId"]) & set(va["movieId"])
        assert not set(tr["movieId"]) & set(te["movieId"])
        assert not set(va["movieId"]) & set(te["movieId"])
        if len(tr):
            assert tr["ts"].max() < va["ts"].min()
        assert va["ts"].max() <= te["ts"].min()


def test_tied_train_positive_is_dropped():
    rows = [(0, i, 100 + i) for i in range(8)] + [(0, 8, 200), (0, 9, 200), (0, 10, 200)]
    pos = temporal_split(pd.DataFrame(rows, columns=["userId", "movieId", "ts"]), 2, 2)
    # valid = movies 7,8 (ts 107,200)? ranks from end: 10,9 test; 8,7 valid; rest train
    assert (pos[pos["split"] == 0]["ts"] < pos["t_valid"].iloc[0]).all()


def test_filter_is_stable():
    pos = filter_positives(_synthetic(), min_user=10, min_item=20)
    assert (pos.groupby("userId").size() >= 10).all()
    assert (pos.groupby("movieId").size() >= 20).all()
