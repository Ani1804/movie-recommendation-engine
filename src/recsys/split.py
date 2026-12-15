"""Phase 3: implicit-feedback filtering and the per-user temporal split.

Splits positives (rating >= threshold) per user by time: last `test_last_n` are test, the previous
`valid_last_n` are validation, the rest train. Train history excludes every interaction at or after
the user's first validation timestamp (negatives included), so no feature can see the label window.
"""
from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from recsys.config import Config, data_dir, load_config, report_dir
from recsys.io import setup_logging, write_json

log = logging.getLogger("split")


def filter_positives(pos: pd.DataFrame, min_user: int, min_item: int) -> pd.DataFrame:
    """Iteratively drop users/items with too few positives until stable."""
    while True:
        n = len(pos)
        pos = pos[pos.groupby("userId")["movieId"].transform("size") >= min_user]
        pos = pos[pos.groupby("movieId")["userId"].transform("size") >= min_item]
        if len(pos) == n:
            return pos


def temporal_split(pos: pd.DataFrame, valid_n: int, test_n: int) -> pd.DataFrame:
    """Return `pos` with `split` (0 train, 1 valid, 2 test, -1 dropped tie) and per-user cutoffs."""
    pos = pos.sort_values(["userId", "ts", "movieId"], kind="stable").reset_index(drop=True)
    rank_from_end = pos.groupby("userId").cumcount(ascending=False)
    pos["split"] = np.where(rank_from_end < test_n, 2, np.where(rank_from_end < test_n + valid_n, 1, 0))
    t_valid = pos[pos["split"] == 1].groupby("userId")["ts"].min().rename("t_valid")
    t_test = pos[pos["split"] == 2].groupby("userId")["ts"].min().rename("t_test")
    pos = pos.join(t_valid, on="userId").join(t_test, on="userId")
    # a train positive tied with (or after) the first validation timestamp would leak the window
    pos.loc[(pos["split"] == 0) & (pos["ts"] >= pos["t_valid"]), "split"] = -1
    return pos


def build_csr(df: pd.DataFrame, n_users: int, n_items: int):
    from scipy.sparse import csr_matrix

    return csr_matrix((np.ones(len(df), np.float32), (df["u"].to_numpy(), df["i"].to_numpy())),
                      shape=(n_users, n_items))


def run(cfg: Config) -> None:
    from scipy.sparse import save_npz

    out, proc = data_dir(cfg, "interim"), data_dir(cfg, "processed")
    d = cfg["data"]
    s = cfg["split"]
    con = duckdb.connect()
    ratings = con.execute(
        f"SELECT userId, movieId, rating, CAST(epoch(ts) AS BIGINT) ts "
        f"FROM '{out}/ratings.parquet'").df()
    pos = ratings[ratings["rating"] >= d["positive_threshold"]][["userId", "movieId", "ts"]]
    pos = filter_positives(pos, d["min_user_positives"], d["min_item_ratings"])
    users = np.sort(pos["userId"].unique())
    if cfg.dev and len(users) > cfg["dev_user_sample"]:
        users = np.sort(np.random.default_rng(cfg.seed).choice(users, cfg["dev_user_sample"], False))
        pos = filter_positives(pos[pos["userId"].isin(users)], d["min_user_positives"],
                               d["min_item_ratings"])
        users = np.sort(pos["userId"].unique())
    items = np.sort(pos["movieId"].unique())
    uidx = pd.Series(np.arange(len(users), dtype=np.int32), index=users)
    iidx = pd.Series(np.arange(len(items), dtype=np.int32), index=items)

    pos = temporal_split(pos, s["valid_last_n"], s["test_last_n"])
    cut = pos.groupby("userId")[["t_valid", "t_test"]].first()
    ratings = ratings[ratings["userId"].isin(users) & ratings["movieId"].isin(items)].copy()
    ratings = ratings.join(cut, on="userId")
    ratings["is_pos"] = ratings["rating"] >= d["positive_threshold"]
    ratings["u"] = uidx.loc[ratings["userId"]].to_numpy()
    ratings["i"] = iidx.loc[ratings["movieId"]].to_numpy()
    ratings["window"] = np.where(ratings["ts"] < ratings["t_valid"], 0,
                                 np.where(ratings["ts"] < ratings["t_test"], 1, 2)).astype(np.int8)
    ratings = ratings.merge(pos[["userId", "movieId", "split"]], on=["userId", "movieId"], how="left")
    ratings["split"] = ratings["split"].fillna(-2).astype(np.int8)  # -2: negative (not a positive)
    keep = ["u", "i", "rating", "ts", "is_pos", "window", "split", "t_valid", "t_test"]
    ratings = ratings[keep].astype({"u": "int32", "i": "int32", "rating": "float32"})
    ratings.to_parquet(proc / "interactions.parquet")

    p = ratings[ratings["is_pos"]]
    n_u, n_i = len(users), len(items)
    train = p[p["split"] == 0]
    valid, test = p[p["split"] == 1], p[p["split"] == 2]
    save_npz(proc / "train_csr.npz", build_csr(train, n_u, n_i))
    # refit history for the test protocol: train + validation positives
    save_npz(proc / "trainval_csr.npz", build_csr(p[p["split"].isin([0, 1])], n_u, n_i))
    np.save(proc / "user_ids.npy", users.astype(np.int32))
    np.save(proc / "item_ids.npy", items.astype(np.int32))
    summary = {
        "users": n_u, "items": n_i,
        "interactions": {"train": len(train), "valid": len(valid), "test": len(test),
                         "dropped_ties": int((p["split"] == -1).sum())},
        "density_train": len(train) / (n_u * n_i),
        "all_ratings_kept": len(ratings),
    }
    write_json(report_dir(cfg) / "metrics" / "split_summary.json", summary)
    log.info("%s", summary)


if __name__ == "__main__":
    setup_logging()
    run(load_config())
