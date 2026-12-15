"""Phase 6 features for (user, candidate item) pairs.

Everything is computed from interactions *before* the label window: for the validation stage that is
each user's window 0 (ts < t_valid); for the test stage windows 0 and 1 (ts < t_test).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from recsys.config import Config
from recsys.content import genre_matrix
from recsys.matrix import Split

RETRIEVAL = ["als_score", "als_logrank", "knn_score", "knn_logrank", "content_score",
             "content_logrank", "knn_full_score", "content_full_score", "popgenre_score", "popgenre_flag", "src_als", "src_knn", "src_content",
             "n_sources"]
ITEM = ["item_log_count", "item_log_pos_count", "item_recent_count", "item_mean_rating",
        "item_std_rating", "item_year", "item_age_at_last"]  # + genre_* columns
USER = ["user_n_pos", "user_mean_rating", "user_std_rating", "user_days_active", "user_genre_entropy"]
USER_ITEM = ["ui_genre_affinity", "ui_year_dist", "ui_max_sim_last10"]


def pca_vectors(vecs: np.ndarray, dims: int = 32, seed: int = 42) -> tuple[np.ndarray, PCA]:
    """Unit-normalised PCA projection of the content vectors (shared with the web export)."""
    pca = PCA(n_components=min(dims, vecs.shape[1]), random_state=seed).fit(vecs)
    z = pca.transform(vecs).astype(np.float32)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9), pca


def genre_columns(split: Split) -> list[str]:
    _, genres = genre_matrix(split)
    return [f"genre_{g}" for g in genres]


def feature_groups(split: Split) -> dict[str, list[str]]:
    return {"retrieval": RETRIEVAL, "item": ITEM + genre_columns(split), "user": USER,
            "user_item": USER_ITEM}


def all_columns(split: Split) -> list[str]:
    return [c for cols in feature_groups(split).values() for c in cols]


def build(cfg: Config, split: Split, stage: str, cand: pd.DataFrame, zvecs: np.ndarray) -> pd.DataFrame:
    """Return the feature frame (row-aligned with `cand`) for the given stage."""
    inter = split.interactions()
    max_w = 0 if stage == "valid" else 1
    h = inter[inter["window"] <= max_w]
    n_users, n_items = split.n_users, split.n_items
    G, _ = genre_matrix(split)
    year = split.movies["year"].fillna(split.movies["year"].median()).to_numpy(np.float32)

    # ---- item statistics (all users' pre-window ratings)
    pos = h[h["is_pos"]]
    cnt = np.bincount(h["i"], minlength=n_items).astype(np.float32)
    pcnt = np.bincount(pos["i"], minlength=n_items).astype(np.float32)
    ssum = np.bincount(h["i"], weights=h["rating"], minlength=n_items)
    ssq = np.bincount(h["i"], weights=h["rating"].astype(np.float64) ** 2, minlength=n_items)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_r = np.where(cnt > 0, ssum / cnt, 3.5)
        std_r = np.where(cnt > 1, np.sqrt(np.maximum(ssq / cnt - mean_r**2, 0)), 1.0)
    recent = h[h["ts"] >= h["ts"].max() - 365 * 86400]
    rcnt = np.bincount(recent["i"], minlength=n_items).astype(np.float32)

    # ---- user statistics
    users = np.unique(cand["u"].to_numpy())
    hu = h[h["u"].isin(users)]
    g = hu.groupby("u")
    ustats = pd.DataFrame({
        "user_mean_rating": g["rating"].mean(), "user_std_rating": g["rating"].std().fillna(0),
        "user_days_active": (g["ts"].max() - g["ts"].min()) / 86400.0, "last_ts": g["ts"].max()})
    hp = hu[hu["is_pos"]].sort_values(["u", "ts"], kind="stable")
    ustats["user_n_pos"] = hp.groupby("u").size()
    liked_year = pd.Series(year[hp["i"].to_numpy()], index=hp["u"].to_numpy())
    ustats["median_year"] = liked_year.groupby(level=0).median()
    ustats = ustats.reindex(np.arange(n_users))
    share = np.zeros((n_users, G.shape[1]), np.float32)
    rows = hp["u"].to_numpy()
    np.add.at(share, rows, G[hp["i"].to_numpy()])
    share = share / np.maximum(share.sum(1, keepdims=True), 1)
    ent = -(np.where(share > 0, share * np.log(np.where(share > 0, share, 1)), 0)).sum(1)
    ustats["user_genre_entropy"] = ent
    # last 10 positives per user (padded with the user's earliest of the 10)
    last10 = hp.groupby("u").tail(10)
    L = np.full((n_users, 10), -1, np.int32)
    pos_in = last10.groupby("u").cumcount().to_numpy()
    L[last10["u"].to_numpy(), pos_in] = last10["i"].to_numpy()

    u, i = cand["u"].to_numpy(), cand["i"].to_numpy()
    X = pd.DataFrame(index=cand.index)
    for name in ("als", "knn", "content"):
        X[f"{name}_score"] = cand[f"{name}_score"].astype(np.float32)
        X[f"{name}_logrank"] = np.log1p(cand[f"{name}_rank"]).astype(np.float32)
    X["knn_full_score"] = cand["knn_full_score"].astype(np.float32)
    X["content_full_score"] = cand["content_full_score"].astype(np.float32)
    X["popgenre_score"] = cand["popgenre_score"].astype(np.float32)
    X["popgenre_flag"] = cand["src_popgenre"].astype(np.float32)
    for name in ("als", "knn", "content"):
        X[f"src_{name}"] = cand[f"src_{name}"].astype(np.float32)
    X["n_sources"] = cand["n_sources"].astype(np.float32)

    X["item_log_count"] = np.log1p(cnt[i])
    X["item_log_pos_count"] = np.log1p(pcnt[i])
    X["item_recent_count"] = np.log1p(rcnt[i])
    X["item_mean_rating"] = mean_r[i].astype(np.float32)
    X["item_std_rating"] = std_r[i].astype(np.float32)
    X["item_year"] = year[i]
    last_year = 1970 + ustats["last_ts"].to_numpy()[u] / (365.25 * 86400)
    X["item_age_at_last"] = (last_year - year[i]).astype(np.float32)
    for k, c in enumerate(genre_columns(split)):
        X[c] = G[i, k]

    for c in USER:
        X[c] = ustats[c].to_numpy()[u].astype(np.float32)
    X["user_n_pos"] = np.log1p(X["user_n_pos"].fillna(0))

    gcount = np.maximum(G[i].sum(1), 1)
    X["ui_genre_affinity"] = ((share[u] * G[i]).sum(1) / gcount).astype(np.float32)
    X["ui_year_dist"] = np.abs(year[i] - ustats["median_year"].to_numpy()[u]).astype(np.float32)
    sim = np.full(len(u), np.nan, np.float32)
    step = 400_000
    for s in range(0, len(u), step):
        sl = slice(s, s + step)
        lu = L[u[sl]]  # n x 10
        v = zvecs[np.maximum(lu, 0)]  # n x 10 x d
        sims = np.einsum("nd,nkd->nk", zvecs[i[sl]], v)
        sims[lu < 0] = -1.0
        sim[sl] = sims.max(1)
    X["ui_max_sim_last10"] = sim
    return X[all_columns(split)].astype(np.float32)
