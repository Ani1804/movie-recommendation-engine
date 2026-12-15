"""Loading the processed split and the shared top-K / evaluation harness."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz

from recsys import metrics as M
from recsys.config import Config, data_dir


@dataclass
class Split:
    cfg: Config
    train: csr_matrix
    trainval: csr_matrix
    valid: csr_matrix
    test: csr_matrix
    user_ids: np.ndarray
    item_ids: np.ndarray
    movies: pd.DataFrame  # indexed by item index: title_clean, year, genres_list
    eval_users: np.ndarray
    ranker_users: np.ndarray  # disjoint from eval_users: used to train the ranker
    _inter: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def n_users(self) -> int:
        return self.train.shape[0]

    @property
    def n_items(self) -> int:
        return self.train.shape[1]

    def interactions(self) -> pd.DataFrame:
        if self._inter is None:
            self._inter = pd.read_parquet(data_dir(self.cfg, "processed") / "interactions.parquet")
        return self._inter


def load_split(cfg: Config) -> Split:
    proc, interim = data_dir(cfg, "processed"), data_dir(cfg, "interim")
    user_ids, item_ids = np.load(proc / "user_ids.npy"), np.load(proc / "item_ids.npy")
    inter = pd.read_parquet(proc / "interactions.parquet",
                            columns=["u", "i", "is_pos", "split"])
    shape = (len(user_ids), len(item_ids))
    p = inter[inter["is_pos"]]

    def mk(k: int) -> csr_matrix:
        d = p[p["split"] == k]
        return csr_matrix((np.ones(len(d), np.float32), (d["u"], d["i"])), shape=shape)

    movies = pd.read_parquet(interim / "movies.parquet").set_index("movieId").loc[item_ids]
    movies = movies[["title_clean", "year", "genres_list"]].reset_index()
    n_eval = cfg["eval"]["eval_user_sample"]
    rng = np.random.default_rng(cfg.seed)
    n_eval = min(n_eval, int(0.4 * shape[0]))  # tiny dev data: keep room for ranker users
    eval_users = np.sort(rng.choice(shape[0], n_eval, replace=False))
    rest = np.setdiff1d(np.arange(shape[0]), eval_users)
    ranker_users = np.sort(rng.choice(rest, min(len(rest), 30000), replace=False))
    return Split(cfg, load_npz(proc / "train_csr.npz").tocsr(), load_npz(proc / "trainval_csr.npz").tocsr(),
                 mk(1), mk(2), user_ids, item_ids, movies, eval_users, ranker_users)


ScoreFn = Callable[[np.ndarray], np.ndarray]  # user indices -> dense (n x items) scores


def recommend(score_fn: ScoreFn, users: np.ndarray, seen: csr_matrix, k: int,
              batch: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Top-k unseen items per user (indices, scores), best first."""
    idx = np.empty((len(users), k), np.int32)
    val = np.empty((len(users), k), np.float32)
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        S = np.array(score_fn(u), dtype=np.float32, copy=True)
        c = seen[u].tocoo()
        S[c.row, c.col] = -np.inf
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, 1)
        o = np.argsort(-ps, axis=1)
        idx[s:s + batch] = np.take_along_axis(part, o, 1)
        val[s:s + batch] = np.take_along_axis(ps, o, 1)
    return idx, val


def evaluate_topk(topk: np.ndarray, users: np.ndarray, truth: csr_matrix, split: Split,
                  item_vecs: np.ndarray | None = None, ks: list[int] | None = None) -> dict:
    """Aggregate metrics for a (users x Kmax) recommendation matrix, plus per-user arrays."""
    ks = ks or list(split.cfg["eval"]["ks"])
    t = truth[users]
    pop = np.asarray(split.train.sum(0)).ravel()
    res: dict = {"per_user": {}}
    for k in ks:
        r = M.ranking_metrics(topk, t, k)
        res["per_user"][k] = r
        for name, v in r.items():
            res[f"{name}@{k}"] = float(v.mean())
        res[f"coverage@{k}"] = M.coverage(topk[:, :k], split.n_items)
        res[f"novelty@{k}"] = M.novelty(topk[:, :k], pop)
        res[f"popbias@{k}"] = M.popularity_bias(topk[:, :k], pop)
        if item_vecs is not None:
            res[f"diversity@{k}"] = float(M.intra_list_diversity(topk[:, :k], item_vecs).mean())
    return res


def scalar_metrics(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "per_user"}


def recent_history(split: Split, stage: str, n: int = 10) -> csr_matrix:
    """CSR of each user's last `n` positives before the label window (valid: train; test: train+valid)."""
    inter = split.interactions()
    p = inter[inter["is_pos"] & inter["split"].isin([0] if stage == "valid" else [0, 1])]
    p = p.sort_values(["u", "ts"], kind="stable").groupby("u").tail(n)
    return csr_matrix((np.ones(len(p), np.float32), (p["u"], p["i"])), shape=split.train.shape)
