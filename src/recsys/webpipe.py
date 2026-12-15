"""Reference implementation of the in-browser pipeline (float64, single user, deterministic).

Used to train the web ranker on simulated pick sets, to evaluate cold-start end to end, and to write the
parity cases that `web/lib/engine` must reproduce. All ties are broken by lower catalogue index.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix

SIZES = {"als": 200, "knn": 100, "content": 50, "popgenre": 30}
MAX_TOTAL = 300
POOL = 100
N_TAGS = 3


@dataclass
class WebData:
    V: np.ndarray  # n x f float64 (exported float32 values)
    YtY: np.ndarray  # f x f float64, over *all* model items
    alpha: float
    reg: float
    S: csr_matrix  # n x n item-kNN similarities (3 dp), row = neighbours of item
    z: np.ndarray  # n x d unit vectors
    G: np.ndarray  # n x g genre multi-hot
    genres: list[str]
    year: np.ndarray  # n, missing filled with year_fill
    lc: np.ndarray  # log1p(count), 2 dp
    mr: np.ndarray  # mean rating, 1 dp
    tags: np.ndarray  # n x T dense relevance from the exported top-tag lists
    tag_names: list[str]
    titles: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.V.shape[0]


def fold_in(W: WebData, picks: np.ndarray) -> np.ndarray:
    Y = W.V[picks]
    A = W.YtY + W.reg * np.eye(W.V.shape[1]) + (W.alpha - 1.0) * (Y.T @ Y)
    return np.linalg.solve(A, W.alpha * Y.sum(0))


def _ranks(score: np.ndarray) -> np.ndarray:
    order = np.lexsort((np.arange(len(score)), -score))  # ties -> lower index first
    r = np.empty(len(score), np.int64)
    r[order] = np.arange(len(score))
    return r


def candidates(W: WebData, picks: np.ndarray) -> dict:
    """Retrieval stage: per-source scores/ranks over the catalogue and the capped union."""
    n = W.n
    seen = np.zeros(n, bool)
    seen[picks] = True
    u = fold_in(W, picks)
    s_als = W.V @ u
    s_knn = np.asarray(W.S[picks].sum(0)).ravel()
    prof = W.z[picks].mean(0)
    prof = prof / max(np.linalg.norm(prof), 1e-9)
    s_con = W.z @ prof
    share = W.G[picks].sum(0)
    share = share / max(share.sum(), 1.0)
    top3 = np.lexsort((np.arange(len(share)), -share))[:3]
    in_genre = W.G[:, top3].sum(1) > 0
    s_pop = np.where(in_genre, W.lc, -np.inf)
    out = {"u": u, "seen": seen, "share": share}
    prio = np.full(n, np.inf)
    for name, s in (("als", s_als), ("knn", s_knn), ("content", s_con), ("popgenre", s_pop)):
        s = np.where(seen, -np.inf, s)
        r = _ranks(s)
        r = np.where(np.isfinite(s), r, 10**9)
        out[name] = (s, r)
        prio = np.minimum(prio, r / SIZES[name])
    prio[seen] = np.inf
    order = np.lexsort((np.arange(n), prio))[:MAX_TOTAL]
    out["cand"] = order[prio[order] < 1.0]
    return out


def features(W: WebData, picks: np.ndarray, c: dict) -> np.ndarray:
    """Feature matrix for the candidate items (columns follow `feature_names`)."""
    i = c["cand"]
    cols: list[np.ndarray] = []
    nsrc = np.zeros(len(i))
    srcs = {}
    for name in ("als", "knn", "content", "popgenre"):
        s, r = c[name]
        flag = (r[i] < SIZES[name]).astype(float)
        srcs[name] = flag
        nsrc += flag
    for name in ("als", "knn", "content"):
        cols += [c[name][0][i], np.log1p(np.minimum(c[name][1][i], 10**6))]
    cols += [np.where(np.isfinite(c["popgenre"][0][i]), c["popgenre"][0][i], 0.0), srcs["popgenre"],
             srcs["als"], srcs["knn"], srcs["content"], nsrc]
    cols += [W.lc[i], W.mr[i], W.year[i]]
    k = len(picks)
    share = c["share"]
    ent = -float(np.sum(np.where(share > 0, share * np.log(np.where(share > 0, share, 1.0)), 0.0)))
    med_year = float(np.median(W.year[picks]))
    sims = W.z[i] @ W.z[picks].T
    gcount = np.maximum(W.G[i].sum(1), 1.0)
    cols_u = [np.full(len(i), float(k)), np.full(len(i), ent), np.full(len(i), float(W.lc[picks].mean())),
              np.full(len(i), med_year)]
    cols_ui = [(W.G[i] * share[None]).sum(1) / gcount, np.abs(W.year[i] - med_year), sims.max(1), sims.mean(1)]
    return np.column_stack(cols + [W.G[i]] + cols_u + cols_ui)


def feature_names(genres: list[str]) -> list[str]:
    return (["als_score", "als_logrank", "knn_score", "knn_logrank", "content_score", "content_logrank",
             "popgenre_score", "popgenre_flag", "src_als", "src_knn", "src_content", "n_sources",
             "item_lc", "item_mr", "item_year"] + [f"genre_{g}" for g in genres]
            + ["user_k", "user_genre_entropy", "user_mean_lc", "user_median_year",
               "ui_genre_affinity", "ui_year_dist", "ui_max_sim", "ui_mean_sim"])


def mmr_one(pool: np.ndarray, scores: np.ndarray, z: np.ndarray, lam: float, k: int) -> np.ndarray:
    lo, hi = scores.min(), scores.max()
    rel = (scores - lo) / max(hi - lo, 1e-9)
    maxsim = np.zeros(len(pool))
    taken = np.zeros(len(pool), bool)
    out = []
    for _ in range(min(k, len(pool))):
        obj = np.where(taken, -np.inf, lam * rel - (1 - lam) * maxsim)
        j = int(np.argmax(obj))  # first maximum -> lower pool position (= better ranker score)
        out.append(pool[j])
        taken[j] = True
        maxsim = np.maximum(maxsim, z[pool] @ z[pool[j]])
    return np.array(out)


def rank_pool(cand: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((cand, -scores))[:POOL]  # ties -> lower catalogue index
    return cand[order], scores[order]


def explain_one(W: WebData, picks: np.ndarray, item: int) -> dict:
    f = W.V / np.maximum(np.linalg.norm(W.V, axis=1, keepdims=True), 1e-9)
    sims = f[picks] @ f[item]
    j = int(picks[int(np.argmax(sims))])
    shared = W.tags[j] * W.tags[item]
    order = np.lexsort((np.arange(len(shared)), -shared))[:N_TAGS]
    return {"because": j, "tags": [W.tag_names[t] for t in order if shared[t] > 0]}
