"""Content vectors (genome, or genre fallback in dev) and the content-based recommender."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from recsys.config import Config, data_dir
from recsys.matrix import Split


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-9)).astype(np.float32)


def genre_matrix(split: Split) -> tuple[np.ndarray, list[str]]:
    genres = sorted({g for gl in split.movies["genres_list"] for g in gl})
    gi = {g: j for j, g in enumerate(genres)}
    X = np.zeros((split.n_items, len(genres)), np.float32)
    for r, gl in enumerate(split.movies["genres_list"]):
        for g in gl:
            X[r, gi[g]] = 1
    return X, genres


def item_vectors(cfg: Config, split: Split) -> np.ndarray:
    """L2-normalised item content vectors (n_items x d), genome-based when available.

    Vectors are mean-centred; items missing from the genome are zero vectors.
    Dev dataset (no genome): genre multi-hot plus release-decade one-hot.
    """
    interim = data_dir(cfg, "interim")
    G, _ = genre_matrix(split)
    if not (interim / "genome.npy").exists():
        dec = ((split.movies["year"].fillna(1990) // 10 * 10).astype(int)).to_numpy()
        D = (dec[:, None] == np.unique(dec)[None]).astype(np.float32)
        return _unit(np.hstack([G, 0.5 * D]))
    gm, gid = np.load(interim / "genome.npy"), np.load(interim / "genome_ids.npy")
    pos = np.searchsorted(gid, split.item_ids)
    has = (pos < len(gid)) & (gid[np.minimum(pos, len(gid) - 1)] == split.item_ids)
    V = np.zeros((split.n_items, gm.shape[1]), np.float32)
    V[has] = gm[pos[has]]
    # centre on the mean genome vector: raw relevance vectors share a large common component, which
    # makes cosine to a user's mean profile favour 'average' items (recall fell to random level)
    V[has] -= V[has].mean(0)
    # items without genome stay at zero: neutral content score, never boosted by an imputed mean
    return _unit(V)


class ContentModel:
    """User profile = mean content vector of their positives; score = cosine to items."""

    def __init__(self, vecs: np.ndarray):
        self.V = vecs

    def fit(self, hist: csr_matrix) -> ContentModel:
        self.hist = hist
        return self

    def profile(self, users: np.ndarray) -> np.ndarray:
        return _unit(np.asarray(self.hist[users] @ self.V))

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.profile(users) @ self.V.T
