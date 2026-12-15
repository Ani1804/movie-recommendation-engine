"""Item-based kNN: shrunk cosine similarity on the binary interaction matrix."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def build_similarity(X: csr_matrix, neighbors: int, shrinkage: float, block: int = 2000) -> csr_matrix:
    """Top-`neighbors` shrunk-cosine similarities per item (items x items, zero diagonal).

    sim_ij = cos_ij * c_ij / (c_ij + shrinkage), c_ij = co-occurrence count.
    """
    X = X.tocsc().astype(np.float32)
    n_items = X.shape[1]
    norms = np.sqrt(np.asarray(X.sum(0)).ravel()) + 1e-9
    XT = X.T.tocsr()
    rows, cols, vals = [], [], []
    for s in range(0, n_items, block):
        co = (XT[s:s + block] @ X).toarray()
        sim = co / (norms[s:s + block, None] * norms[None]) * co / (co + shrinkage)
        sim[np.arange(sim.shape[0]), np.arange(s, s + sim.shape[0])] = 0
        k = min(neighbors, n_items - 1)
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        v = np.take_along_axis(sim, top, 1)
        keep = v > 0
        rows.append(np.repeat(np.arange(s, s + sim.shape[0]), k)[keep.ravel()])
        cols.append(top[keep])
        vals.append(v[keep])
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_items, n_items), dtype=np.float32)


class ItemKNN:
    def __init__(self, neighbors: int = 100, shrinkage: float = 50.0):
        self.neighbors, self.shrinkage = neighbors, shrinkage

    def fit(self, hist: csr_matrix) -> ItemKNN:
        self.hist = hist
        # S[i, j]: contribution of owned item i to candidate j (neighbour lists are per owned item)
        self.S = build_similarity(hist, self.neighbors, self.shrinkage)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return (self.hist[users] @ self.S).toarray()
