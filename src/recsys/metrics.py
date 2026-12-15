"""Ranking, coverage, diversity, novelty and popularity-bias metrics.

All per-user functions take `topk` (n_users x K item indices, best first) and the matching
`truth` CSR rows (users x items, 1 = relevant) and return one value per user.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def hits_matrix(topk: np.ndarray, truth: csr_matrix) -> np.ndarray:
    """Boolean (n_users x K) matrix: is the item at that rank relevant for that user."""
    rows = np.repeat(np.arange(topk.shape[0]), topk.shape[1])
    return np.asarray(truth[rows, topk.ravel()]).reshape(topk.shape) > 0


def _discounts(k: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(k) + 2.0)


def ranking_metrics(topk: np.ndarray, truth: csr_matrix, k: int) -> dict[str, np.ndarray]:
    """Per-user Recall, Precision, NDCG, MAP, HitRate, MRR at k."""
    h = hits_matrix(topk[:, :k], truth).astype(np.float64)
    n_rel = np.asarray(truth.sum(axis=1)).ravel()
    n_hit = h.sum(1)
    d = _discounts(k)
    dcg = (h * d).sum(1)
    idcg = np.cumsum(d)[np.minimum(n_rel, k).astype(int).clip(1) - 1]
    prec_at = np.cumsum(h, 1) / np.arange(1, k + 1)
    first = np.where(h.any(1), h.argmax(1) + 1, np.inf)
    return {
        "recall": n_hit / np.maximum(n_rel, 1),
        "precision": n_hit / k,
        "ndcg": dcg / idcg,
        "map": (prec_at * h).sum(1) / np.maximum(np.minimum(n_rel, k), 1),
        "hit": (n_hit > 0).astype(np.float64),
        "mrr": 1.0 / first,
    }


def coverage(topk: np.ndarray, n_items: int) -> float:
    """Share of the catalogue that appears in at least one user's list."""
    return float(len(np.unique(topk)) / n_items)


def intra_list_diversity(topk: np.ndarray, item_vecs: np.ndarray) -> np.ndarray:
    """Per-user 1 - mean pairwise cosine similarity (vectors must be L2-normalised)."""
    v = item_vecs[topk]  # users x K x d
    sim = np.einsum("ukd,ujd->ukj", v, v)
    k = topk.shape[1]
    off = (sim.sum((1, 2)) - np.trace(sim, axis1=1, axis2=2)) / (k * (k - 1))
    return 1.0 - off


def novelty(topk: np.ndarray, item_pop: np.ndarray) -> float:
    """Mean -log2(p(item)) where p is share of train interactions; higher = more novel."""
    p = np.maximum(item_pop / item_pop.sum(), 1e-12)
    return float((-np.log2(p))[topk].mean())


def popularity_bias(topk: np.ndarray, item_pop: np.ndarray) -> float:
    """Mean popularity percentile (0 = rarest, 1 = most popular) of recommended items."""
    pct = np.argsort(np.argsort(item_pop)) / max(len(item_pop) - 1, 1)
    return float(pct[topk].mean())
