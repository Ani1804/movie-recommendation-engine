"""Phase 7: 'Because you liked X' explanations plus the strongest shared tags.

The same algorithm runs in the browser (web/lib/engine/explain.ts), so it only needs ALS item factors
and an item x tag relevance matrix.
"""
from __future__ import annotations

import numpy as np


def explain(history: np.ndarray, item: int, item_factors: np.ndarray, tags: np.ndarray,
            tag_names: list[str], n_tags: int = 3) -> dict:
    """Pick the history item most similar to `item` (ALS cosine) and its top shared tags."""
    f = item_factors / np.maximum(np.linalg.norm(item_factors, axis=1, keepdims=True), 1e-9)
    sims = f[history] @ f[item]
    # stable tie-break: first (lowest position) maximum
    j = int(history[int(np.argmax(sims))])
    shared = tags[j] * tags[item]
    order = np.argsort(-shared, kind="stable")[:n_tags]
    return {"because": j, "similarity": float(sims.max()),
            "tags": [tag_names[t] for t in order if shared[t] > 0]}
