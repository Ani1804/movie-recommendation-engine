"""Implicit ALS wrapper (Hu, Koren & Volinsky 2008) around the `implicit` library."""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix


class ALS:
    def __init__(self, factors: int = 64, regularization: float = 0.05, iterations: int = 20,
                 alpha: float = 20.0, seed: int = 42):
        self.params = dict(factors=factors, regularization=regularization, iterations=iterations,
                           alpha=alpha)
        self.seed = seed

    def fit(self, hist: csr_matrix) -> ALS:
        self.model = AlternatingLeastSquares(**self.params, random_state=self.seed,
                                             calculate_training_loss=False)
        self.model.fit(hist, show_progress=False)
        self.U, self.V = self.model.user_factors, self.model.item_factors
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.U[users] @ self.V.T
