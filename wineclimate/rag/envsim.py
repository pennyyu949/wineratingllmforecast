"""EnvSim: cosine similarity on fixed environmental feature vectors (GROVE-inspired)."""
from __future__ import annotations

import numpy as np


def envsim_cosine(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between ``query`` (d,) and ``matrix`` (n, d)."""
    q = np.nan_to_num(query.astype(float), nan=0.0)
    qn = np.linalg.norm(q)
    if qn < 1e-9:
        return np.zeros(matrix.shape[0], dtype=float)
    feats = np.nan_to_num(matrix, nan=0.0)
    fn = np.linalg.norm(feats, axis=1)
    fn = np.where(fn < 1e-9, 1e-9, fn)
    return (feats @ q) / (fn * qn)
