"""GeoSim (Haversine) and EnvSim (environment vector) metrics."""
from __future__ import annotations

import numpy as np

from wineclimate.rag.envsim import envsim_cosine
from wineclimate.rag.geosim import geosim_score_from_km, haversine_km


def test_haversine_zero_at_same_point():
    assert haversine_km(45.0, 2.0, 45.0, 2.0) == 0.0


def test_geosim_score_decreases_with_distance():
    near = geosim_score_from_km(100.0, scale_km=1500.0)
    far = geosim_score_from_km(3000.0, scale_km=1500.0)
    assert near > far > 0.0


def test_envsim_cosine_identical_vectors():
    v = np.array([1.0, 0.0, 2.0, 0.5], dtype=float)
    sims = envsim_cosine(v, v.reshape(1, -1))
    assert abs(sims[0] - 1.0) < 1e-6
