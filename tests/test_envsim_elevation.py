"""EnvSim feature vectors include province elevation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils.winemag_geo_centroids import province_elevation_m
from wineclimate.rag.slice_index import ENVSIM_FEATURE_DIM, slice_feature_vector


def test_envsim_vector_dim_and_elevation():
    elev = province_elevation_m("France", "Burgundy")
    assert elev is not None
    yearly = pd.DataFrame(
        [
            {
                "year": 2018,
                "rating_mean": 90.0,
                "gs_mean_temp_c": 17.0,
                "gs_total_prec_mm": 400.0,
                "gs_mean_rsds_wm2": 220.0,
                "gs_mean_huss_kgkg": 0.008,
            }
        ]
    )
    vec = slice_feature_vector(
        "France",
        "Burgundy",
        yearly,
        {"rating": "steady", "gs_temp": "grow", "gs_prec": "steady"},
        elevation_m=elev,
    )
    assert vec.shape == (ENVSIM_FEATURE_DIM,)
    assert abs(vec[2] - elev / 1000.0) < 1e-6
    assert not np.isnan(vec[2])
