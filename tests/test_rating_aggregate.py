"""Rating aggregation conventions (arithmetic mean)."""
from __future__ import annotations

import pandas as pd

from wineclimate.winemag.rating_aggregate import (
    align_predicted_rating,
    build_prediction_intervals,
    mean_of_yearly_series,
    rating_anchor_from_yearly,
    yearly_slice_rating_mean,
)


def test_yearly_slice_rating_mean():
    s = pd.Series([88.0, 92.0])
    assert yearly_slice_rating_mean(s) == 90.0


def test_mean_of_yearly_series_weighted_by_n_samples():
    yearly = [
        {"year": 2010, "rating_mean": 80.0, "n_samples": 10},
        {"year": 2020, "rating_mean": 90.0, "n_samples": 30},
    ]
    # (80*10 + 90*30) / 40 = 87.5
    assert mean_of_yearly_series(yearly, weight_by_n_samples=True) == 87.5


def test_align_predicted_rating_legacy_star_scale():
    assert align_predicted_rating(4.25) == 85.0
    assert align_predicted_rating(88.0) == 88.0


def test_build_prediction_intervals_mean_across_runs():
    runs = [
        {
            "ssp": "ssp126",
            "predictions": [
                {"year": 2030, "predicted_rating": 88.0, "growth_suitability": 0.7},
                {"year": 2030, "predicted_rating": 92.0, "growth_suitability": 0.8},
            ],
        }
    ]
    intervals = build_prediction_intervals(runs)
    assert len(intervals) == 1
    assert intervals[0]["rating_mean"] == 90.0
    assert "rating_p50" not in intervals[0]


def test_rating_anchor_recent_mean_weighted():
    yearly = [
        {"year": 2015, "rating_mean": 80.0, "n_samples": 100},
        {"year": 2020, "rating_mean": 90.0, "n_samples": 100},
    ]
    anchor = rating_anchor_from_yearly(yearly, last_n=2)
    assert anchor is not None
    assert anchor["recent_mean"] == 85.0
