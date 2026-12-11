"""Tests for slice data quality assessment."""
from __future__ import annotations

import pandas as pd

from wineclimate.rag.data_quality import assess_slice_data_quality_detailed


def test_legacy_precip_bug_is_anomaly():
    yearly = pd.DataFrame(
        {
            "year": [2000, 2001],
            "n_samples": [10, 10],
            "gs_total_prec_mm": [29_000_000.0, 30_000_000.0],
            "gs_mean_temp_c": [16.0, 17.0],
        }
    )
    rep = assess_slice_data_quality_detailed(yearly, country="US")
    assert rep.anomalies
    assert not rep.experiment_recommended


def test_chile_low_precip_warning_not_always_anomaly():
    yearly = pd.DataFrame(
        {
            "year": [2000, 2001, 2002],
            "n_samples": [20, 20, 20],
            "gs_total_prec_mm": [40.0, 55.0, 48.0],
            "gs_mean_temp_c": [16.0, 17.0, 16.5],
        }
    )
    rep = assess_slice_data_quality_detailed(yearly, country="Chile")
    assert not any("unit conversion" in a for a in rep.anomalies)
