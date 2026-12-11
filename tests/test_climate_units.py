"""Unit tests for climate conversion helpers."""
from __future__ import annotations

import pandas as pd

from wineclimate.data.world.climate_units import (
    growing_season_max_month_temp_c,
    growing_season_min_month_prec_mm,
    growing_season_n_months_ge_temp,
    growing_season_total_prec_mm,
    monthly_precip_mm,
)


def test_monthly_precip_mm_april():
    # 1.6 mm/day * 30 days ≈ 48 mm
    assert 45 <= monthly_precip_mm(1.6, 1996, 4) <= 50


def test_growing_season_total_not_legacy_bug():
    row = pd.Series(
        {f"precipitation_month{m:02d}": 1.5 for m in [4, 5, 6, 7, 8, 9, 10]}
    )
    total = growing_season_total_prec_mm(row, "US", 1996)
    assert 200 < total < 600
    assert total < 10_000


def test_hottest_and_driest_month_are_monthly_proxies():
    row = pd.Series(
        {
            **{f"temperature_month{m:02d}": 16.0 for m in range(1, 13)},
            **{f"precipitation_month{m:02d}": 1.0 for m in range(1, 13)},
            "temperature_month07": 28.0,
            "precipitation_month08": 0.1,
        }
    )
    assert growing_season_max_month_temp_c(row, "US") == 28.0
    dry = growing_season_min_month_prec_mm(row, "US", 1996)
    assert dry < monthly_precip_mm(1.0, 1996, 5)
    assert growing_season_n_months_ge_temp(row, "US", 25.0) == 1
    assert growing_season_n_months_ge_temp(row, "US", 30.0) == 0
