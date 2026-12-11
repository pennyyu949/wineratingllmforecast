"""Forecast climate: 2017–2080 from region_climate_future_{ssp}.csv."""
from __future__ import annotations

from config import FUTURE_TARGET_YEARS
from config import (
    bridge_forecast_years,
    pre_csv_knot_climate_years,
    years_required_in_future_csv,
)
from wineclimate.data.world.forecast_climate import climate_for_target_years


def test_target_years_include_csv_knots():
    assert FUTURE_TARGET_YEARS == [2017, 2018, 2019, 2020, 2030, 2040, 2050, 2060, 2070, 2080]
    assert bridge_forecast_years() == []
    assert pre_csv_knot_climate_years() == []
    assert years_required_in_future_csv() == FUTURE_TARGET_YEARS


def test_oregon_2017_2019_climate_from_future_csv():
    from wineclimate.data.world.align_future import align_future_to_catalog, future_climate_for_slice
    from wineclimate.data.world.loaders import load_future_climate

    country, province, ssp = "US", "Oregon", "ssp126"
    fut = align_future_to_catalog(load_future_climate(ssp))
    blobs = climate_for_target_years(country, province, ssp, [2017, 2018, 2019])
    for yr in (2017, 2018, 2019):
        assert yr in blobs
        assert blobs[yr] == future_climate_for_slice(fut, country, province, years=[yr])[yr]


def test_mendoza_2024_climate_bridged_between_2020_and_2030():
    country, province, ssp = "Argentina", "Mendoza Province", "ssp126"
    blobs = climate_for_target_years(country, province, ssp, [2024, 2025])
    assert 2024 in blobs and 2025 in blobs
    assert blobs[2024]["temperature"][1] != blobs[2025]["temperature"][1]


def test_mendoza_2020_climate_from_future_csv():
    from wineclimate.data.world.align_future import align_future_to_catalog, future_climate_for_slice
    from wineclimate.data.world.loaders import load_future_climate

    country, province, ssp = "Argentina", "Mendoza Province", "ssp126"
    fut = align_future_to_catalog(load_future_climate(ssp))
    direct = future_climate_for_slice(fut, country, province, years=[2020])

    blobs = climate_for_target_years(country, province, ssp, [2020, 2030])
    assert 2020 in blobs and 2030 in blobs
    assert blobs[2020] == direct[2020]
    assert blobs[2020]["temperature"][1] != blobs[2030]["temperature"][1]
