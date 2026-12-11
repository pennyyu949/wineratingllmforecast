"""Experiment geo: lat, lon, alt_m from structurer."""
from __future__ import annotations

from wineclimate.terroir.geo import slice_geo_from_structurer
from models.prompts import compact_structurer_for_prompt


def test_slice_geo_from_structurer():
    st = {
        "region": {"country": "France", "province": "Burgundy", "lat": 47.0, "lon": 4.8},
        "terroir": {"elevation_m": 280.0},
    }
    geo = slice_geo_from_structurer(st)
    assert geo == {"lat": 47.0, "lon": 4.8, "alt_m": 280.0}


def test_compact_structurer_includes_lat_lon_alt():
    st = {
        "region": {"country": "China", "province": "Beijing", "lat": 39.904, "lon": 116.407},
        "terroir": {"elevation_m": 53.0},
        "variety": "Cabernet Sauvignon",
        "meta": {"n_samples_slice": 100, "data_quality": "high", "experiment_recommended": True},
        "trends": {"rating": "steady", "gs_temp": "steady", "gs_prec": "steady"},
        "yearly_series": [
            {
                "year": 2018,
                "rating_mean": 90.0,
                "gs_mean_temp_c": 17.0,
                "gs_total_prec_mm": 400.0,
            }
        ],
    }
    payload = compact_structurer_for_prompt(st)
    assert payload["lat"] == 39.904
    assert payload["lon"] == 116.407
    assert payload["alt_m"] == 53.0
    assert payload["centroid"] == [39.904, 116.407]
