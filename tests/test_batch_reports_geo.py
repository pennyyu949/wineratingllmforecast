"""Benchmark tables include lat, lon, alt_m from artifacts."""
from __future__ import annotations

from wineclimate.experiment.batch_reports import _artifact_geo


def test_artifact_geo_prefers_top_level_block():
    art = {
        "geo": {"lat": 1.0, "lon": 2.0, "alt_m": 100.0},
        "structurer": {
            "region": {"lat": 9.0, "lon": 8.0},
            "terroir": {"elevation_m": 999.0},
        },
    }
    assert _artifact_geo(art) == {"lat": 1.0, "lon": 2.0, "alt_m": 100.0}


def test_artifact_geo_falls_back_to_structurer():
    art = {
        "structurer": {
            "region": {"lat": 47.0, "lon": 4.8},
            "terroir": {"elevation_m": 280.0},
        }
    }
    assert _artifact_geo(art) == {"lat": 47.0, "lon": 4.8, "alt_m": 280.0}
