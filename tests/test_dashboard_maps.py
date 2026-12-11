"""Dashboard world maps and 2080 suitability classification."""
from __future__ import annotations

import pandas as pd

from wineclimate.experiment.variety_recommendations import effective_alt_variety_display
from wineclimate.winemag.dashboard_maps import (
    apply_dashboard_map_offsets,
    classify_original_variety_2080,
    catalog_geo_frame,
    metrics_2080_from_artifact,
)


def test_classify_suitable_and_poor():
    assert classify_original_variety_2080(0.72, current_variety="Pinot Noir") == "suitable"
    assert classify_original_variety_2080(0.48, current_variety="Syrah") == "marginal"
    assert classify_original_variety_2080(0.25, current_variety="Merlot") == "poor"
    assert classify_original_variety_2080(None, current_variety="X") == "no_data"


def test_classify_marginal_when_strong_alternative():
    assert (
        classify_original_variety_2080(
            0.62,
            current_variety="Pinot Noir",
            alt_variety="Syrah",
            alt_score=0.82,
        )
        == "marginal"
    )


def test_classify_suitable_when_alt_uplift_below_threshold():
    assert (
        classify_original_variety_2080(
            0.72,
            current_variety="Cabernet Sauvignon",
            alt_variety="Syrah",
            alt_score=0.74,
        )
        == "suitable"
    )


def test_classify_and_effective_alt_agree_for_suitable_weak_alt():
    gs, alt_s = 0.72, 0.74
    status = classify_original_variety_2080(
        gs,
        current_variety="Cabernet Sauvignon",
        alt_variety="Syrah",
        alt_score=alt_s,
    )
    shown = effective_alt_variety_display(
        "Cabernet Sauvignon", "Syrah", gs, alt_score=alt_s
    )
    assert status == "suitable"
    assert shown is None


def test_metrics_2080_from_artifact():
    art = {
        "meteorologist_runs": [
            {
                "ssp": "ssp585",
                "predictions": [
                    {"year": 2070, "growth_suitability": 0.5, "predicted_rating": 80},
                    {"year": 2080, "growth_suitability": 0.48, "predicted_rating": 78},
                ],
                "variety_recommendations_2080": [
                    {"variety": "Syrah", "suitability_score": 0.71, "rationale": "warmer"},
                ],
            }
        ]
    }
    m = metrics_2080_from_artifact(art, "ssp585")
    assert m["growth_suitability_2080"] == 0.48
    assert m["alt_variety"] == "Shiraz"
    assert m["alt_score"] == 0.71


def test_metrics_hides_alt_when_suitable_and_uplift_small():
    art = {
        "structurer": {"variety": "Cabernet Sauvignon"},
        "meteorologist_runs": [
            {
                "ssp": "ssp126",
                "predictions": [
                    {"year": 2080, "growth_suitability": 0.72, "predicted_rating": 88},
                ],
                "variety_recommendations_2080": [
                    {"variety": "Syrah", "suitability_score": 0.74, "rationale": "provincial"},
                ],
            }
        ],
    }
    m = metrics_2080_from_artifact(art, "ssp126")
    assert m["growth_suitability_2080"] == 0.72
    assert m["alt_variety_raw"] == "Syrah"
    assert m["alt_variety"] is None


def test_catalog_geo_frame_has_coords():
    idx = pd.DataFrame(
        [
            {
                "country": "US",
                "province": "Oregon",
                "variety": "Pinot Noir",
                "n_samples": 500,
                "has_artifact": False,
            }
        ]
    )
    geo = catalog_geo_frame(idx)
    assert not geo.empty
    assert {"lat", "lon", "region"}.issubset(geo.columns)


def test_apply_dashboard_map_offsets_spreads_california_varieties():
    base_lat, base_lon = 38.50, -122.30
    geo = pd.DataFrame(
        [
            {"country": "US", "province": "California", "variety": "Cabernet Sauvignon", "lat": base_lat, "lon": base_lon},
            {"country": "US", "province": "California", "variety": "Barbera", "lat": base_lat, "lon": base_lon},
            {"country": "US", "province": "California", "variety": "Petit Verdot", "lat": base_lat, "lon": base_lon},
            {"country": "US", "province": "California", "variety": "Mourvèdre", "lat": base_lat, "lon": base_lon},
        ]
    )
    out = apply_dashboard_map_offsets(geo)
    cab = out.loc[out["variety"] == "Cabernet Sauvignon"].iloc[0]
    barbera = out.loc[out["variety"] == "Barbera"].iloc[0]
    assert cab["lat"] == base_lat and cab["lon"] == base_lon
    assert (barbera["lat"], barbera["lon"]) != (base_lat, base_lon)
    coords = set(zip(out["lat"].round(4), out["lon"].round(4)))
    assert len(coords) == 4


def test_apply_dashboard_map_offsets_washington_syrah_and_rhone():
    base_lat, base_lon = 46.20, -119.20
    geo = pd.DataFrame(
        [
            {"country": "US", "province": "Washington", "variety": "Cabernet Sauvignon", "lat": base_lat, "lon": base_lon},
            {"country": "US", "province": "Washington", "variety": "Syrah", "lat": base_lat, "lon": base_lon},
            {"country": "US", "province": "Washington", "variety": "Rhône-style Red Blend", "lat": base_lat, "lon": base_lon},
        ]
    )
    out = apply_dashboard_map_offsets(geo)
    syrah = out.loc[out["variety"] == "Syrah"].iloc[0]
    rhone = out.loc[out["variety"] == "Rhône-style Red Blend"].iloc[0]
    assert (syrah["lat"], syrah["lon"]) != (base_lat, base_lon)
    assert (rhone["lat"], rhone["lon"]) != (base_lat, base_lon)
    assert (syrah["lat"], syrah["lon"]) != (rhone["lat"], rhone["lon"])
