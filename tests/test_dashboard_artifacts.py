"""Dashboard artifact indexing."""
from __future__ import annotations

from wineclimate.data.world.catalog import load_validate_catalog
from wineclimate.winemag.dashboard_artifacts import (
    artifact_path,
    default_experiment_catalog_csv,
    enriched_predictions_table,
    experiment_catalog_for_artifacts,
    get_intervals,
    index_artifacts,
    load_artifact_for_slice,
    load_experiment_catalog_csv,
    scan_artifact_files,
    slice_in_experiment_artifacts,
)


def test_enriched_predictions_table_merges_interval_bands():
    runs = [
        {
            "ssp": "ssp126",
            "predictions": [
                {
                    "year": 2030,
                    "predicted_rating": 88.0,
                    "growth_suitability": 0.7,
                    "confidence": 0.8,
                    "reasoning": "test",
                    "key_factors": [{}, {}, {}],
                },
                {
                    "year": 2030,
                    "predicted_rating": 92.0,
                    "growth_suitability": 0.8,
                    "confidence": 0.9,
                    "reasoning": "other",
                },
            ],
        }
    ]
    df = enriched_predictions_table(runs)
    assert len(df) == 1
    assert df.iloc[0]["rating_mean"] == 90.0
    assert df.iloc[0]["rating_p10"] <= 90.0
    assert df.iloc[0]["rating_p90"] >= 90.0
    assert df.iloc[0]["n_runs"] == 2
    assert df.iloc[0]["reasoning"] == "test"


def test_load_experiment_catalog_csv_reads_frozen_mapping() -> None:
    path = default_experiment_catalog_csv()
    if not path.is_file():
        return
    cat = load_experiment_catalog_csv(path)
    assert {"country", "province", "variety", "n_samples"}.issubset(cat.columns)
    assert len(cat) >= 70
    assert not cat["variety"].astype(str).str.contains("Torront", case=False, na=False).any()


def test_index_artifacts_accepts_prebuilt_catalog() -> None:
    path = default_experiment_catalog_csv()
    if not path.is_file():
        return
    cat = load_experiment_catalog_csv(path)
    idx = index_artifacts(catalog=cat)
    assert len(idx) == len(cat)
    assert set(idx.columns) >= {"country", "province", "variety", "has_artifact", "artifact_path"}


def test_artifact_index_excludes_torrontes():
    load_validate_catalog.cache_clear()
    cat = experiment_catalog_for_artifacts()
    assert not cat["variety"].astype(str).str.contains("Torront", case=False, na=False).any()
    idx = index_artifacts()
    assert not idx["variety"].astype(str).str.contains("Torront", case=False, na=False).any()
    assert not slice_in_experiment_artifacts("Argentina", "Mendoza Province", "Torrontés")
    for path in scan_artifact_files():
        assert "Torront" not in path.name


def test_index_finds_oregon_pinot_if_present():
    idx = index_artifacts()
    row = idx[
        (idx["country"] == "US")
        & (idx["province"] == "Oregon")
        & (idx["variety"] == "Pinot Noir")
    ]
    assert len(row) == 1
    path = artifact_path("US", "Oregon", "Pinot Noir")
    if path.is_file():
        assert bool(row.iloc[0]["has_artifact"])
        art = load_artifact_for_slice("US", "Oregon", "Pinot Noir")
        assert art and get_intervals(art)
