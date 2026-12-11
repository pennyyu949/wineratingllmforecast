"""Tests for ablation pilot helpers (no LLM)."""
from __future__ import annotations

from wineclimate.experiment.ablation import (
    DEFAULT_PILOT_SLICES,
    EVAL_YEARS,
    TEST_YEARS,
    TRAIN_BEFORE_YEAR,
    default_ablation_artifacts_dir,
    holdout_climate_ols_mae,
    rating_error_metrics,
    run_ablation_slice,
    write_ablation_outputs,
)
from wineclimate.winemag.dashboard_artifacts import BLIND_VALIDATION_P10P90_ARTIFACTS_DIR
from wineclimate.experiment.baseline import baseline_climate_ols


def test_protocol_year_splits():
    assert TRAIN_BEFORE_YEAR == 2017
    assert EVAL_YEARS == (2017, 2018, 2019, 2020)
    assert 2080 in TEST_YEARS
    assert 2017 not in TEST_YEARS


def test_pilot_slices_count():
    assert len(DEFAULT_PILOT_SLICES) == 5


def test_default_ablation_artifacts_dir_matches_blind_validation():
    assert default_ablation_artifacts_dir() == BLIND_VALIDATION_P10P90_ARTIFACTS_DIR


def test_holdout_mae_oos_on_synthetic():
    yearly = []
    for y in range(2005, 2017):
        yearly.append(
            {
                "year": y,
                "rating_mean": 80.0 + 0.3 * (y - 2005),
                "gs_mean_temp_c": 15.0 + 0.1 * (y - 2005),
                "gs_total_prec_mm": 300.0,
            }
        )
    for y in range(2017, 2021):
        yearly.append(
            {
                "year": y,
                "rating_mean": 85.0,
                "gs_mean_temp_c": 16.5,
                "gs_total_prec_mm": 310.0,
            }
        )
    mae = holdout_climate_ols_mae(yearly, "France")
    assert mae is not None
    assert mae >= 0.0


def test_ols_excludes_holdout_from_fit():
    yearly = [
        {"year": 2010, "rating_mean": 80.0, "gs_mean_temp_c": 16.0, "gs_total_prec_mm": 300.0},
        {"year": 2015, "rating_mean": 85.0, "gs_mean_temp_c": 17.0, "gs_total_prec_mm": 320.0},
        {"year": 2020, "rating_mean": 95.0, "gs_mean_temp_c": 20.0, "gs_total_prec_mm": 400.0},
    ]
    with_holdout = baseline_climate_ols(
        yearly, "France", future_gs_temp_c=18.0, future_gs_prec_mm=330.0, train_before=2017
    )
    all_years = baseline_climate_ols(
        yearly, "France", future_gs_temp_c=18.0, future_gs_prec_mm=330.0, train_before=None
    )
    assert with_holdout is not None
    assert all_years is not None
    assert with_holdout != all_years


def test_rating_error_metrics():
    m = rating_error_metrics({2017: 90.0, 2018: 88.0}, {2017: 88.0, 2018: 90.0}, EVAL_YEARS[:2])
    assert m["n_years"] == 2
    assert m["mae"] == 2.0


def test_run_ablation_slice_stats_only():
    country, province, variety = DEFAULT_PILOT_SLICES[0]
    res = run_ablation_slice(country, province, variety, use_artifact_llm=False)
    assert res.baseline_rows
    assert any(int(r["year"]) == 2080 for r in res.baseline_rows)
    assert res.eval_metrics.get("climate_ols") is not None
    paths = write_ablation_outputs([res])
    assert paths["ablation_md"].is_file()
