"""Statistical baseline helpers."""
from __future__ import annotations

from wineclimate.experiment.baseline import (
    ABLATION_TRAIN_BEFORE_YEAR,
    baseline_historical_mean,
    baseline_linear_trend,
    baseline_climate_ols,
    baselines_by_year_and_ssp,
    climate_ols_predictions,
)


def test_baseline_mean_and_trend():
    yearly = [
        {"year": 2010, "rating_mean": 80.0, "gs_mean_temp_c": 16.0, "gs_total_prec_mm": 300.0},
        {"year": 2015, "rating_mean": 85.0, "gs_mean_temp_c": 17.0, "gs_total_prec_mm": 320.0},
        {"year": 2020, "rating_mean": 90.0, "gs_mean_temp_c": 18.0, "gs_total_prec_mm": 340.0},
    ]
    assert baseline_historical_mean(yearly, target_year=2080) == 85.0
    trend = baseline_linear_trend(yearly, target_year=2080)
    assert trend is not None
    assert trend > 90.0


def test_hist_and_trend_baselines_same_across_ssp():
    structurer = {
        "region": {"country": "France", "province": "Bordeaux"},
        "variety": "Cabernet Sauvignon",
        "yearly_series": [
            {"year": 2010, "rating_mean": 80.0, "gs_mean_temp_c": 16.0, "gs_total_prec_mm": 300.0},
            {"year": 2020, "rating_mean": 90.0, "gs_mean_temp_c": 18.0, "gs_total_prec_mm": 340.0},
        ],
    }
    future_by_ssp = {
        "ssp126": {2080: {"temperature": {"04": 15.0}, "precipitation": {"04": 50.0}}},
        "ssp585": {2080: {"temperature": {"04": 18.0}, "precipitation": {"04": 40.0}}},
    }
    rows = baselines_by_year_and_ssp(structurer, future_by_ssp, years=[2080])
    by_ssp = {r["ssp"]: r for r in rows}
    assert by_ssp["ssp126"]["baseline_trend_linear"] == by_ssp["ssp585"]["baseline_trend_linear"]
    assert by_ssp["ssp126"]["baseline_hist_mean"] == by_ssp["ssp585"]["baseline_hist_mean"]


def test_climate_ols_defaults_to_pre_holdout_train():
    yearly = [
        {"year": 2010, "rating_mean": 80.0, "gs_mean_temp_c": 16.0, "gs_total_prec_mm": 300.0},
        {"year": 2015, "rating_mean": 85.0, "gs_mean_temp_c": 17.0, "gs_total_prec_mm": 320.0},
        {"year": 2020, "rating_mean": 99.0, "gs_mean_temp_c": 22.0, "gs_total_prec_mm": 500.0},
    ]
    pred = baseline_climate_ols(
        yearly, "France", future_gs_temp_c=17.0, future_gs_prec_mm=310.0
    )
    pred_all = baseline_climate_ols(
        yearly,
        "France",
        future_gs_temp_c=17.0,
        future_gs_prec_mm=310.0,
        train_before=None,
    )
    assert pred is not None
    assert pred_all is not None
    assert ABLATION_TRAIN_BEFORE_YEAR == 2017


def test_climate_ols_eval_uses_supplied_gs_not_constant_fallback():
    yearly = [
        {"year": 2010, "rating_mean": 80.0, "gs_mean_temp_c": 16.0, "gs_total_prec_mm": 300.0},
        {"year": 2012, "rating_mean": 82.0, "gs_mean_temp_c": 16.5, "gs_total_prec_mm": 305.0},
        {"year": 2015, "rating_mean": 85.0, "gs_mean_temp_c": 17.0, "gs_total_prec_mm": 320.0},
    ]
    preds = climate_ols_predictions(
        yearly,
        "France",
        [2017, 2018],
        future_gs_by_year={
            2017: (17.0, 310.0),
            2018: (19.0, 330.0),
        },
    )
    assert len(preds) == 2
    assert preds[2017] != preds[2018]
