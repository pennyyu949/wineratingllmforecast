"""Historical coverage, composition-adjusted index, and climate-response tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wineclimate.experiment.historical import (
    add_pair_anomalies,
    aligned_model_timeseries,
    apply_climate_response,
    balanced_panel_pairs,
    build_pair_year_panel,
    climate_associated_yearly,
    climate_associated_contribution,
    climate_class_from_gst,
    cluster_bootstrap_coefficients,
    coefficient_table,
    composition_adjusted_index,
    cultivar_window_frame,
    early_late_factor_change,
    error_metrics,
    evaluate_temp_precip_curves,
    evaluate_temperature_curve,
    fig1_climate_novelty_trajectory,
    fig1_historical_changes,
    filter_to_pairs,
    apply_publication_display_keys,
    publication_variety_label,
    fit_within_climate_response,
    future_multivariate_climate_support,
    future_multivariate_climate_support_windows,
    future_pair_year_panel,
    average_future_climate_windows,
    grouped_temperature_slopes,
    growing_season_climate_lookup,
    historical_attribution,
    is_blend_variety,
    bootstrap_benchmark_change_to_year,
    comparison_pair_universe,
    llm_rating_change_to_year,
    monthly_extreme_climate_table,
    normalize_review_frame,
    observed_temperature_support,
    pair_fixed_weights,
    pair_year_factor_contributions,
    predict_pair_year_baselines,
    quality_driver_pca,
    recommend_analysis_start_year,
    rolling_hindcasts,
    ssp_rating_change_2080_comparison,
    suitability_band_interaction,
    summarize_holdout_methods,
    temperature_anomaly_grid,
    unique_r2_blocks,
    variety_premium_window,
    yearly_coverage,
    yearly_factor_contributions,
    yearly_suitability_shares,
)


def _monthly_row(country: str, province: str, variety: str, year: int, rating: float, gst: float, **extra) -> dict:
    row = {
        "Country": country,
        "Province": province,
        "Variety": variety,
        "Year": year,
        "Rating": rating,
        "Price": extra.get("price", 30.0),
        "Winery": extra.get("winery", "W"),
    }
    for m in range(1, 13):
        row[f"temperature_month{m:02d}"] = extra.get("month_temp", {}).get(m, gst)
        row[f"precipitation_month{m:02d}"] = extra.get("precip", 1.0)
        row[f"rsds_month{m:02d}"] = extra.get("rsds", 200.0)
        row[f"humidity_month{m:02d}"] = extra.get("humidity", 0.008)
    if extra.get("july_temp") is not None:
        row["temperature_month07"] = extra["july_temp"]
    return row


def test_climate_class_thresholds():
    assert climate_class_from_gst(14.0) == "cool"
    assert climate_class_from_gst(17.0) == "moderate"
    assert climate_class_from_gst(20.0) == "warm"


def test_variety_windows_are_cultivar_specific():
    pinot = variety_premium_window("Pinot Noir")
    cab = variety_premium_window("Cabernet Sauvignon")
    shiraz = variety_premium_window("Shiraz")
    tinta = variety_premium_window("Tinta de Toro")
    unknown = variety_premium_window("Obscure Red Clone X")
    assert pinot["opt_t_mid"] < cab["opt_t_mid"]
    assert pinot["opt_t_max"] <= cab["opt_t_min"] + 0.2
    assert pinot["variety_maturity_class"] == "cool"
    assert cab["variety_maturity_class"] == "hot"
    assert shiraz["variety_group"] == "Syrah"
    assert shiraz["opt_t_mid"] > cab["opt_t_mid"]
    assert tinta["variety_group"] == "Tempranillo"
    assert unknown["named_window"] is False
    assert unknown["opt_t_min"] >= 12.0
    blend = variety_premium_window("Portuguese Red Blends")
    assert blend["is_blend"] is True
    assert blend["cultivar_window"] is False
    assert not is_blend_variety("Pinot Noir")


def test_warming_helps_below_own_window_hurts_above():
    rng = np.random.default_rng(1)
    rows = []
    for i, province in enumerate(("Mosel", "Burgundy", "Oregon")):
        for y in range(2000, 2016):
            gst = 12.5 + 0.04 * (y - 2000) + 0.03 * i
            rating = 86.0 + 1.8 * (gst - 12.5)
            for _ in range(4):
                rows.append(_monthly_row("France" if province != "Oregon" else "US", province, "Pinot Noir", y, rating + rng.normal(0, 0.1), gst))
    for i, province in enumerate(("Napa", "Paso Robles", "Barossa")):
        for y in range(2000, 2016):
            gst = 21.5 + 0.04 * (y - 2000) + 0.03 * i
            rating = 90.0 - 1.8 * (gst - 21.5)
            country = "Australia" if province == "Barossa" else "US"
            for _ in range(4):
                rows.append(_monthly_row(country, province, "Cabernet Sauvignon", y, rating + rng.normal(0, 0.1), gst))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    panel = add_pair_anomalies(build_pair_year_panel(reviews, min_reviews=3))
    assert panel["gst_vs_opt"].notna().all()
    pinot = panel.loc[panel["variety"].eq("Pinot Noir")]
    cab = panel.loc[panel["variety"].eq("Cabernet Sauvignon")]
    assert (pinot["suitability_band"] == "below").all()
    assert (cab["suitability_band"] == "above").all()
    bands = grouped_temperature_slopes(panel, "suitability_band", groups=("below", "above"), min_rows=12, min_pairs=3)
    slopes = bands.set_index("suitability_band")["slope"]
    assert slopes.loc["below"] > 0.5
    assert slopes.loc["above"] < -0.5
    shares = yearly_suitability_shares(panel)
    assert shares["below"].mean() > 0.4
    assert shares["above"].mean() > 0.4


def test_recommend_start_year_skips_sparse_1980s():
    rows = []
    for y in range(1980, 1990):
        rows.append(
            {
                "year": y,
                "n_reviews": 20,
                "n_pairs": 3,
                "top_country_share": 0.92,
            }
        )
    for y in range(1990, 2012):
        rows.append(
            {
                "year": y,
                "n_reviews": 400,
                "n_pairs": 30,
                "top_country_share": 0.35,
            }
        )
    rec = recommend_analysis_start_year(pd.DataFrame(rows))
    assert rec["start_year"] == 1990
    assert rec["candidates"][1980]["n_reviews"] == 20


def test_composition_adjusted_index_bootstrap_adds_ci_columns():
    rows = []
    for y in range(2000, 2008):
        for _ in range(6):
            rows.append(_monthly_row("France", "Bordeaux", "Merlot", y, 86.0, 17.0, winery="A"))
            rows.append(_monthly_row("US", "Oregon", "Pinot Noir", y, 88.0, 15.0, winery="B"))
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    idx = composition_adjusted_index(panel, n_boot=12, seed=1)
    assert {"raw_mean_lo", "raw_mean_hi", "adjusted_lo", "adjusted_hi"} <= set(idx.columns)
    assert idx["adjusted_lo"].notna().all()
    assert (idx["adjusted_lo"] <= idx["adjusted_rating"]).all()
    assert (idx["adjusted_rating"] <= idx["adjusted_hi"]).all()


def test_composition_adjusted_index_ignores_late_high_scoring_entrants():
    rows = []
    for y in range(2000, 2011):
        for _ in range(10):
            rows.append(_monthly_row("France", "Bordeaux", "Merlot", y, 85.0, 17.0, winery="A"))
        if y >= 2006:
            for _ in range(20):
                rows.append(_monthly_row("US", "California", "Cabernet Sauvignon", y, 92.0, 19.5, winery="B"))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    panel = add_pair_anomalies(build_pair_year_panel(reviews, min_reviews=3))
    idx = composition_adjusted_index(panel, reference_years=range(2000, 2006))
    raw_early = float(idx.loc[idx["year"] == 2001, "raw_mean_rating"].iloc[0])
    raw_late = float(idx.loc[idx["year"] == 2009, "raw_mean_rating"].iloc[0])
    adj_early = float(idx.loc[idx["year"] == 2001, "adjusted_rating"].iloc[0])
    adj_late = float(idx.loc[idx["year"] == 2009, "adjusted_rating"].iloc[0])
    assert raw_late - raw_early > 3.0
    assert abs(adj_late - adj_early) < 0.2


def test_composition_adjusted_missing_pairs_keep_zero_anomaly():
    """Unobserved combinations contribute zero anomaly; weights are not renormalized."""
    rows = []
    for y in range(2000, 2006):
        for _ in range(8):
            rows.append(_monthly_row("France", "Bordeaux", "Merlot", y, 90.0, 17.0, winery="A"))
            if y != 2004:
                rows.append(_monthly_row("US", "Oregon", "Pinot Noir", y, 80.0, 15.0, winery="B"))
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    idx = composition_adjusted_index(panel)
    adj_present = float(idx.loc[idx["year"] == 2003, "adjusted_rating"].iloc[0])
    adj_missing = float(idx.loc[idx["year"] == 2004, "adjusted_rating"].iloc[0])
    raw_present = float(idx.loc[idx["year"] == 2003, "raw_mean_rating"].iloc[0])
    raw_missing = float(idx.loc[idx["year"] == 2004, "raw_mean_rating"].iloc[0])
    assert abs(adj_present - adj_missing) < 0.2
    assert raw_missing > raw_present + 4.0


def test_balanced_panel_requires_early_and_late_years():
    rows = []
    for y in range(2000, 2011):
        for _ in range(5):
            rows.append(_monthly_row("France", "Bordeaux", "Merlot", y, 88.0, 17.0))
    for y in range(2008, 2011):
        for _ in range(5):
            rows.append(_monthly_row("US", "Oregon", "Pinot Noir", y, 90.0, 15.0))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    panel = build_pair_year_panel(reviews, min_reviews=3)
    keep = balanced_panel_pairs(panel, start_year=2000, end_year=2010, min_years=5)
    assert any("Bordeaux" in p for p in keep)
    assert not any("Oregon" in p for p in keep)


def test_quadratic_recovers_unimodal_temperature_response():
    rng = np.random.default_rng(0)
    rows = []
    # Cool pair: warmer years score higher; warm pair: warmer years score lower.
    # Pair-year GST noise keeps temperature anomalies from being collinear with year FE.
    for y in range(1995, 2016):
        cool_t = 14.5 + 0.12 * (y - 1995) + rng.normal(0, 0.4)
        warm_t = 19.5 + 0.12 * (y - 1995) + rng.normal(0, 0.4)
        cool_r = 86.0 + 1.4 * (cool_t - 15.5) - 0.35 * (cool_t - 15.5) ** 2
        warm_r = 88.0 + 1.4 * (warm_t - 15.5) - 0.35 * (warm_t - 15.5) ** 2
        for _ in range(6):
            rows.append(_monthly_row("Germany", "Mosel", "Pinot Noir", y, cool_r + rng.normal(0, 0.15), cool_t))
            rows.append(_monthly_row("US", "California", "Zinfandel", y, warm_r + rng.normal(0, 0.15), warm_t))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    climate = growing_season_climate_lookup(reviews)
    panel = add_pair_anomalies(build_pair_year_panel(reviews, climate, min_reviews=3))
    result = fit_within_climate_response(panel, train_before=2017, min_rows=20)
    assert result.n_rows >= 20
    assert result.year_effects == "fe"
    assert "year_c" not in result.coefficients
    assert any(name.startswith("year_") and name[5:].isdigit() for name in result.coefficients)
    assert result.temp_quad < 0
    slopes = result.class_slopes.set_index("climate_class")["slope"]
    assert slopes.loc["cool"] > 0
    assert slopes.loc["warm"] < 0
    joint = result.climate_joint
    assert set(joint.get("terms") or []).issuperset({"temp_anomaly", "temp_sq"})
    coefs = coefficient_table(result)
    assert "effect_per_sd" in coefs.columns
    assert "effect_per_sd_lo" in coefs.columns


def test_attribution_series_tracks_warming_in_synthetic_panel():
    rng = np.random.default_rng(1)
    rows = []
    for y in range(2000, 2016):
        gst_fast = 16.0 + 0.18 * (y - 2000) + rng.normal(0, 0.25)
        gst_slow = 16.5 + 0.02 * (y - 2000) + rng.normal(0, 0.25)
        rating_fast = 90.0 - 0.8 * (gst_fast - 16.0)
        rating_slow = 89.0 - 0.8 * (gst_slow - 16.0)
        for _ in range(5):
            rows.append(_monthly_row("Spain", "Rioja", "Tempranillo", y, rating_fast, gst_fast))
            rows.append(_monthly_row("France", "Bordeaux", "Merlot", y, rating_slow, gst_slow))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    panel = add_pair_anomalies(build_pair_year_panel(reviews, min_reviews=3))
    result = fit_within_climate_response(panel, train_before=2017, min_rows=8)
    attr = historical_attribution(panel, result)
    early = float(attr.loc[attr["year"] == 2001, "climate_associated_anomaly"].iloc[0])
    late = float(attr.loc[attr["year"] == 2015, "climate_associated_anomaly"].iloc[0])
    assert late < early


def test_holdout_baselines_and_error_metrics():
    rows = []
    for y in range(2005, 2021):
        gst = 17.0 + 0.05 * (y - 2005)
        rating = 87.0 + 0.1 * (y - 2005)
        for _ in range(4):
            rows.append(_monthly_row("France", "Bordeaux", "Cabernet Sauvignon", y, rating, gst))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    panel = add_pair_anomalies(build_pair_year_panel(reviews, min_reviews=3))
    result = fit_within_climate_response(panel, train_before=2017, min_rows=8)
    preds = predict_pair_year_baselines(panel, result, eval_years=(2017, 2018, 2019, 2020))
    assert set(preds["year"]) == {2017, 2018, 2019, 2020}
    assert preds["pred_hist_mean"].notna().all()
    metrics = error_metrics(preds["pred_hist_mean"], preds["rating_mean"])
    assert metrics["n"] == 4
    assert metrics["mae"] is not None
    assert metrics["rmse"] is not None
    assert metrics["bias"] is not None


def test_yearly_coverage_flags_early_country_dominance():
    rows = []
    for _ in range(9):
        rows.append(_monthly_row("US", "California", "Zinfandel", 1985, 84.0, 19.0, winery="One"))
    rows.append(_monthly_row("France", "Bordeaux", "Merlot", 1985, 86.0, 17.0, winery="Two"))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    cov = yearly_coverage(reviews)
    assert int(cov.iloc[0]["n_reviews"]) == 10
    assert float(cov.iloc[0]["top_country_share"]) >= 0.8
    assert cov.iloc[0]["top_country"] == "US"


def test_year_trend_dominates_when_ratings_rise_without_climate():
    rows = []
    for y in range(2000, 2016):
        rating = 85.0 + 0.25 * (y - 2000)
        for _ in range(5):
            rows.append(_monthly_row("France", "Bordeaux", "Merlot", y, rating, 17.0, price=30.0))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    panel = add_pair_anomalies(build_pair_year_panel(reviews, min_reviews=3))
    result = fit_within_climate_response(panel, train_before=2017, min_rows=8, year_effects="linear")
    r2 = unique_r2_blocks(result).set_index("block")["delta_r2"]
    assert r2.loc["year_trend"] > r2.loc["temperature"]
    coefs = coefficient_table(result).set_index("term")
    assert float(coefs.loc["year_c", "coefficient"]) > 0.15


def test_year_fe_omits_linear_year_term():
    rows = []
    for y in range(2000, 2016):
        for province, country, variety in (
            ("Bordeaux", "France", "Merlot"),
            ("Tuscany", "Italy", "Sangiovese"),
        ):
            for _ in range(4):
                rows.append(_monthly_row(country, province, variety, y, 86.0 + 0.1 * (y - 2000), 17.0))
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    result = fit_within_climate_response(panel, train_before=2017, min_rows=8)
    assert result.year_effects == "fe"
    assert "year_c" not in result.coefficients
    r2 = unique_r2_blocks(result).set_index("block")
    assert "year_fe" in r2.index
    assert "year_trend" not in r2.index
    assert "year_c" not in set(coefficient_table(result)["term"])


def test_reported_drivers_exclude_price_and_winery():
    rows = []
    for y in range(2000, 2016):
        price, bump = (20.0, 0.0) if y % 2 == 0 else (80.0, 3.5)
        for _ in range(5):
            rows.append(_monthly_row("Italy", "Tuscany", "Sangiovese", y, 86.0 + bump, 18.0, price=price))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    panel = add_pair_anomalies(build_pair_year_panel(reviews, min_reviews=3))
    result = fit_within_climate_response(panel, train_before=2017, min_rows=8)
    assert "price_anomaly" not in set(coefficient_table(result)["term"])
    assert "winery_anomaly" not in set(coefficient_table(result)["term"])
    assert "price" not in set(unique_r2_blocks(result)["block"])
    assert "winery" not in set(unique_r2_blocks(result)["block"])


def test_early_late_splits_composition_from_within_pair_drivers():
    yearly = pd.DataFrame(
        {
            "year": [2001, 2002, 2014, 2015],
            "contrib_temperature": [0.0, 0.0, 0.1, 0.1],
            "contrib_radiation": [0.0, 0.0, 0.0, 0.0],
            "contrib_year_trend": [0.0, 0.0, 0.8, 0.8],
            "contrib_residual": [0.0, 0.0, 0.0, 0.0],
        }
    )
    index = pd.DataFrame(
        {
            "year": [2001, 2002, 2014, 2015],
            "raw_mean_rating": [86.0, 86.0, 90.0, 90.0],
            "adjusted_rating": [86.0, 86.0, 87.5, 87.5],
        }
    )
    out = early_late_factor_change(yearly, index, early=(2001, 2002), late=(2014, 2015)).set_index("block")
    assert abs(float(out.loc["composition", "delta_points"]) - 2.5) < 1e-9
    assert abs(float(out.loc["year_trend", "delta_points"]) - 0.8) < 1e-9
    assert "price" not in out.index
    assert "winery" not in out.index


def test_historical_figure_builds_from_synthetic_tables(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    from scripts.plot_nature_historical_figure import build_nature_historical_figure

    coverage = pd.DataFrame({"year": [2000, 2001], "n_reviews": [100, 120], "n_pairs": [5, 6]})
    index = pd.DataFrame(
        {
            "year": [2000, 2001],
            "raw_mean_rating": [86.0, 86.5],
            "adjusted_rating": [86.0, 86.1],
            "rating_anomaly": [0.0, 0.1],
            "temp_anomaly": [0.0, 0.2],
        }
    )
    panel = pd.DataFrame(
        {
            "temp_anomaly": [-1.0, 0.0, 1.0],
            "rating_anomaly": [0.2, 0.0, -0.3],
            "n_reviews": [10, 10, 10],
            "climate_class": ["cool", "moderate", "warm"],
        }
    )
    bins = pd.DataFrame({"temp_anomaly_mid": [-1.0, 0.0, 1.0], "rating_anomaly_mean": [0.2, 0.0, -0.3]})
    slopes = pd.DataFrame({"climate_class": ["cool", "warm"], "slope": [0.3, -0.4]})
    holdout = pd.DataFrame(
        {
            "rating_mean": [88.0, 87.0],
            "pred_climate_quad": [87.5, 86.8],
            "llm_full_rag": [87.8, 86.5],
        }
    )
    fig = build_nature_historical_figure(
        coverage,
        index,
        panel,
        bins,
        {"temp_anomaly": 0.1, "temp_sq": -0.2},
        slopes,
        holdout,
        peak=0.25,
        quad_p=0.01,
    )
    out = tmp_path / "nature_historical.png"
    fig.savefig(out)
    assert out.is_file()

    from scripts.plot_nature_historical_figure import build_nature_historical_variety_figure

    vfig = build_nature_historical_variety_figure(
        panel,
        pd.DataFrame({"variety_group": ["Pinot Noir", "Cabernet Sauvignon"], "slope": [0.4, -0.3], "slope_se": [0.1, 0.1]}),
        pd.DataFrame({"suitability_band": ["below", "above"], "slope": [0.5, -0.4], "slope_se": [0.1, 0.1]}),
        pd.DataFrame({"year": [2000, 2001], "below": [0.4, 0.3], "in_band": [0.5, 0.5], "above": [0.1, 0.2]}),
        variety_class_slopes=pd.DataFrame({"variety_maturity_class": ["cool", "hot"], "slope": [0.3, -0.2], "slope_se": [0.1, 0.1]}),
    )
    vout = tmp_path / "nature_historical_variety.png"
    vfig.savefig(vout)
    assert vout.is_file()

    from scripts.plot_nature_historical_figure import build_nature_historical_aligned_figure

    aligned = pd.DataFrame(
        [
            {"year": 2010, "ssp": "historical", "era": "historical", "observed_rating": 88.0, "model_rating": 87.8, "temperature_c": 17.0, "gst_vs_opt": -0.2, "above_share": 0.1, "n_samples": 10},
            {"year": 2016, "ssp": "historical", "era": "historical", "observed_rating": 88.4, "model_rating": 87.7, "temperature_c": 17.4, "gst_vs_opt": 0.2, "above_share": 0.2, "n_samples": 10},
            {"year": 2080, "ssp": "ssp585", "era": "future", "observed_rating": np.nan, "model_rating": 86.0, "temperature_c": 20.5, "gst_vs_opt": 3.0, "above_share": 0.6, "n_samples": 10},
        ]
    )
    afig = build_nature_historical_aligned_figure(aligned)
    aout = tmp_path / "nature_historical_aligned.png"
    afig.savefig(aout)
    assert aout.is_file()


def test_fig1_clips_curve_to_observed_temperature_range():
    panel = pd.DataFrame(
        {
            "year": [2010, 2011, 2012, 2018],
            "temp_anomaly": [-1.2, 0.1, 1.4, 3.0],
            "prec_anomaly": [-20.0, 0.0, 18.0, 5.0],
        }
    )
    support = observed_temperature_support(panel, train_before=2017)
    assert abs(support["temp_min"] + 1.2) < 1e-9
    assert abs(support["temp_max"] - 1.4) < 1e-9
    grid = temperature_anomaly_grid(support["temp_min"], support["temp_max"], n=11)
    assert float(grid.min()) >= -1.2
    assert float(grid.max()) <= 1.4
    curve = evaluate_temperature_curve({"temp_anomaly": 0.05, "temp_sq": -0.2}, grid)
    assert curve["temp_anomaly"].max() <= 1.4
    interact = evaluate_temp_precip_curves(
        {"temp_anomaly": 0.05, "temp_sq": -0.2, "temp_x_prec": 0.002},
        grid,
        float(support["prec_sd"]),
    )
    low = interact.loc[interact["series"].eq("Low precipitation")]
    high = interact.loc[interact["series"].eq("High precipitation")]
    assert float(low["rating_difference"].iloc[-1]) < float(high["rating_difference"].iloc[-1])


def test_climate_associated_excludes_year_effects_and_uses_interaction():
    panel = pd.DataFrame(
        {
            "year": [2001, 2001, 2015, 2015],
            "pair": ["a", "b", "a", "b"],
            "temp_anomaly": [0.0, 1.0, 0.0, 1.0],
            "prec_anomaly": [0.0, 0.0, -10.0, -10.0],
            "huss_anomaly": [0.0, 0.0, 0.0, 0.0],
            "rsds_anomaly": [0.0, 0.0, 0.0, 0.0],
            "temp_x_prec": [0.0, 0.0, 0.0, -10.0],
        }
    )
    coefs = {
        "temp_anomaly": 0.0,
        "temp_sq": 0.0,
        "prec_anomaly": 0.0,
        "huss_anomaly": 0.0,
        "rsds_anomaly": 0.0,
        "temp_x_prec": 0.1,
        "year_2001": 5.0,
    }
    y = climate_associated_contribution(panel, coefs)
    assert abs(float(y.iloc[3]) - (-1.0)) < 1e-9
    assert abs(float(y.iloc[0])) < 1e-9
    yearly = climate_associated_yearly(panel, coefs, baseline=(2001, 2001))
    late = float(yearly.loc[yearly["year"] == 2015, "climate_associated"].iloc[0])
    assert late < 0


def test_fig1_historical_changes_are_relative_to_2001_2005():
    index = pd.DataFrame(
        {
            "year": [2001, 2003, 2005, 2014],
            "raw_mean_rating": [88.0, 88.0, 88.0, 88.77],
            "adjusted_rating": [88.0, 88.0, 88.0, 88.44],
            "raw_mean_lo": [87.5, 87.5, 87.5, 88.2],
            "raw_mean_hi": [88.5, 88.5, 88.5, 89.3],
            "adjusted_lo": [87.6, 87.6, 87.6, 88.1],
            "adjusted_hi": [88.4, 88.4, 88.4, 88.8],
        }
    )
    climate = pd.DataFrame({"year": [2001, 2003, 2005, 2014], "climate_associated": [0.0, 0.0, 0.0, 0.05]})
    out = fig1_historical_changes(index, climate, baseline=(2001, 2005), late=(2014, 2014))
    assert abs(float(out.loc[out["year"] == 2001, "raw_change"].iloc[0])) < 1e-9
    assert abs(float(out.loc[out["year"] == 2014, "raw_change"].iloc[0]) - 0.77) < 1e-9
    assert abs(float(out.attrs["climate_late_change"]) - 0.05) < 1e-9


def test_fig1_builds_from_synthetic_tables(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    from scripts.plot_nature_historical_figure import build_nature_fig1
    from wineclimate.experiment.historical import fig1_climate_novelty_trajectory, fig1_historical_changes

    index = pd.DataFrame(
        {
            "year": list(range(2001, 2021)),
            "raw_mean_rating": np.linspace(88.0, 89.2, 20),
            "adjusted_rating": np.linspace(88.1, 88.7, 20),
            "raw_mean_lo": np.linspace(87.6, 88.8, 20),
            "raw_mean_hi": np.linspace(88.4, 89.6, 20),
            "adjusted_lo": np.linspace(87.8, 88.4, 20),
            "adjusted_hi": np.linspace(88.4, 89.0, 20),
        }
    )
    climate = pd.DataFrame(
        {
            "year": list(range(2001, 2021)),
            "climate_associated": np.linspace(0.0, 0.05, 20),
            "climate_associated_lo": np.linspace(-0.1, -0.05, 20),
            "climate_associated_hi": np.linspace(0.1, 0.15, 20),
        }
    )
    changes = fig1_historical_changes(index, climate)
    novelty = fig1_climate_novelty_trajectory(
        pd.DataFrame(
            {
                "ssp": ["ssp126"] * 6 + ["ssp245"] * 6 + ["ssp585"] * 6,
                "year": [2030, 2040, 2050, 2060, 2070, 2080] * 3,
                "share_beyond_hist_mahalanobis_p95": [
                    0.20, 0.28, 0.32, 0.45, 0.60, 0.76,
                    0.30, 0.40, 0.51, 0.70, 0.88, 0.97,
                    0.35, 0.55, 0.91, 0.96, 1.00, 1.00,
                ],
            }
        )
    )
    fig = build_nature_fig1(changes, novelty)
    out = tmp_path / "nature_fig1.png"
    fig.savefig(out)
    assert out.is_file()
    labels = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    legend_a = " ".join(
        " ".join(t.get_text().replace("-", "- ").split())
        for t in fig.axes[0].get_legend().get_texts()
    )
    assert "Raw mean ratings" in legend_a
    assert "Composition- adjusted ratings" in legend_a
    assert "Climate- associated component" in legend_a
    assert fig.axes[0].get_ylabel() == "Rating change (points)"
    assert "+0.77" not in legend_a
    assert "Fixed wine mix" not in legend_a
    assert "Linked to climate" not in legend_a
    assert "Observed ratings" not in legend_a
    assert fig.axes[1].get_legend() is None
    assert "SSP1-2.6" in labels and "SSP5-8.5" in labels
    ssp_y = {t.get_text(): float(t.get_position()[1]) for t in fig.axes[1].texts if t.get_text().startswith("SSP")}
    assert ssp_y["SSP5-8.5"] > ssp_y["SSP2-4.5"]
    assert "Climate explains little of the rise" not in labels
    assert "jointly" not in labels.lower()
    assert ax_a_uses_integer_years(fig)
    assert len(fig.axes[0].patches) >= 2
    assert "2012–2016" in labels
    assert any(t.get_text() == "2001–2005" for t in fig.axes[0].texts)
    assert "Historical" in labels and "reference" in labels
    tick_text = " ".join(t.get_text() for t in fig.axes[1].get_xticklabels())
    assert "Historical" not in tick_text
    assert "2020" in tick_text
    assert "2030" in tick_text and "2050" in tick_text and "2080" in tick_text
    xticks_b = [float(t) for t in fig.axes[1].get_xticks()]
    assert xticks_b[0] < 2020.0
    assert 2020.0 in xticks_b
    assert not any(t.get_text() == "a" for t in fig.axes[0].texts)
    assert not any(t.get_text() == "b" for t in fig.axes[1].texts)
    ylabel = fig.axes[1].get_ylabel()
    assert "Outside historical" in ylabel and "climate range" in ylabel
    assert fig.axes[1].get_xlabel() == "Year"


def test_fig1_novelty_trajectory_starts_at_five_percent():
    traj = fig1_climate_novelty_trajectory(
        pd.DataFrame(
            {
                "ssp": ["ssp126", "ssp245", "ssp585"],
                "year": [2050, 2050, 2050],
                "share_beyond_hist_mahalanobis_p95": [0.26, 0.72, 0.78],
            }
        )
    )
    hist = traj.loc[traj["series"].eq("reference"), "share"]
    assert len(hist) == 1
    assert abs(float(hist.iloc[0]) - 0.05) < 1e-9
    assert traj.loc[traj["ssp"].eq("ssp126") & traj["year"].eq(2050), "share"].iloc[0] == 0.26
    ssp126 = traj.loc[traj["ssp"].eq("ssp126")]
    assert set(ssp126["period"]) == {"2050"}
    assert float(traj.loc[traj["series"].eq("reference"), "x"].iloc[0]) == 2020
    assert float(ssp126.loc[ssp126["year"].eq(2050), "x"].iloc[0]) == 2050


def ax_a_uses_integer_years(fig) -> bool:
    ax = fig.axes[0]
    ticks = [float(t) for t in ax.get_xticks()]
    return bool(ticks) and all(abs(t - round(t)) < 1e-8 for t in ticks) and 2002.5 not in ticks


def ax_has_future_years(fig) -> bool:
    return any(2080 in (ax.get_xticks() if hasattr(ax, "get_xticks") else []) for ax in fig.axes)


def test_future_novelty_windows_average_neighbouring_years():
    hist = pd.DataFrame(
        {
            "pair": ["a", "a"],
            "year": [2001, 2002],
            "temp_anomaly": [0.0, 0.1],
            "prec_anomaly": [0.0, 1.0],
            "huss_anomaly": [0.0, 0.0],
            "rsds_anomaly": [0.0, 0.0],
            "gs_mean_temp_c": [17.0, 17.1],
            "gs_total_prec_mm": [200.0, 210.0],
            "gs_mean_huss_kgkg": [0.008, 0.008],
            "gs_mean_rsds_wm2": [250.0, 250.0],
        }
    )
    fut = pd.DataFrame(
        {
            "pair": ["a"] * 3,
            "year": [2040, 2050, 2060],
            "temp_anomaly": [1.0, 2.0, 3.0],
            "prec_anomaly": [0.0, 0.0, 0.0],
            "huss_anomaly": [0.0, 0.0, 0.0],
            "rsds_anomaly": [0.0, 0.0, 0.0],
            "gs_mean_temp_c": [18.0, 19.0, 20.0],
            "gs_total_prec_mm": [200.0, 200.0, 200.0],
            "gs_mean_huss_kgkg": [0.008, 0.008, 0.008],
            "gs_mean_rsds_wm2": [250.0, 250.0, 250.0],
            "ssp": ["ssp585"] * 3,
        }
    )
    averaged = average_future_climate_windows(fut, windows={2050: (2040, 2050, 2060)})
    assert abs(float(averaged.loc[averaged["year"] == 2050, "temp_anomaly"].iloc[0]) - 2.0) < 1e-9
    support = future_multivariate_climate_support_windows(hist, fut, ssp="ssp585", windows={2050: (2040, 2050, 2060)})
    assert not support.empty
    assert int(support["year"].iloc[0]) == 2050
    assert str(support["window_years"].iloc[0]) == "2040,2050,2060"
    assert str(support["climate_period"].iloc[0]) == "multi_year_mean"


def test_same_climate_model_scores_history_and_future():
    rng = np.random.default_rng(2)
    rows = []
    for y in range(2000, 2016):
        gst_a = 17.0 + 0.04 * (y - 2000) + rng.normal(0, 0.35)
        gst_b = 18.2 + 0.01 * (y - 2000) + rng.normal(0, 0.35)
        rating_a = 88.0 - 0.45 * (gst_a - 17.0) ** 2
        rating_b = 87.5 - 0.45 * (gst_b - 17.0) ** 2
        for _ in range(5):
            rows.append(_monthly_row("France", "Bordeaux", "Merlot", y, rating_a + rng.normal(0, 0.05), gst_a))
            rows.append(_monthly_row("Italy", "Tuscany", "Sangiovese", y, rating_b + rng.normal(0, 0.05), gst_b))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    panel = add_pair_anomalies(build_pair_year_panel(reviews, min_reviews=3))
    result = fit_within_climate_response(panel, train_before=2017, min_rows=8)
    hist_scored = apply_climate_response(panel, result)
    future = pd.DataFrame(
        [
            {
                "Country": "France",
                "Province": "Bordeaux",
                "Year": 2080,
                **{f"temperature_month{m:02d}": 21.0 for m in range(1, 13)},
                **{f"precipitation_month{m:02d}": 1.0 for m in range(1, 13)},
                **{f"rsds_month{m:02d}": 200.0 for m in range(1, 13)},
                **{f"humidity_month{m:02d}": 0.008 for m in range(1, 13)},
            }
        ]
    )
    fut_panel = future_pair_year_panel(panel, future, years=(2080,), ssp="ssp585")
    assert not fut_panel.empty
    assert float(fut_panel["temp_anomaly"].mean()) > 2.0
    fut_scored = apply_climate_response(fut_panel, result)
    assert float(fut_scored["pred_climate"].mean()) < float(hist_scored["pred_climate"].mean())
    hist_ts = aligned_model_timeseries(hist_scored, era="historical", ssp="historical")
    fut_ts = aligned_model_timeseries(fut_scored, era="future", ssp="ssp585")
    assert hist_ts["model_rating"].notna().all()
    assert fut_ts["model_rating"].notna().all()
    assert hist_ts["observed_rating"].notna().all()
    assert fut_ts["observed_rating"].isna().all()


def test_pca_attributes_pre2022_quality_rise_to_year_not_temperature():
    rng = np.random.default_rng(4)
    rows = []
    for y in range(2000, 2022):
        gst = 17.0 + 0.35 * ((y % 2) - 0.5)
        rating = 85.0 + 0.25 * (y - 2000)
        for province in ("Bordeaux", "Tuscany"):
            country = "France" if province == "Bordeaux" else "Italy"
            variety = "Merlot" if province == "Bordeaux" else "Sangiovese"
            for _ in range(4):
                rows.append(_monthly_row(country, province, variety, y, rating + rng.normal(0, 0.05), gst))
    reviews = normalize_review_frame(pd.DataFrame(rows))
    panel = add_pair_anomalies(build_pair_year_panel(reviews, min_reviews=3))
    pca = quality_driver_pca(panel, before_year=2022, early=(2000, 2004), late=(2017, 2021))
    assoc = pca["rating_association"].dropna(subset=["r2"]).sort_values("r2", ascending=False)
    assert not assoc.empty
    top = assoc.iloc[0]
    assert top["dominant_term"] == "year_c"
    assert float(top["r2"]) > 0.4
    assert int(pca["meta"].iloc[0]["year_max"]) <= 2021
    change = pca["change_projection"].set_index("pc")
    year_pc = assoc.iloc[0]["pc"]
    assert float(change.loc[year_pc, "rating_points"]) > 0.5


def test_pca_figure_builds(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    from scripts.plot_nature_historical_figure import build_nature_historical_pca_figure

    variance = pd.DataFrame({"pc": ["PC1", "PC2"], "variance_share": [0.6, 0.2], "cumulative": [0.6, 0.8]})
    loadings = pd.DataFrame(
        {"term": ["year_c", "temp_anomaly"], "label": ["Year trend", "GS temperature"], "PC1": [0.9, 0.1], "PC2": [0.1, 0.9]}
    )
    assoc = pd.DataFrame({"pc": ["PC1", "PC2"], "r2": [0.5, 0.05], "p_value": [0.001, 0.4], "dominant_term": ["year_c", "temp_anomaly"]})
    change = pd.DataFrame({"pc": ["PC1", "residual"], "label": ["PC1 (year)", "Residual"], "rating_points": [0.8, -0.1]})
    fig = build_nature_historical_pca_figure(variance, loadings, assoc, change, composition_delta=0.3)
    out = tmp_path / "nature_historical_pca.png"
    fig.savefig(out)
    assert out.is_file()


def test_blend_varieties_are_excluded_from_cultivar_window_frame():
    rows = []
    for y in range(2001, 2012):
        for _ in range(4):
            rows.append(_monthly_row("Portugal", "Douro", "Portuguese Red Blends", y, 88.0, 19.0))
            rows.append(_monthly_row("France", "Burgundy", "Pinot Noir", y, 90.0, 15.0))
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    cultivar = cultivar_window_frame(panel)
    assert panel["is_blend"].any()
    assert not cultivar["is_blend"].any()
    assert set(cultivar["variety"]) == {"Pinot Noir"}


def test_clustered_se_and_ci_are_reported():
    rng = np.random.default_rng(2)
    rows = []
    for i, province in enumerate(("Bordeaux", "Tuscany", "Rioja", "Napa")):
        country = {"Bordeaux": "France", "Tuscany": "Italy", "Rioja": "Spain", "Napa": "US"}[province]
        variety = {"Bordeaux": "Merlot", "Tuscany": "Sangiovese", "Rioja": "Tempranillo", "Napa": "Cabernet Sauvignon"}[province]
        for y in range(2001, 2016):
            gst = 16.5 + 0.2 * i + 0.05 * (y - 2008) + rng.normal(0, 0.3)
            rating = 88.0 + 0.4 * (y - 2008) - 0.3 * ((gst - 17.5) ** 2)
            for _ in range(4):
                rows.append(_monthly_row(country, province, variety, y, rating + rng.normal(0, 0.2), gst))
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    result = fit_within_climate_response(panel, train_before=2016, min_rows=20, n_boot=40)
    assert result.n_clusters >= 4
    assert np.isfinite(result.temp_linear_se)
    assert np.isfinite(result.temp_quad_se)
    assert result.temp_linear_ci95_lo <= result.temp_linear <= result.temp_linear_ci95_hi
    coefs = coefficient_table(result)
    assert "ci95_lo" in coefs.columns
    assert "se_ols" in coefs.columns


def test_suitability_band_interaction_reports_sample_sizes():
    rng = np.random.default_rng(3)
    rows = []
    for y in range(2001, 2016):
        for _ in range(4):
            rows.append(_monthly_row("France", "Burgundy", "Pinot Noir", y, 89.0 + rng.normal(0, 0.2), 13.5 + 0.05 * (y - 2001)))
            rows.append(_monthly_row("US", "Oregon", "Pinot Noir", y, 88.5 + rng.normal(0, 0.2), 14.0))
            rows.append(_monthly_row("US", "California", "Cabernet Sauvignon", y, 90.0 + rng.normal(0, 0.2), 18.5))
            rows.append(_monthly_row("Australia", "South Australia", "Cabernet Sauvignon", y, 89.0 + rng.normal(0, 0.2), 21.5))
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    inter = suitability_band_interaction(panel)
    assert not inter.empty
    assert {"n_below", "n_in_band", "n_above"} <= set(inter.columns)
    assert int(inter["n_pairs"].iloc[0]) >= 3


def test_holdout_common_support_uses_the_same_pair_years():
    frame = pd.DataFrame(
        {
            "rating_mean": [88.0, 89.0, 90.0],
            "pred_hist_mean": [87.0, 88.0, 89.0],
            "pred_climate_linear": [87.5, 88.5, np.nan],
            "llm_full_rag": [87.2, np.nan, 89.1],
        }
    )
    common = summarize_holdout_methods(frame, common_support=True)
    assert not common.empty
    assert common["n"].nunique() == 1
    assert int(common["n"].iloc[0]) == 1


def test_rolling_hindcasts_emit_multiple_windows():
    rng = np.random.default_rng(5)
    rows = []
    for y in range(2001, 2021):
        for province, country, variety in (
            ("Bordeaux", "France", "Merlot"),
            ("Tuscany", "Italy", "Sangiovese"),
            ("Napa", "US", "Cabernet Sauvignon"),
        ):
            gst = 17.0 + 0.03 * (y - 2001)
            rating = 87.0 + 0.08 * (y - 2001)
            for _ in range(4):
                rows.append(_monthly_row(country, province, variety, y, rating + rng.normal(0, 0.15), gst))
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    out = rolling_hindcasts(panel, folds=((2011, 2013), (2014, 2016)))
    assert not out.empty
    assert set(out["eval_start"]) == {2011, 2014}


def test_temp_precip_interaction_recovers_dry_heat_penalty():
    rng = np.random.default_rng(8)
    rows = []
    for y in range(2001, 2016):
        for i, (province, country, variety) in enumerate(
            (
                ("Bordeaux", "France", "Merlot"),
                ("Napa", "US", "Cabernet Sauvignon"),
                ("Mosel", "Germany", "Pinot Noir"),
            )
        ):
            gst = 16.0 + 0.4 * i + rng.normal(0, 0.45)
            precip = 1.2 + rng.normal(0, 0.35)
            rating = 88.0 + 0.15 * (gst - 17.0) * precip - 0.8 * (gst - 17.0) * max(0.2, 1.4 - precip)
            for _ in range(4):
                rows.append(
                    _monthly_row(
                        country,
                        province,
                        variety,
                        y,
                        rating + rng.normal(0, 0.08),
                        gst,
                        precip=precip,
                    )
                )
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    result = fit_within_climate_response(
        panel, train_before=2016, min_rows=20, n_boot=0, extra_controls=("temp_x_prec",)
    )
    assert "temp_x_prec" in result.coefficients
    table = coefficient_table(result).set_index("term")
    assert "temp_x_prec" in table.index


def test_joint_climate_test_rejects_when_climate_drives_ratings():
    rng = np.random.default_rng(11)
    pairs = [
        ("Bordeaux", "France", "Merlot"),
        ("Napa", "US", "Cabernet Sauvignon"),
        ("Mosel", "Germany", "Pinot Noir"),
        ("Tuscany", "Italy", "Sangiovese"),
        ("Rioja", "Spain", "Tempranillo"),
        ("Oregon", "US", "Pinot Noir"),
    ]
    rows = []
    for y in range(2001, 2016):
        for i, (province, country, variety) in enumerate(pairs):
            gst = 16.0 + 0.35 * i + rng.normal(0, 0.55)
            precip = 1.1 + rng.normal(0, 0.45)
            rating = 88.0 - 0.55 * (gst - 17.0) ** 2 + 1.2 * (precip - 1.1)
            for _ in range(4):
                rows.append(
                    _monthly_row(
                        country,
                        province,
                        variety,
                        y,
                        rating + rng.normal(0, 0.08),
                        gst,
                        precip=precip,
                    )
                )
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    result = fit_within_climate_response(panel, train_before=2016, min_rows=30, n_boot=0)
    joint = result.climate_joint
    assert int(joint.get("n_restrictions") or 0) >= 3
    assert joint.get("nested_f_p") is not None and float(joint["nested_f_p"]) < 0.05
    assert joint.get("wald_p") is not None and float(joint["wald_p"]) < 0.05


def test_multivariate_climate_support_flags_joint_extrapolation():
    rng = np.random.default_rng(9)
    rows = []
    for y in range(2001, 2016):
        gst = 17.0 + rng.normal(0, 0.3)
        for _ in range(5):
            rows.append(_monthly_row("France", "Bordeaux", "Merlot", y, 88.0, gst, precip=1.0))
            rows.append(_monthly_row("Italy", "Tuscany", "Sangiovese", y, 87.5, gst + 0.4, precip=1.1))
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    future = pd.DataFrame(
        [
            {
                "Country": "France",
                "Province": "Bordeaux",
                "Year": 2080,
                **{f"temperature_month{m:02d}": 23.0 for m in range(1, 13)},
                **{f"precipitation_month{m:02d}": 0.2 for m in range(1, 13)},
                **{f"rsds_month{m:02d}": 260.0 for m in range(1, 13)},
                **{f"humidity_month{m:02d}": 0.004 for m in range(1, 13)},
            }
        ]
    )
    fut = future_pair_year_panel(panel, future, years=(2080,), ssp="ssp585")
    support = future_multivariate_climate_support(panel, fut, ssp="ssp585")
    assert not support.empty
    assert float(support["share_outside_any_climate_variable"].iloc[0]) > 0.9
    assert "share_outside_precipitation" in support.columns


def test_monthly_extreme_climate_table_tracks_hot_months():
    rows = []
    for y in range(2001, 2006):
        for _ in range(4):
            rows.append(_monthly_row("US", "California", "Zinfandel", y, 88.0, 20.0, july_temp=26.0))
    panel = add_pair_anomalies(build_pair_year_panel(normalize_review_frame(pd.DataFrame(rows)), min_reviews=3))
    table = monthly_extreme_climate_table(panel)
    assert not table.empty
    assert table["share_pairs_month_ge_25c"].min() > 0.9
    assert "gs_max_month_temp_c" in panel.columns


def test_climate_effects_figure_builds(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    from scripts.plot_nature_historical_figure import build_nature_historical_climate_effects_figure

    coefs = pd.DataFrame(
        {
            "term": ["temp_anomaly", "prec_anomaly"],
            "label": ["GS temperature", "GS precipitation"],
            "effect_per_sd": [0.2, -0.05],
            "effect_per_sd_lo": [0.05, -0.12],
            "effect_per_sd_hi": [0.35, 0.02],
            "p_value": [0.01, 0.2],
        }
    )
    fig = build_nature_historical_climate_effects_figure(coefs)
    out = tmp_path / "climate_effects.png"
    fig.savefig(out)
    assert out.is_file()


def test_publication_display_keys_yield_73_pairs() -> None:
    from wineclimate.winemag.dashboard_artifacts import default_experiment_catalog_csv

    path = default_experiment_catalog_csv()
    if not path.is_file():
        return
    cat = pd.read_csv(path)
    assert cat.groupby(["country", "province", "variety"]).ngroups == 78
    labeled = apply_publication_display_keys(cat)
    n_pairs = labeled.groupby(["country", "province", "variety"]).ngroups
    assert n_pairs == 73
    assert publication_variety_label("Meritage") == "Meritage"
    assert publication_variety_label("Tinta de Toro") == "Tempranillo"
    inland = labeled.loc[
        labeled["country"].eq("Chile")
        & labeled["variety"].eq("Cabernet Sauvignon")
        & labeled["province"].isin(["Maipo Valley", "Colchagua Valley", "Curicó Valley", "Maule Valley", "Central Valley"])
    ]
    assert set(inland["province"]) == {"Central Valley"}


def test_publication_keys_weight_chile_climate() -> None:
    reviews = pd.DataFrame(
        {
            "country": ["Chile", "Chile", "Chile"],
            "province": ["Maipo Valley", "Maipo Valley", "Colchagua Valley"],
            "variety": ["Cabernet Sauvignon"] * 3,
            "year": [2010, 2010, 2010],
            "rating": [90.0, 90.0, 80.0],
            "price": [30.0, 30.0, 30.0],
            "winery": ["A", "B", "C"],
            "gs_mean_temp_c": [18.0, 18.0, 22.0],
            "gs_total_prec_mm": [100.0, 100.0, 160.0],
        }
    )
    labeled = apply_publication_display_keys(reviews)
    panel = build_pair_year_panel(labeled, climate=pd.DataFrame(), min_reviews=1)
    assert len(panel) == 1
    assert panel["province"].iloc[0] == "Central Valley"
    assert panel["pair"].nunique() == 1
    assert abs(float(panel["gs_mean_temp_c"].iloc[0]) - (18.0 + 18.0 + 22.0) / 3.0) < 1e-9
    assert abs(float(panel["gs_total_prec_mm"].iloc[0]) - (100.0 + 100.0 + 160.0) / 3.0) < 1e-9


def test_sfig_climate_response_builds(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    from scripts.plot_nature_historical_figure import build_nature_sfig_climate_response

    coefs = pd.DataFrame(
        {
            "term": ["temp_anomaly", "temp_sq", "prec_anomaly", "huss_anomaly", "rsds_anomaly"],
            "label": ["GS temperature", "GS temperature squared", "GS precipitation", "GS humidity", "GS solar radiation"],
            "effect_per_sd": [0.02, -0.15, -0.06, 0.01, 0.0],
            "effect_per_sd_lo": [-0.13, -0.25, -0.17, -0.08, -0.13],
            "effect_per_sd_hi": [0.17, -0.05, 0.04, 0.11, 0.14],
            "p_value": [0.77, 0.005, 0.24, 0.77, 0.94],
        }
    )
    t = np.linspace(-1.5, 1.5, 21)
    curve = pd.DataFrame(
        {
            "temp_anomaly": t,
            "rating_difference": 0.03 * t - 0.2 * t**2,
            "lo": 0.03 * t - 0.2 * t**2 - 0.1,
            "hi": 0.03 * t - 0.2 * t**2 + 0.1,
        }
    )
    parts = []
    for name, shift in (("Low precipitation", -0.1), ("Average precipitation", 0.0), ("High precipitation", 0.1)):
        parts.append(
            pd.DataFrame(
                {
                    "temp_anomaly": t,
                    "rating_difference": 0.03 * t - 0.2 * t**2 + shift,
                    "lo": 0.03 * t - 0.2 * t**2 + shift - 0.08,
                    "hi": 0.03 * t - 0.2 * t**2 + shift + 0.08,
                    "series": name,
                }
            )
        )
    precip = pd.concat(parts, ignore_index=True)
    fig = build_nature_sfig_climate_response(coefs, curve, precip, temp_values=t)
    out = tmp_path / "nature_sfig_climate_response.png"
    fig.savefig(out)
    assert out.is_file()
    assert len(fig.axes) == 3
    labels = " ".join(
        t.get_text()
        for ax in fig.axes
        for t in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels())
    )
    assert "Temperature²" in labels
    assert "Precipitation" in labels
    assert "Solar radiation" in labels
    assert "Predicted rating difference" not in fig.axes[1].get_ylabel()
    assert "Temperature-associated" in fig.axes[1].get_ylabel()
    assert "Temperature-associated" in fig.axes[2].get_ylabel()
    legend = " ".join(t.get_text() for t in fig.axes[2].get_legend().get_texts())
    assert "−1 SD precipitation" in legend
    assert "Mean precipitation" in legend
    assert "+1 SD precipitation" in legend
    assert "Low precipitation" not in legend
    assert "SSP5-8.5" not in labels
    assert "Temperature only" not in labels
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    solar = next(t for t in fig.axes[0].get_yticklabels() if t.get_text() == "Solar radiation")
    assert solar.get_window_extent(renderer).x0 >= 0.0
    assert any(len(c.get_paths()) > 0 for c in fig.axes[2].collections)


def test_coverage_figure_builds(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    from scripts.plot_nature_historical_figure import build_nature_historical_coverage_figure

    coverage = pd.DataFrame(
        {
            "year": [1995, 2000, 2001, 2005],
            "n_reviews": [12, 80, 250, 900],
            "n_pairs": [4, 12, 22, 40],
        }
    )
    fig = build_nature_historical_coverage_figure(coverage, start_year=2001)
    out = tmp_path / "coverage.png"
    fig.savefig(out)
    assert out.is_file()


def test_apply_climate_response_ignores_vintage_year_fixed_effects():
    panel = pd.DataFrame(
        {
            "pair": ["a", "b"],
            "year": [2080, 2080],
            "pair_rating_mean": [90.0, 88.0],
            "temp_anomaly": [2.0, 1.5],
            "prec_anomaly": [0.0, 0.0],
            "huss_anomaly": [0.0, 0.0],
            "rsds_anomaly": [0.0, 0.0],
        }
    )

    class _Result:
        coefficients = {
            "intercept": 0.0,
            "temp_anomaly": -0.5,
            "temp_sq": -0.2,
            "year_2016": 10.0,
        }
        year_center = 2008.0

    scored = apply_climate_response(panel, _Result())
    expected = panel["pair_rating_mean"] - 0.5 * panel["temp_anomaly"] - 0.2 * (panel["temp_anomaly"] ** 2)
    assert np.allclose(scored["pred_climate"], expected)
    assert not np.allclose(scored["pred_climate"], expected + 10.0)


def test_llm_rating_change_uses_single_baseline_year_and_run_aggregates():
    hist = pd.DataFrame(
        [
            {"country": "France", "province": "Bordeaux", "variety": "Merlot", "year": 2012, "rating_mean": 80.0, "n_reviews": 10, "pair": "France|Bordeaux|Merlot"},
            {"country": "France", "province": "Bordeaux", "variety": "Merlot", "year": 2016, "rating_mean": 90.0, "n_reviews": 10, "pair": "France|Bordeaux|Merlot"},
            {"country": "Italy", "province": "Tuscany", "variety": "Sangiovese", "year": 2016, "rating_mean": 88.0, "n_reviews": 10, "pair": "Italy|Tuscany|Sangiovese"},
        ]
    )
    # Two runs: aggregate changes should be percentiles of run totals, not mean of pair p10/p90.
    llm = pd.DataFrame(
        [
            {"country": "France", "province": "Bordeaux", "variety": "Merlot", "ssp": "ssp585", "run_index": 0, "predicted_rating": 86.0},
            {"country": "Italy", "province": "Tuscany", "variety": "Sangiovese", "ssp": "ssp585", "run_index": 0, "predicted_rating": 85.0},
            {"country": "France", "province": "Bordeaux", "variety": "Merlot", "ssp": "ssp585", "run_index": 1, "predicted_rating": 84.0},
            {"country": "Italy", "province": "Tuscany", "variety": "Sangiovese", "ssp": "ssp585", "run_index": 1, "predicted_rating": 83.0},
            {"country": "France", "province": "Bordeaux", "variety": "Merlot", "ssp": "ssp585", "run_index": 2, "predicted_rating": 88.0},
            {"country": "Italy", "province": "Tuscany", "variety": "Sangiovese", "ssp": "ssp585", "run_index": 2, "predicted_rating": 87.0},
        ]
    )
    weights = pair_fixed_weights(hist, reference_years=(2016,))
    out = llm_rating_change_to_year(llm, hist, baseline_year=2016, weights=weights)
    assert len(out) == 1
    row = out.iloc[0]
    run0 = (-4.0 + -3.0) / 2.0
    run1 = (-6.0 + -5.0) / 2.0
    run2 = (-2.0 + -1.0) / 2.0
    expected = [run0, run1, run2]
    assert round(float(row["point_change"]), 6) == round(float(np.mean(expected)), 6)
    assert round(float(row["p10_change"]), 6) == round(float(np.percentile(expected, 10)), 6)
    assert round(float(row["p90_change"]), 6) == round(float(np.percentile(expected, 90)), 6)
    assert row["interval_source"] == "aggregate_run_p10_p90"
    # Not the old incorrect average of per-pair percentile bands.
    assert float(row["point_change"]) != ((86.0 - 85.0) + (85.0 - 88.0)) / 2.0


def test_bootstrap_benchmark_pairs_baseline_and_future_coefficients():
    hist = pd.DataFrame(
        {
            "country": ["France", "France", "Italy", "Italy"],
            "province": ["Bordeaux", "Bordeaux", "Tuscany", "Tuscany"],
            "variety": ["Merlot", "Merlot", "Sangiovese", "Sangiovese"],
            "year": [2015, 2016, 2015, 2016],
            "pair_rating_mean": [90.0, 90.0, 88.0, 88.0],
            "temp_anomaly": [0.0, 0.5, 0.0, 0.4],
            "prec_anomaly": [0.0, 0.0, 0.0, 0.0],
            "huss_anomaly": [0.0, 0.0, 0.0, 0.0],
            "rsds_anomaly": [0.0, 0.0, 0.0, 0.0],
            "n_reviews": [10, 10, 10, 10],
        }
    )
    future = {
        "ssp585": pd.DataFrame(
            {
                "country": ["France", "Italy"],
                "province": ["Bordeaux", "Tuscany"],
                "variety": ["Merlot", "Sangiovese"],
                "year": [2080, 2080],
                "ssp": ["ssp585", "ssp585"],
                "pair_rating_mean": [90.0, 88.0],
                "temp_anomaly": [2.0, 1.8],
                "prec_anomaly": [0.0, 0.0],
                "huss_anomaly": [0.0, 0.0],
                "rsds_anomaly": [0.0, 0.0],
                "n_reviews": [1, 1],
            }
        )
    }
    pairs = ["France|Bordeaux|Merlot", "Italy|Tuscany|Sangiovese"]

    class _Result:
        coefficients = {"intercept": 0.0, "temp_anomaly": -1.0, "temp_sq": 0.0}
        year_center = 2010.0

    draws = pd.DataFrame(
        [
            {"draw": 0, "intercept": 0.0, "temp_anomaly": -1.0, "temp_sq": 0.0},
            {"draw": 1, "intercept": 0.0, "temp_anomaly": -2.0, "temp_sq": 0.0},
        ]
        * 8
    )
    out = bootstrap_benchmark_change_to_year(
        _Result(),
        hist,
        future,
        draws,
        pairs=pairs,
    )
    assert len(out) == 1
    # Point uses main coefficients: mean((-1*2)-(-1*0.5), (-1*1.8)-(-1*0.4)) = mean(-1.5, -1.4)
    assert round(float(out.iloc[0]["point_change"]), 6) == round((-1.5 + -1.4) / 2.0, 6)
    # With temp_anomaly=-2 draw, changes are more negative than with fixed baseline.
    assert float(out.iloc[0]["ci95_lo"]) < float(out.iloc[0]["point_change"])
    assert int(out.iloc[0]["n_pairs"]) == 2


def test_comparison_pair_universe_requires_baseline_and_prediction():
    hist = pd.DataFrame(
        [
            {"country": "France", "province": "Bordeaux", "variety": "Merlot", "year": 2016, "rating_mean": 90.0, "pair": "France|Bordeaux|Merlot"},
            {"country": "Italy", "province": "Tuscany", "variety": "Sangiovese", "year": 2015, "rating_mean": 88.0, "pair": "Italy|Tuscany|Sangiovese"},
        ]
    )
    llm = pd.DataFrame(
        [
            {"country": "France", "province": "Bordeaux", "variety": "Merlot", "ssp": "ssp585", "predicted_rating": 86.0},
            {"country": "Spain", "province": "Rioja", "variety": "Tempranillo", "ssp": "ssp585", "predicted_rating": 85.0},
        ]
    )
    pairs = comparison_pair_universe(hist, llm, baseline_year=2016)
    assert list(pairs) == ["France|Bordeaux|Merlot"]


def test_ssp_rating_change_2080_figure_legend_and_ticks(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    from scripts.plot_nature_historical_figure import (
        build_nature_ssp_rating_change_figure,
        ssp_rating_change_2080_caption,
    )

    bench = pd.DataFrame(
        [
            {"ssp": "ssp126", "point_change": -0.9, "ci95_lo": -2.0, "ci95_hi": 0.5, "n_draws": 80, "n_pairs": 32, "baseline_year": 2016},
            {"ssp": "ssp245", "point_change": -1.7, "ci95_lo": -3.2, "ci95_hi": 0.4, "n_draws": 80, "n_pairs": 32, "baseline_year": 2016},
            {"ssp": "ssp585", "point_change": -5.0, "ci95_lo": -9.0, "ci95_hi": -0.1, "n_draws": 80, "n_pairs": 32, "baseline_year": 2016},
        ]
    )
    llm = pd.DataFrame(
        [
            {"ssp": "ssp126", "point_change": -1.2, "p10_change": -2.0, "p90_change": -0.5, "n_pairs": 32, "n_runs": 5, "baseline_year": 2016, "interval_source": "aggregate_run_p10_p90"},
            {"ssp": "ssp245", "point_change": -2.1, "p10_change": -3.0, "p90_change": -1.0, "n_pairs": 32, "n_runs": 5, "baseline_year": 2016, "interval_source": "aggregate_run_p10_p90"},
            {"ssp": "ssp585", "point_change": -4.5, "p10_change": -6.0, "p90_change": -3.0, "n_pairs": 32, "n_runs": 5, "baseline_year": 2016, "interval_source": "aggregate_run_p10_p90"},
        ]
    )
    comparison = ssp_rating_change_2080_comparison(bench, llm)
    fig = build_nature_ssp_rating_change_figure(comparison)
    out = tmp_path / "nature_ssp_rating_change_2080.png"
    fig.savefig(out)
    assert out.is_file()
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["SSP1-2.6", "SSP2-4.5", "SSP5-8.5"]
    legend = " ".join(t.get_text() for t in ax.get_legend().get_texts())
    assert legend == "Historical climate-response model LLM framework"
    note = " ".join(t.get_text() for t in ax.texts)
    assert "bootstrap" not in note.lower()
    assert "2016" in ax.get_ylabel()
    caption = ssp_rating_change_2080_caption(comparison)
    assert "32 region×variety combinations" in caption
    assert "vintage-year fixed effects" in caption
    assert "10th–90th percentiles" in caption
