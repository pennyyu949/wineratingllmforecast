from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts import plot_nature_rating_change_figure as nature_fig


def _artifact(*, baseline: float, predictions: dict[str, float]) -> dict:
    return {
        "structurer": {
            "yearly_series": [
                {"year": 2016, "rating_mean": baseline - 1.0, "n_samples": 1},
                {"year": 2020, "rating_mean": baseline, "n_samples": 3},
            ]
        },
        "meteorologist_runs": [
            {
                "ssp": ssp,
                "predictions": [
                    {"year": 2080, "predicted_rating": rating, "growth_suitability": 0.7}
                ],
            }
            for ssp, rating in predictions.items()
        ],
    }


def test_build_rating_change_frame_uses_dashboard_scope_and_recent_baseline(
    tmp_path: Path,
    monkeypatch,
):
    cab_path = tmp_path / "cab.json"
    pinot_path = tmp_path / "pinot.json"
    skipped_path = tmp_path / "skipped.json"
    for path in (cab_path, pinot_path, skipped_path):
        path.write_text("{}", encoding="utf-8")

    idx = pd.DataFrame(
        [
            {
                "country": "US",
                "province": "California",
                "variety": "Cabernet Sauvignon",
                "n_samples": 100,
                "has_artifact": True,
                "artifact_path": str(cab_path),
            },
            {
                "country": "US",
                "province": "California",
                "variety": "Pinot Noir",
                "n_samples": 300,
                "has_artifact": True,
                "artifact_path": str(pinot_path),
            },
            {
                "country": "US",
                "province": "Oregon",
                "variety": "Pinot Noir",
                "n_samples": 500,
                "has_artifact": False,
                "artifact_path": str(skipped_path),
            },
        ]
    )
    geo = idx[["country", "province", "variety", "n_samples", "has_artifact"]].copy()
    geo["lat"] = [38.5, 38.5, 44.0]
    geo["lon"] = [-122.3, -122.3, -120.5]
    monkeypatch.setattr(nature_fig, "catalog_geo_frame", lambda _idx: geo)

    artifacts = {
        cab_path: _artifact(
            baseline=90.0,
            predictions={"ssp126": 91.0, "ssp245": 90.5, "ssp585": 88.0},
        ),
        pinot_path: _artifact(
            baseline=86.0,
            predictions={"ssp126": 86.5, "ssp245": 85.0, "ssp585": 84.0},
        ),
    }
    changes = nature_fig.build_rating_change_frame(
        idx,
        base=tmp_path,
        artifact_loader=lambda path: artifacts[path],
    )

    assert len(changes) == 6
    assert set(changes["ssp"]) == {"ssp126", "ssp245", "ssp585"}
    assert set(changes["province"]) == {"California"}
    cab_585 = changes[
        changes["variety"].eq("Cabernet Sauvignon") & changes["ssp"].eq("ssp585")
    ].iloc[0]
    assert cab_585["historical_recent_rating"] == 89.75
    assert cab_585["predicted_rating_2080"] == 88.0
    assert cab_585["delta_rating"] == -1.75
    assert round(cab_585["percent_change"], 4) == round(-1.75 / 89.75 * 100.0, 4)


def test_aggregate_province_changes_weights_same_province_varieties():
    changes = pd.DataFrame(
        [
            {
                "country": "US",
                "province": "California",
                "ssp": "ssp585",
                "delta_rating": 2.0,
                "percent_change": 2.0 / 90.0 * 100.0,
                "percent_change_p10": -1.0,
                "percent_change_p90": 3.0,
                "historical_recent_rating": 90.0,
                "predicted_rating_2080": 92.0,
                "n_samples": 100,
                "lat": 38.5,
                "lon": -122.3,
                "variety": "Cabernet Sauvignon",
            },
            {
                "country": "US",
                "province": "California",
                "ssp": "ssp585",
                "delta_rating": -1.0,
                "percent_change": -1.0 / 86.0 * 100.0,
                "percent_change_p10": -4.0,
                "percent_change_p90": -2.0,
                "historical_recent_rating": 86.0,
                "predicted_rating_2080": 85.0,
                "n_samples": 300,
                "lat": 38.5,
                "lon": -122.3,
                "variety": "Pinot Noir",
            },
        ]
    )

    out = nature_fig.aggregate_province_changes(changes)

    assert len(out) == 1
    row = out.iloc[0]
    assert row["n_samples"] == 400
    assert row["n_slices"] == 2
    assert row["delta_rating"] == -0.25
    expected_pct = ((2.0 / 90.0 * 100.0) * 100 + (-1.0 / 86.0 * 100.0) * 300) / 400
    assert round(row["percent_change"], 4) == round(expected_pct, 4)
    assert round(row["percent_change_p90"], 4) == round((3.0 * 100 + -2.0 * 300) / 400, 4)
    assert bool(row["run_consistency_high"])
    assert row["historical_recent_rating"] == 87.0
    assert row["predicted_rating_2080"] == 86.75


def test_aggregate_province_changes_merges_chile_central_valley_provinces():
    changes = pd.DataFrame(
        [
            {
                "country": "Chile",
                "province": "Maipo Valley",
                "ssp": "ssp585",
                "delta_rating": -8.0,
                "percent_change": -8.0 / 90.0 * 100.0,
                "percent_change_p10": -10.0,
                "percent_change_p90": -6.0,
                "historical_recent_rating": 90.0,
                "predicted_rating_2080": 82.0,
                "n_samples": 400,
                "lat": -33.68,
                "lon": -70.61,
                "variety": "Cabernet Sauvignon",
            },
            {
                "country": "Chile",
                "province": "Colchagua Valley",
                "ssp": "ssp585",
                "delta_rating": -6.0,
                "percent_change": -6.0 / 88.0 * 100.0,
                "percent_change_p10": -8.0,
                "percent_change_p90": -4.0,
                "historical_recent_rating": 88.0,
                "predicted_rating_2080": 82.0,
                "n_samples": 600,
                "lat": -34.48,
                "lon": -71.24,
                "variety": "Carmenère",
            },
            {
                "country": "Chile",
                "province": "Casablanca Valley",
                "ssp": "ssp585",
                "delta_rating": -2.0,
                "percent_change": -2.0 / 87.0 * 100.0,
                "percent_change_p10": -3.0,
                "percent_change_p90": -1.0,
                "historical_recent_rating": 87.0,
                "predicted_rating_2080": 85.0,
                "n_samples": 400,
                "lat": -33.4,
                "lon": -71.41,
                "variety": "Pinot Noir",
            },
        ]
    )

    out = nature_fig.aggregate_province_changes(changes)

    assert len(out) == 2
    assert set(out["province"]) == {"Central Valley", "Casablanca Valley"}
    central = out.loc[out["province"].eq("Central Valley")].iloc[0]
    assert central["n_samples"] == 1000
    assert central["n_slices"] == 2
    assert central["varieties"] == "Cabernet Sauvignon, Carmenère"
    expected_delta = (-8.0 * 400 + -6.0 * 600) / 1000
    assert round(central["delta_rating"], 4) == round(expected_delta, 4)


def test_changes_for_growing_region_merges_chile_inland_provinces():
    changes = pd.DataFrame(
        [
            {
                "country": "Chile",
                "province": "Maipo Valley",
                "ssp": "ssp585",
                "variety": "Cabernet Sauvignon",
                "delta_rating": -8.0,
            },
            {
                "country": "Chile",
                "province": "Colchagua Valley",
                "ssp": "ssp585",
                "variety": "Carmenère",
                "delta_rating": -6.0,
            },
            {
                "country": "Chile",
                "province": "Casablanca Valley",
                "ssp": "ssp585",
                "variety": "Pinot Noir",
                "delta_rating": -2.0,
            },
        ]
    )

    central = nature_fig._changes_for_growing_region(
        changes,
        country="Chile",
        growing_region="Central Valley",
    )

    assert len(central) == 2
    assert set(central["province"]) == {"Maipo Valley", "Colchagua Valley"}


def test_augment_timeseries_with_validation_2425_adds_actuals_and_forecasts(
    tmp_path: Path,
    monkeypatch,
):
    actual_csv = tmp_path / "validation_blind_2425.csv"
    actual_csv.write_text(
        "\n".join(
            [
                "country,province,variety,year,ssp,n_reviews,actual_mean",
                "US,California,Cabernet Sauvignon,2024,ssp126,20,89.0",
                "US,California,Cabernet Sauvignon,2024,ssp245,20,89.0",
                "US,California,Cabernet Sauvignon,2025,ssp126,20,90.0",
            ]
        ),
        encoding="utf-8",
    )
    historical = pd.DataFrame(
        [
            {"year": 2020, "rating": 88.0, "n_samples": 10},
            {"year": 2024, "rating": 87.0, "n_samples": 10},
        ]
    )
    forecast = pd.DataFrame(
        [
            {"year": 2024, "ssp": "ssp126", "rating": 86.0, "n_samples": 10},
            {"year": 2030, "ssp": "ssp126", "rating": 85.0, "n_samples": 10},
        ]
    )
    val_historical = pd.DataFrame(
        [
            {"year": 2024, "rating": 89.0, "n_samples": 20},
            {"year": 2025, "rating": 90.0, "n_samples": 20},
        ]
    )
    val_forecast = pd.DataFrame(
        [
            {"year": 2024, "ssp": "ssp126", "rating": 88.5, "n_samples": 20},
            {"year": 2025, "ssp": "ssp126", "rating": 89.5, "n_samples": 20},
        ]
    )
    monkeypatch.setattr(nature_fig, "index_artifacts", lambda _root: pd.DataFrame({"artifact": ["x"]}))
    monkeypatch.setattr(
        nature_fig,
        "build_auxiliary_panel_frames",
        lambda _idx, base=None: (val_historical, val_forecast, pd.DataFrame()),
    )

    out_hist, out_forecast = nature_fig.augment_timeseries_with_validation_2425(
        historical,
        forecast,
        validation_dir=tmp_path,
        validation_actual_csv=actual_csv,
    )

    assert set(out_hist.loc[out_hist["year"].isin([2024, 2025]), "rating"]) == {89.0, 90.0}
    assert set(out_forecast.loc[out_forecast["year"].isin([2024, 2025]), "rating"]) == {88.5, 89.5}
    assert 2030 in set(out_forecast["year"])


def test_jitter_same_region_variety_points_spreads_duplicates_only():
    changes = pd.DataFrame(
        [
            {
                "country": "US",
                "province": "California",
                "ssp": "ssp585",
                "variety": "Cabernet Sauvignon",
                "lat": 38.5,
                "lon": -122.3,
            },
            {
                "country": "US",
                "province": "California",
                "ssp": "ssp585",
                "variety": "Pinot Noir",
                "lat": 38.5,
                "lon": -122.3,
            },
            {
                "country": "US",
                "province": "Oregon",
                "ssp": "ssp585",
                "variety": "Pinot Noir",
                "lat": 44.0,
                "lon": -120.5,
            },
        ]
    )

    out = nature_fig.jitter_same_region_variety_points(changes, radius_deg=0.25)
    california = out.loc[out["province"].eq("California")]
    oregon = out.loc[out["province"].eq("Oregon")].iloc[0]

    assert len(set(zip(california["lon_jitter"], california["lat_jitter"]))) == 2
    assert oregon["lon_jitter"] == oregon["lon"]
    assert oregon["lat_jitter"] == oregon["lat"]


def test_auto_extent_from_points_covers_selected_countries_with_padding():
    data = pd.DataFrame(
        [
            {"country": "Portugal", "lon_jitter": -9.2, "lat_jitter": 38.5},
            {"country": "Austria", "lon_jitter": 16.9, "lat_jitter": 47.8},
            {"country": "US", "lon_jitter": -122.0, "lat_jitter": 38.0},
        ]
    )

    extent = nature_fig._auto_extent_from_points(
        data,
        countries=frozenset({"Portugal", "Austria"}),
        lon_col="lon_jitter",
        lat_col="lat_jitter",
        lon_pad=1.0,
        lat_pad=1.0,
        fallback=(0.0, 1.0, 0.0, 1.0),
    )

    assert extent == (-10.2, 17.9, 37.5, 48.8)


def test_sample_density_cloud_points_scales_with_n_samples():
    data = pd.DataFrame(
        [
            {
                "country": "A",
                "province": "Low",
                "variety": "Cabernet Sauvignon",
                "ssp": "ssp585",
                "lon_jitter": 1.0,
                "lat_jitter": 2.0,
                "n_samples": 10,
            },
            {
                "country": "A",
                "province": "High",
                "variety": "Pinot Noir",
                "ssp": "ssp585",
                "lon_jitter": 3.0,
                "lat_jitter": 4.0,
                "n_samples": 1000,
            },
        ]
    )

    low = nature_fig.sample_density_cloud_points(
        data.iloc[[0]],
        sample_range=(10, 1000),
        lon_col="lon_jitter",
        lat_col="lat_jitter",
    )
    high = nature_fig.sample_density_cloud_points(
        data.iloc[[1]],
        sample_range=(10, 1000),
        lon_col="lon_jitter",
        lat_col="lat_jitter",
    )

    assert len(high) > len(low)
    assert {"lon", "lat"}.issubset(high.columns)


def test_sample_legend_values_returns_fixed_reference_sizes():
    values = nature_fig._sample_legend_values((12, 500))
    assert values == [10, 100, 1000]


def test_percent_change_facecolor_uses_discrete_loss_bins():
    norm = nature_fig._negative_change_norm(pd.Series([-18.0, -2.0]))
    cmap = nature_fig._negative_change_cmap()
    mild = nature_fig._percent_change_facecolor(-2.0, norm=norm, cmap=cmap)
    severe = nature_fig._percent_change_facecolor(-18.0, norm=norm, cmap=cmap)
    assert severe == nature_fig.mcolors.to_rgb("#4a0d0d")
    assert mild == nature_fig.mcolors.to_rgb("#FAECE7")


def test_prediction_reasoning_groups_uses_artifact_key_factor_labels():
    prediction = {
        "key_factors": [
            {"factor": "Extreme heat events", "description": "Heat stress reduces quality."},
            {"factor": "Irrigation adaptation", "description": "Management can offset warming."},
            {"variable": "soil_moisture_deficit", "impact": "negative"},
            {"factor": "GS temp", "description": "Extreme temperature caused heat stress."},
            {"factor": "Growing-season temperature", "description": "Warmer temperature accelerated ripening."},
            {"factor": "GS huss"},
            {"factor": "Humidity"},
            {"factor": "Future trend"},
            {"factor": "Phenolic complexity", "description": "Phenolic complexity declined."},
        ]
    }
    assert nature_fig._prediction_reasoning_groups(prediction) == {
        ("Extreme heat events", "Extreme heat events", "Heat stress reduces quality."),
        ("Future trend", "Temperature", ""),
        ("Growing-season temperature", "Temperature", "Warmer temperature accelerated ripening."),
        ("GS huss", "Humidity", ""),
        ("GS temp", "Temperature", "Extreme temperature caused heat stress."),
        ("Humidity", "Humidity", ""),
        ("Irrigation adaptation", "Irrigation adaptation", "Management can offset warming."),
        ("Phenolic complexity", "Phenolic change", "Phenolic complexity declined."),
        ("Soil moisture deficit", "Soil moisture deficit", "negative"),
    }
    assert nature_fig._temperature_mechanism_label("Extreme temperature caused heat stress.") == (
        "extreme heat / heat stress"
    )
    assert nature_fig._temperature_mechanism_label("Warmer temperature accelerated ripening.") == (
        "accelerated ripening"
    )
    assert nature_fig._factor_mechanism_label("Precipitation", "Low rainfall increased water stress.") == (
        "water stress / drought"
    )
    assert nature_fig._factor_mechanism_label("Humidity", "High humidity exacerbated disease risks.") == (
        "disease risk"
    )
    assert nature_fig._factor_mechanism_label("Phenolic change", "Phenolic complexity declined.") == (
        "phenolic complexity"
    )

    no_structured_factors = {
        "reasoning": "Dry soils and drought increase water stress during ripening.",
        "key_factors": [],
    }
    assert nature_fig._prediction_reasoning_groups(no_structured_factors) == set()


def test_regional_province_data_matches_main_map_aggregation():
    province = pd.DataFrame(
        [
            {
                "country": "France",
                "province": "Bordeaux",
                "ssp": "ssp585",
                "n_samples": 165,
                "percent_change": -10.0,
                "lat": 45.0,
                "lon": -1.0,
            },
            {
                "country": "US",
                "province": "California",
                "ssp": "ssp585",
                "n_samples": 200,
                "percent_change": -5.0,
                "lat": 38.5,
                "lon": -122.3,
            },
        ]
    )
    eu = nature_fig._regional_province_data(province, name="Europe", ssp="ssp585")
    assert len(eu) == 1
    assert int(eu.iloc[0]["n_samples"]) == 165


def test_nature_analysis_a_future_figure_drops_pre_2020_history(tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    historical = pd.DataFrame(
        [
            {"year": 1985, "rating": 82.0, "temperature_c": 17.0, "n_samples": 10},
            {"year": 2020, "rating": 89.5, "temperature_c": 19.0, "n_samples": 20},
        ]
    )
    forecast_rows = []
    for ssp, rating0, temp0 in (("ssp126", 88.5, 19.4), ("ssp245", 87.2, 20.2), ("ssp585", 84.0, 22.5)):
        for year, drop, warm in ((2030, 0.3, 0.4), (2050, 1.1, 1.2), (2080, 2.2, 2.8)):
            forecast_rows.append(
                {
                    "ssp": ssp,
                    "year": year,
                    "rating": rating0 - drop,
                    "temperature_c": temp0 + warm,
                    "n_samples": 20,
                }
            )
    fig = nature_fig.build_nature_analysis_a_future_figure(historical, pd.DataFrame(forecast_rows))
    out = tmp_path / "nature_analysis_a.png"
    fig.savefig(out)
    assert out.is_file()
    width, height = fig.get_size_inches()
    assert abs(width - nature_fig.ANALYSIS_A_FUTURE_FIGSIZE[0]) < 1e-6
    assert abs(height - nature_fig.ANALYSIS_A_FUTURE_FIGSIZE[1]) < 1e-6
    assert width > height
    ax = fig.axes[0]
    xlim = ax.get_xlim()
    assert xlim[0] >= 2029.0
    assert 2080.0 <= xlim[1] <= 2085.0
    labels = " ".join(t.get_text() for t in ax.texts if t.get_visible())
    legend = " ".join(t.get_text() for t in ax.get_legend().get_texts())
    assert "Acceptable" in labels and "Good" in labels and "Very Good" in labels
    assert "Wine rating" in legend and "Temperature" in legend
    assert "SSP5-8.5" in legend
    assert "Historical trend" not in legend
    assert "Observed" not in labels
    assert "Temporal trajectories" not in labels
    assert not ax.get_title()
    assert ax.get_ylabel() == "Mean wine rating (points)"
    assert float(ax.yaxis.label.get_position()[0]) > -0.40
    fig.canvas.draw()
    ylabel_disp = ax.yaxis.label.get_window_extent(fig.canvas.get_renderer())
    assert ylabel_disp.x0 >= 0.0
    assert ylabel_disp.x1 < ax.get_window_extent(fig.canvas.get_renderer()).x0
    ax_bb = ax.get_window_extent(fig.canvas.get_renderer())
    assert ax_bb.width > ax_bb.height
    leg_bb = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
    assert ax.get_legend() is not None
    assert ax.get_legend()._loc == 2  # upper left
    assert leg_bb.x1 < ax_bb.x0 + 0.45 * ax_bb.width
    assert any("Growing-season temperature" in a.get_ylabel() for a in fig.axes)
    rating_styles = {line.get_linestyle() for line in ax.lines if len(line.get_xdata()) > 1}
    assert "-" in rating_styles
    assert not any(line.get_linestyle() == ":" for line in ax.lines if len(line.get_xdata()) > 1)
    temp_ax = fig.axes[1]
    temp_styles = {line.get_linestyle() for line in temp_ax.lines if len(line.get_xdata()) > 1}
    assert ":" in temp_styles


def test_nature_analysis_bcd_figure_relabels_horizontal_panels(tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    regions = [
        ("US", "California"),
        ("France", "Bordeaux"),
        ("Italy", "Tuscany"),
        ("Spain", "Rioja"),
        ("Chile", "Maipo Valley"),
    ]
    change_rows = []
    driver_rows = []
    for i, (country, province) in enumerate(regions):
        for ssp, drop, warm in (("ssp126", 0.4, 1.0), ("ssp245", 1.5, 2.2), ("ssp585", 3.0 + i, 4.0)):
            change_rows.append(
                {
                    "country": country,
                    "province": province,
                    "variety": "Cabernet Sauvignon",
                    "ssp": ssp,
                    "delta_rating": -drop,
                    "percent_change": -drop,
                    "historical_recent_rating": 88.0,
                    "predicted_rating_2080": 88.0 - drop,
                    "n_samples": 80 + 10 * i,
                }
            )
            driver_rows.append(
                {
                    "country": country,
                    "province": province,
                    "variety": "Cabernet Sauvignon",
                    "ssp": ssp,
                    "delta_temp_c": warm,
                    "delta_rating": -drop,
                    "n_samples": 80 + 10 * i,
                }
            )
    changes = pd.DataFrame(change_rows)
    factors = pd.DataFrame(
        [
            {"factor_group": "Temperature", "factor_mechanism": "extreme heat / heat stress"},
            {"factor_group": "Temperature", "factor_mechanism": "over-ripening / sugar"},
            {"factor_group": "Precipitation", "factor_mechanism": "water stress / drought"},
            {"factor_group": "Humidity", "factor_mechanism": "disease pressure"},
            {"factor_group": "Solar radiation", "factor_mechanism": "sun exposure stress"},
        ]
        * 8
    )
    fig = nature_fig.build_nature_analysis_bcd_figure(
        changes,
        changes,
        driver=pd.DataFrame(driver_rows),
        factors=factors,
    )
    out = tmp_path / "nature_analysis_bcd.png"
    fig.savefig(out)
    assert out.is_file()
    letters = [t.get_text() for ax in fig.axes for t in ax.texts if t.get_text() in {"a", "b", "c", "d"}]
    assert letters == ["a", "b", "c"]
    assert fig.axes[0].get_xlabel() == "Change in wine rating (points)"
    assert "Warming from recent historical baseline" in fig.axes[1].get_xlabel()
    assert "Raw reasoning mentions" in fig.axes[2].get_xlabel()
    width, height = fig.get_size_inches()
    assert width > height
    assert sum(1 for ax in fig.axes if ax.get_xlabel()) == 3
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ytick_left = min(t.get_window_extent(renderer).x0 for t in fig.axes[0].get_yticklabels() if t.get_text())
    assert ytick_left >= 0.0
    assert fig.axes[2].get_position().x0 - fig.axes[1].get_position().x1 > 0.06


