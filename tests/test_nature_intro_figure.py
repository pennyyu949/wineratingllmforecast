from pathlib import Path

import pandas as pd

from scripts.plot_nature_intro_figure import (
    _dominant_variety_region_frame,
    _europe_extent_from_regions,
    _historical_hot_cool_rating_frame,
    _variety_coverage_frame,
    load_global_rating_by_year,
    load_wine_production,
)


def test_load_wine_production_uses_latest_country_rows(tmp_path: Path) -> None:
    csv = tmp_path / "wine-production.csv"
    pd.DataFrame(
        [
            {"Entity": "Europe", "Code": "OWID_EUR", "Year": 2023, "Wine - Production (tonnes)": 10_000_000},
            {"Entity": "France", "Code": "FRA", "Year": 2022, "Wine - Production (tonnes)": 4_000_000},
            {"Entity": "France", "Code": "FRA", "Year": 2023, "Wine - Production (tonnes)": 4_700_000},
            {"Entity": "Italy", "Code": "ITA", "Year": 2023, "Wine - Production (tonnes)": 4_200_000},
            {"Entity": "Missing code", "Code": "", "Year": 2023, "Wine - Production (tonnes)": 100},
        ]
    ).to_csv(csv, index=False)

    result = load_wine_production(csv)

    assert result["year"].eq(2023).all()
    assert set(result["iso_a3"]) == {"FRA", "ITA"}
    assert result.iloc[0]["country"] == "France"
    assert result.iloc[0]["production_1000hl"] == 4_700_000


def test_load_wine_production_reads_oiv_workbook(tmp_path: Path) -> None:
    xlsx = tmp_path / "OIVproduction.xlsx"
    pd.DataFrame(
        [
            {"Continent": "Global", "Region/Country": "Global", "Product": "Wine", "Variable": "Production", "Year": 2025, "Unit": "1000 hl", "Quantity": 226_706},
            {"Continent": "Europe", "Region/Country": "Italy", "Product": "Wine", "Variable": "Production", "Year": 2025, "Unit": "1000 hl", "Quantity": 44_384},
            {"Continent": "Europe", "Region/Country": "France", "Product": "Wine", "Variable": "Production", "Year": 2025, "Unit": "1000 hl", "Quantity": 36_079},
            {"Continent": "Europe", "Region/Country": "France", "Product": "Wine", "Variable": "Production", "Year": 2024, "Unit": "1000 hl", "Quantity": 37_000},
        ]
    ).to_excel(xlsx, index=False)

    result = load_wine_production(xlsx)

    assert result["year"].eq(2025).all()
    assert result["country"].tolist() == ["Italy", "France"]
    assert result.iloc[0]["production_1000hl"] == 44_384
    assert result.iloc[0]["unit"] == "1000 hl"


def test_load_global_rating_by_year_parses_required_columns(tmp_path: Path) -> None:
    csv = tmp_path / "global-rating.csv"
    pd.DataFrame(
        [
            {"Year": "2020", "n_samples": "12", "mean_rating": "89.5"},
            {"Year": "bad", "n_samples": "8", "mean_rating": "88.0"},
        ]
    ).to_csv(csv, index=False)

    result = load_global_rating_by_year(csv)

    assert result["Year"].tolist() == [2020]
    assert result["n_samples"].tolist() == [12]
    assert result["mean_rating"].tolist() == [89.5]


def test_historical_hot_cool_rating_frame_uses_within_pair_temperature_anomaly() -> None:
    historical = pd.DataFrame(
        [
            {"country": "A", "province": "Warm", "variety": "Cabernet", "temperature_c": 20, "rating": 90, "n_samples": 1},
            {"country": "A", "province": "Warm", "variety": "Cabernet", "temperature_c": 21, "rating": 89, "n_samples": 1},
            {"country": "A", "province": "Warm", "variety": "Cabernet", "temperature_c": 22, "rating": 88, "n_samples": 1},
            {"country": "B", "province": "Cool", "variety": "Pinot", "temperature_c": 10, "rating": 93, "n_samples": 1},
            {"country": "B", "province": "Cool", "variety": "Pinot", "temperature_c": 11, "rating": 92, "n_samples": 1},
            {"country": "B", "province": "Cool", "variety": "Pinot", "temperature_c": 12, "rating": 91, "n_samples": 1},
        ]
    )

    result = _historical_hot_cool_rating_frame(historical)

    grouped = result.groupby(["province", "thermal_group"])["rating"].mean().to_dict()
    assert grouped[("Warm", "Cooler years")] == 90
    assert grouped[("Warm", "Hotter years")] == 88
    assert grouped[("Cool", "Cooler years")] == 93
    assert grouped[("Cool", "Hotter years")] == 91
    assert result["temp_anomaly"].min() < 0
    assert result["temp_anomaly"].max() > 0


def test_dominant_variety_region_frame_selects_largest_sample_variety() -> None:
    regions = pd.DataFrame(
        [
            {"country": "A", "province": "North", "n_samples": 15, "lat": 1.0, "lon": 2.0},
        ]
    )
    composition = pd.DataFrame(
        [
            {"country": "A", "province": "North", "variety_group": "Pinot Noir", "n_samples": 5},
            {"country": "A", "province": "North", "variety_group": "Cabernet Sauvignon", "n_samples": 10},
        ]
    )

    result = _dominant_variety_region_frame(regions, composition)

    assert result.iloc[0]["dominant_variety"] == "Cabernet Sauvignon"
    assert result.iloc[0]["dominant_samples"] == 10


def test_variety_coverage_frame_counts_regions_and_samples() -> None:
    composition = pd.DataFrame(
        [
            {"country": "A", "province": "North", "variety_group": "Pinot Noir", "n_samples": 5},
            {"country": "A", "province": "South", "variety_group": "Pinot Noir", "n_samples": 7},
            {"country": "B", "province": "West", "variety_group": "Cabernet Sauvignon", "n_samples": 10},
        ]
    )

    result = _variety_coverage_frame(composition)
    pinot = result.loc[result["variety_group"].eq("Pinot Noir")].iloc[0]

    assert pinot["n_regions"] == 2
    assert pinot["n_samples"] == 12


def test_europe_extent_from_regions_covers_selected_europe_points() -> None:
    regions = pd.DataFrame(
        [
            {"country": "Portugal", "province": "Lisboa", "lat": 38.72, "lon": -9.14},
            {"country": "Austria", "province": "Burgenland", "lat": 47.80, "lon": 16.85},
            {"country": "Italy", "province": "Sicily", "lat": 37.50, "lon": 14.02},
            {"country": "Argentina", "province": "Mendoza", "lat": -33.08, "lon": -68.83},
        ]
    )

    west, east, south, north = _europe_extent_from_regions(regions)

    assert west < -9.14
    assert east > 16.85
    assert south < 37.50
    assert north > 47.80


def test_publication_region_points_merges_chile_central_valley() -> None:
    from scripts.plot_nature_intro_figure import _publication_region_points

    regions = pd.DataFrame(
        [
            {"country": "Chile", "province": "Maipo Valley", "n_samples": 10, "lat": -33.7, "lon": -70.8},
            {"country": "Chile", "province": "Colchagua Valley", "n_samples": 20, "lat": -34.6, "lon": -71.4},
            {"country": "France", "province": "Bordeaux", "n_samples": 50, "lat": 44.8, "lon": -0.6},
        ]
    )
    out = _publication_region_points(regions)
    chile = out.loc[out["country"].eq("Chile")].iloc[0]
    assert len(out) == 2
    assert chile["province"] == "Central Valley"
    assert chile["n_samples"] == 30


def test_nature_intro_figure_a_is_flatter_production_bars(tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from scripts.plot_nature_intro_figure import INTRO_A_FIGSIZE, build_nature_intro_figure_a

    fig = build_nature_intro_figure_a()
    width, height = fig.get_size_inches()
    assert (width, height) == INTRO_A_FIGSIZE
    assert 1.8 < width / height < 2.4
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Red wine production (Mhl)"
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[0] == "South Africa"
    assert labels[-1] == "Italy"
    assert len(ax.patches) == 10
    assert not ax.get_title()
    letters = [t.get_text() for t in ax.texts if t.get_text() in {"a", "b"}]
    assert letters == []
    out = tmp_path / "nature_intro_a.png"
    fig.savefig(out)
    assert out.is_file()


def test_framework_region_reviews_figure_uses_regions_and_review_counts(tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from scripts.plot_nature_intro_figure import build_framework_region_reviews_figure

    changes = pd.DataFrame(
        [
            {"country": "US", "province": "California", "variety": "Cabernet Sauvignon", "n_samples": 800, "lat": 38.5, "lon": -122.3},
            {"country": "France", "province": "Bordeaux", "variety": "Pinot Noir", "n_samples": 400, "lat": 44.8, "lon": -0.6},
            {"country": "Chile", "province": "Maipo Valley", "variety": "Cabernet Sauvignon", "n_samples": 50, "lat": -33.7, "lon": -70.8},
            {"country": "Italy", "province": "Tuscany", "variety": "Sangiovese", "n_samples": 90, "lat": 43.4, "lon": 11.3},
        ]
    )
    fig = build_framework_region_reviews_figure(changes)
    assert fig.get_size_inches()[0] > fig.get_size_inches()[1]
    out = tmp_path / "framework_b.png"
    fig.savefig(out)
    assert out.is_file()
    ax = fig.axes[0]
    assert ax.get_xlabel() == "Reviews"
    assert ax.get_ylabel() == "Grape variety or blend"
    assert float(ax.yaxis.label.get_position()[0]) > -0.20
    labels = " ".join(t.get_text().replace("\n", " ") for t in ax.get_yticklabels())
    assert "Cabernet Sauvignon" in labels
    assert "Pinot Noir" in labels
    bar_text = " ".join(t.get_text() for t in ax.texts)
    assert "1 region" in bar_text
    assert "2 regions" in bar_text
    assert "Samples" not in ax.get_xlabel()


def test_framework_story_figure_uses_three_by_three_layout(tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np
    from scripts.plot_nature_intro_figure import build_framework_story_figure
    from wineclimate.experiment.historical import fig1_climate_novelty_trajectory, fig1_historical_changes

    changes = pd.DataFrame(
        [
            {"country": "US", "province": "California", "variety": "Cabernet Sauvignon", "n_samples": 800, "lat": 38.5, "lon": -122.3},
            {"country": "France", "province": "Bordeaux", "variety": "Bordeaux-style Red Blend", "n_samples": 400, "lat": 44.8, "lon": -0.6},
            {"country": "Chile", "province": "Maipo Valley", "variety": "Cabernet Sauvignon", "n_samples": 120, "lat": -33.7, "lon": -70.8},
            {"country": "Australia", "province": "South Australia", "variety": "Shiraz", "n_samples": 90, "lat": -34.9, "lon": 138.6},
        ]
    )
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
    hist_changes = fig1_historical_changes(index, climate)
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
    historical = pd.DataFrame(
        {
            "country": ["US"] * 3,
            "province": ["California"] * 3,
            "variety": ["Cabernet Sauvignon"] * 3,
            "year": [2018, 2019, 2020],
            "rating": [88.4, 88.6, 88.8],
            "temperature_c": [18.8, 19.0, 19.1],
            "n_samples": [40, 42, 44],
        }
    )
    years = [2030, 2040, 2050, 2060, 2070, 2080]
    forecast_rows = []
    for ssp, drop, t0 in (("ssp126", 0.4, 19.4), ("ssp245", 1.2, 20.2), ("ssp585", 3.8, 22.0)):
        for i, year in enumerate(years):
            forecast_rows.append(
                {
                    "country": "US",
                    "province": "California",
                    "variety": "Cabernet Sauvignon",
                    "ssp": ssp,
                    "year": year,
                    "rating": 88.8 - drop * (i + 1) / 6.0,
                    "temperature_c": t0 + 0.4 * i,
                    "n_samples": 44,
                }
            )
    forecast = pd.DataFrame(forecast_rows)

    fig = build_framework_story_figure(changes, hist_changes, novelty, historical, forecast)
    out = tmp_path / "framework.png"
    fig.savefig(out)
    assert out.is_file()

    letters = [t.get_text() for ax in fig.axes for t in ax.texts if t.get_text() in {"a", "b", "c", "d"}]
    assert letters == ["a", "b", "c", "d"] or set(letters) >= {"a", "b", "c", "d"}
    all_text = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    assert "Mahalanobis" in all_text
    assert "two hemispheres" in all_text or "wine-producing regions" in all_text
    assert "Very Good" in all_text or "Good" in all_text
    assert "Historical trend" not in all_text
    assert fig.axes[1].get_ylabel() == "Rating change (points)"
    assert "Outside historical climate range" in fig.axes[2].get_ylabel()
    assert fig.axes[3].get_xlim()[0] >= 2016
    legend_b = " ".join(t.get_text().replace("\n", " ") for t in fig.axes[1].get_legend().get_texts())
    assert "Raw mean" in legend_b
    map_scatter = None
    for coll in fig.axes[0].collections:
        offsets = getattr(coll, "get_offsets", lambda: [])()
        if getattr(offsets, "__len__", lambda: 0)() >= 4:
            map_scatter = coll
            break
    assert map_scatter is not None
    map_colors = map_scatter.get_facecolors()
    unique = {(round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3)) for c in map_colors}
    assert len(unique) == 1
