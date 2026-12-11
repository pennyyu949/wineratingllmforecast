import math
from pathlib import Path

import pandas as pd

import scripts.plot_nature_variety_figure as nature_variety
from scripts.plot_nature_variety_figure import (
    HISTORICAL_PERIOD_LABEL,
    aligned_panel_varieties,
    build_historical_province_variety_frame,
    build_province_adaptation_frame,
    build_slice_flow_frame,
    build_slice_shift_frame,
    build_variety_sankey_links,
    build_variety_sensitivity_frame,
    build_variety_suitability_matrix,
    attach_catalog_growing_regions,
    build_variety_growing_regions_from_catalog,
    default_experiment_catalog_csv,
    build_variety_shift_frame,
    sankey_variety_order,
    classify_adapted_suitability,
)
from wineclimate.ssp_labels import ssp_display_name


def test_build_variety_sensitivity_frame_weights_rating_slope_by_variety_group() -> None:
    driver = pd.DataFrame(
        [
            {"variety": "Cabernet Sauvignon", "delta_rating": -4.0, "delta_temp_c": 2.0, "n_samples": 100},
            {"variety": "Cabernet Sauvignon", "delta_rating": -3.0, "delta_temp_c": 1.0, "n_samples": 50},
            {"variety": "Syrah", "delta_rating": -2.0, "delta_temp_c": 2.0, "n_samples": 30},
            {"variety": "Shiraz", "delta_rating": -1.0, "delta_temp_c": 2.0, "n_samples": 10},
            {"variety": "Noise", "delta_rating": -9.0, "delta_temp_c": 0.01, "n_samples": 999},
        ]
    )

    result = build_variety_sensitivity_frame(driver)

    by_variety = result.set_index("variety")
    assert list(result["variety"]) == ["Cabernet Sauvignon", "Syrah"]
    assert math.isclose(by_variety.loc["Cabernet Sauvignon", "sensitivity"], -7 / 3)
    assert math.isclose(by_variety.loc["Syrah", "sensitivity"], -0.875)
    assert by_variety.loc["Syrah", "n_samples"] == 40


def test_build_variety_sensitivity_frame_does_not_embed_growing_regions() -> None:
    driver = pd.DataFrame(
        [
            {
                "variety": "Pinot Noir",
                "province": "Burgundy",
                "delta_rating": -4.0,
                "delta_temp_c": 2.0,
                "n_samples": 100,
            },
            {
                "variety": "Pinot Noir",
                "province": "New York",
                "delta_rating": -2.0,
                "delta_temp_c": 2.0,
                "n_samples": 50,
            },
        ]
    )

    result = build_variety_sensitivity_frame(driver)

    assert "growing_regions" not in result.columns


def test_attach_catalog_growing_regions_uses_experiment_slice_catalog() -> None:
    catalog = pd.read_csv(default_experiment_catalog_csv())
    sensitivity = pd.DataFrame(
        [
            {"variety": "Pinot Noir", "sensitivity": -2.0, "n_slices": 2},
            {"variety": "Shiraz", "sensitivity": -1.0, "n_slices": 1},
        ]
    )

    result = attach_catalog_growing_regions(sensitivity, catalog)
    pinot_regions = result.loc[result["variety"].eq("Pinot Noir"), "growing_regions"].iloc[0]
    shiraz_regions = result.loc[result["variety"].eq("Shiraz"), "growing_regions"].iloc[0]

    assert "Bourgogne" in pinot_regions
    assert "Oregon" in pinot_regions
    assert "Casablanca Valley" in pinot_regions
    assert result.loc[result["variety"].eq("Pinot Noir"), "catalog_pairs"].iloc[0] == 8
    assert result.loc[result["variety"].eq("Shiraz"), "catalog_pairs"].iloc[0] == 5
    assert "South Australia" in shiraz_regions
    assert "Rhône Valley" in shiraz_regions
    assert nature_variety._count_growing_regions(shiraz_regions) == 5


def test_build_variety_growing_regions_from_catalog_merges_syrah_and_shiraz() -> None:
    catalog = pd.DataFrame(
        [
            {
                "country": "Australia",
                "province": "South Australia",
                "variety": "Shiraz",
                "region_display": "South Australia",
                "n_samples": 100,
            },
            {
                "country": "France",
                "province": "Rhône Valley",
                "variety": "Syrah",
                "region_display": "Rhône Valley",
                "n_samples": 50,
            },
        ]
    )

    regions_map, pairs_map = build_variety_growing_regions_from_catalog(catalog)

    assert pairs_map["Syrah"] == 2
    assert "South Australia" in regions_map["Syrah"]
    assert "Rhône Valley" in regions_map["Syrah"]


def test_count_growing_regions_splits_provinces() -> None:
    assert nature_variety._count_growing_regions("California") == 1
    assert nature_variety._count_growing_regions("Bourgogne; New York") == 2
    assert nature_variety._count_growing_regions("") == 0


def test_variety_growing_region_counts_aligns_with_labels() -> None:
    labels = ["Pinot Noir", "Rhône-style Red Blend"]
    region_map = {
        "Pinot Noir": "Bourgogne; New York",
        "Rhône-style Red Blend": "California; Rhône Valley",
    }
    assert nature_variety._variety_growing_region_counts(labels, region_map) == [2, 2]


def test_panel_a_variety_tick_label_adds_region_line() -> None:
    single_line = nature_variety._panel_a_variety_tick_label(
        "Pinot Noir",
        growing_regions="Bourgogne; New York",
    )
    assert single_line == "Pinot Noir · Bourgogne; New York"

    multi_line = nature_variety._panel_a_variety_tick_label(
        "Rhône-style Red Blend",
        growing_regions="California; Rhône Valley",
    )
    assert multi_line.startswith("Rhône-style\nRed Blend · California; Rhône Valley")


def test_abc_variety_row_layout_with_regions_adds_vertical_space() -> None:
    labels = ["Pinot Noir", "Syrah"]
    base_ypos, _, base_ylim = nature_variety._abc_variety_row_layout(labels)
    region_ypos, _, region_ylim = nature_variety._abc_variety_row_layout(
        labels,
        growing_regions={"Pinot Noir": "Bourgogne; New York", "Syrah": "Oregon"},
    )
    assert list(base_ypos) == list(region_ypos)
    assert base_ylim == region_ylim


def test_sanitize_slice_flow_normalizes_historical_shiraz_to_syrah() -> None:
    flow = pd.DataFrame(
        [
            {
                "country": "France",
                "province": "Rhône Valley",
                "variety": "Shiraz",
                "historical_variety": "Shiraz",
                "scenario_variety": "Shiraz",
                "n_samples": 100,
                "ssp": "ssp126",
            }
        ]
    )
    cleaned = nature_variety._sanitize_slice_flow(flow)
    assert cleaned.iloc[0]["historical_variety"] == "Syrah"
    assert cleaned.iloc[0]["scenario_variety"] == "Syrah"


def test_normalize_abc_display_frames_merges_shiraz_sensitivity_row() -> None:
    sensitivity = pd.DataFrame(
        [
            {"variety": "Shiraz", "sensitivity": -1.5, "n_samples": 100, "n_slices": 1},
            {"variety": "Syrah", "sensitivity": -2.0, "n_samples": 200, "n_slices": 2},
        ]
    )
    suitability = pd.DataFrame(
        {"ssp126": [-1.5, -2.0], "ssp245": [-1.6, -2.1], "ssp585": [-1.7, -2.2]},
        index=["Shiraz", "Syrah"],
    )
    province = pd.DataFrame(
        [{"country": "France", "province": "Bordeaux", "final_variety": "Shiraz", "n_samples": 10, "ssp": "ssp126"}]
    )
    flow = pd.DataFrame(
        [
            {
                "country": "France",
                "province": "Bordeaux",
                "variety": "Shiraz",
                "historical_variety": "Shiraz",
                "scenario_variety": "Shiraz",
                "n_samples": 10,
                "ssp": "ssp126",
            }
        ]
    )
    out_sens, out_suit, out_prov, out_flow = nature_variety.normalize_abc_display_frames(
        sensitivity,
        suitability,
        province,
        flow,
    )
    assert out_sens["variety"].tolist() == ["Syrah"]
    assert round(float(out_sens.iloc[0]["sensitivity"]), 4) == round((-1.5 * 100 + -2.0 * 200) / 300, 4)
    assert out_suit.index.tolist() == ["Syrah"]
    assert out_prov.iloc[0]["final_variety"] == "Syrah"
    assert out_flow.iloc[0]["historical_variety"] == "Syrah"


def test_aggregate_province_adaptation_display_regions_merges_chile_central_valley() -> None:
    province = pd.DataFrame(
        [
            {
                "country": "Chile",
                "province": "Maipo Valley",
                "ssp": "ssp126",
                "final_variety": "Cabernet Sauvignon",
                "current_variety": "Cabernet Sauvignon",
                "n_samples": 400,
                "lat": -33.68,
                "lon": -70.61,
            },
            {
                "country": "Chile",
                "province": "Colchagua Valley",
                "ssp": "ssp126",
                "final_variety": "Carmenère",
                "current_variety": "Carmenère",
                "n_samples": 600,
                "lat": -34.48,
                "lon": -71.24,
            },
            {
                "country": "Chile",
                "province": "Casablanca Valley",
                "ssp": "ssp126",
                "final_variety": "Pinot Noir",
                "current_variety": "Pinot Noir",
                "n_samples": 300,
                "lat": -33.4,
                "lon": -71.41,
            },
            {
                "country": "France",
                "province": "Burgundy",
                "ssp": "ssp126",
                "final_variety": "Pinot Noir",
                "current_variety": "Pinot Noir",
                "n_samples": 500,
                "lat": 47.0,
                "lon": 4.8,
            },
        ]
    )
    out = nature_variety.aggregate_province_adaptation_display_regions(province)
    assert len(out) == 3
    assert set(out["province"]) == {"Central Valley", "Casablanca Valley", "Bourgogne"}
    central = out.loc[out["province"].eq("Central Valley")].iloc[0]
    assert central["final_variety"] == "Carmenère"
    assert central["n_samples"] == 1000
    assert central["n_slices"] == 2


def test_classify_adapted_suitability_uses_shared_thresholds() -> None:
    assert classify_adapted_suitability(None) == "no_data"
    assert classify_adapted_suitability(0.39) == "poor"
    assert classify_adapted_suitability(0.40) == "marginal"
    assert classify_adapted_suitability(0.55) == "suitable"


def test_build_province_adaptation_frame_uses_dominant_current_and_best_replacement() -> None:
    geo = pd.DataFrame(
        [
            {
                "country": "A",
                "province": "North",
                "variety": "Cabernet Sauvignon",
                "n_samples": 100,
                "lat": 10.0,
                "lon": 20.0,
                "growth_suitability_2080": 0.35,
                "alt_variety_2080": None,
                "alt_score_2080": None,
                "recommended_variety_2080": "Cabernet Sauvignon",
                "status_2080": "poor",
            },
            {
                "country": "A",
                "province": "North",
                "variety": "Pinot Noir",
                "n_samples": 30,
                "lat": 10.2,
                "lon": 20.4,
                "growth_suitability_2080": 0.41,
                "alt_variety_2080": "Tempranillo",
                "alt_score_2080": 0.62,
                "recommended_variety_2080": "Tempranillo",
                "status_2080": "marginal",
            },
            {
                "country": "A",
                "province": "North",
                "variety": "Merlot",
                "n_samples": 20,
                "lat": 9.8,
                "lon": 19.6,
                "growth_suitability_2080": 0.43,
                "alt_variety_2080": "Malbec",
                "alt_score_2080": 0.51,
                "recommended_variety_2080": "Malbec",
                "status_2080": "marginal",
            },
            {
                "country": "B",
                "province": "South",
                "variety": "Shiraz",
                "n_samples": 50,
                "lat": -30.0,
                "lon": 140.0,
                "growth_suitability_2080": 0.38,
                "alt_variety_2080": "Grenache",
                "alt_score_2080": 0.46,
                "recommended_variety_2080": "Grenache",
                "status_2080": "poor",
            },
        ]
    )

    result = build_province_adaptation_frame(geo)

    north = result.loc[result["province"].eq("North")].iloc[0]
    assert north["current_variety"] == "Cabernet Sauvignon"
    assert north["replacement_variety"] == "Tempranillo"
    assert north["adapted_status"] == "suitable"
    assert north["final_variety"] == "Cabernet Sauvignon"
    assert north["final_status"] == "suitable"
    assert north["n_samples"] == 150

    south = result.loc[result["province"].eq("South")].iloc[0]
    assert south["current_variety"] == "Syrah"
    assert south["replacement_variety"] == "Grenache"
    assert south["adapted_status"] == "marginal"
    assert south["final_variety"] == "Grenache"


def test_build_variety_shift_frame_compares_current_and_future_region_weight() -> None:
    province_adaptation = pd.DataFrame(
        [
            {"historical_variety": "Cabernet Sauvignon", "current_variety": "Cabernet Sauvignon", "final_variety": "Tempranillo", "n_samples": 150},
            {"historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Grenache", "n_samples": 50},
            {"historical_variety": "Cabernet Sauvignon", "current_variety": "Cabernet Sauvignon", "final_variety": "Grenache", "n_samples": 50},
        ]
    )

    result = build_variety_shift_frame(province_adaptation)

    shares = result.set_index(["period", "variety"])["share"].to_dict()
    assert math.isclose(shares[("Historical", "Cabernet Sauvignon")], 0.8)
    assert math.isclose(shares[("Historical", "Syrah")], 0.2)
    assert math.isclose(shares[("Future adapted", "Tempranillo")], 0.6)
    assert math.isclose(shares[("Future adapted", "Grenache")], 0.4)


def test_aligned_panel_varieties_matches_sensitivity_order() -> None:
    sensitivity = pd.DataFrame(
        {
            "variety": ["Pinot Noir", "Cabernet Sauvignon"],
            "sensitivity": [-0.5, -1.2],
        }
    )
    suitability = pd.DataFrame(
        {"ssp126": [0.4, 0.5], "ssp585": [0.3, 0.6]},
        index=["Pinot Noir", "Cabernet Sauvignon"],
    )
    assert aligned_panel_varieties(sensitivity, suitability) == ["Cabernet Sauvignon", "Pinot Noir"]


def test_build_variety_sankey_links_tracks_province_flows() -> None:
    province_adaptation = pd.DataFrame(
        [
            {"country": "A", "province": "North", "ssp": "ssp126", "historical_variety": "Cabernet", "current_variety": "Cabernet", "final_variety": "Cabernet", "n_samples": 100},
            {"country": "A", "province": "North", "ssp": "ssp245", "historical_variety": "Cabernet", "current_variety": "Cabernet", "final_variety": "Merlot", "n_samples": 100},
            {"country": "A", "province": "North", "ssp": "ssp585", "historical_variety": "Cabernet", "current_variety": "Cabernet", "final_variety": "Tempranillo", "n_samples": 100},
            {"country": "B", "province": "South", "ssp": "ssp126", "historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Shiraz", "n_samples": 50},
            {"country": "B", "province": "South", "ssp": "ssp245", "historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Grenache", "n_samples": 50},
            {"country": "B", "province": "South", "ssp": "ssp585", "historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Grenache", "n_samples": 50},
        ]
    )
    labels, links = build_variety_sankey_links(province_adaptation, variety_order=["Cabernet", "Merlot", "Tempranillo", "Shiraz", "Grenache"])
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    total = sum(weight for *_, weight in links)
    assert total == 450.0
    assert label_to_idx["Cabernet"] == 0
    period01 = sum(weight for p0, _, p1, _, weight in links if p0 == 0 and p1 == 1)
    assert period01 == 150.0


def test_build_variety_shift_frame_adds_each_ssp_scenario() -> None:
    province_adaptation = pd.DataFrame(
        [
            {"country": "A", "province": "North", "ssp": "ssp126", "historical_variety": "Cabernet", "current_variety": "Cabernet", "final_variety": "Cabernet", "n_samples": 100},
            {"country": "A", "province": "North", "ssp": "ssp245", "historical_variety": "Cabernet", "current_variety": "Cabernet", "final_variety": "Merlot", "n_samples": 100},
            {"country": "A", "province": "North", "ssp": "ssp585", "historical_variety": "Cabernet", "current_variety": "Cabernet", "final_variety": "Tempranillo", "n_samples": 100},
            {"country": "B", "province": "South", "ssp": "ssp126", "historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Shiraz", "n_samples": 50},
            {"country": "B", "province": "South", "ssp": "ssp245", "historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Grenache", "n_samples": 50},
            {"country": "B", "province": "South", "ssp": "ssp585", "historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Grenache", "n_samples": 50},
        ]
    )

    result = build_variety_shift_frame(province_adaptation)

    periods = set(result["period"])
    assert {"Historical", "SSP1-2.6", "SSP2-4.5", "SSP5-8.5"}.issubset(periods)
    shares = result.set_index(["period", "variety"])["share"].to_dict()
    assert math.isclose(shares[("Historical", "Cabernet")], 2 / 3)
    assert math.isclose(shares[("SSP5-8.5", "Tempranillo")], 2 / 3)
    assert math.isclose(shares[("SSP5-8.5", "Grenache")], 1 / 3)


def test_sankey_variety_order_matches_shift_frame_ranking() -> None:
    province_adaptation = pd.DataFrame(
        [
            {"country": "A", "province": "North", "ssp": "ssp126", "historical_variety": "Cabernet", "current_variety": "Cabernet", "final_variety": "Cabernet", "n_samples": 100},
            {"country": "A", "province": "North", "ssp": "ssp245", "historical_variety": "Cabernet", "current_variety": "Cabernet", "final_variety": "Merlot", "n_samples": 100},
            {"country": "A", "province": "North", "ssp": "ssp585", "historical_variety": "Cabernet", "current_variety": "Cabernet", "final_variety": "Tempranillo", "n_samples": 100},
            {"country": "B", "province": "South", "ssp": "ssp126", "historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Shiraz", "n_samples": 50},
            {"country": "B", "province": "South", "ssp": "ssp245", "historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Grenache", "n_samples": 50},
            {"country": "B", "province": "South", "ssp": "ssp585", "historical_variety": "Shiraz", "current_variety": "Shiraz", "final_variety": "Grenache", "n_samples": 50},
        ]
    )

    order = sankey_variety_order(province_adaptation, top_n=12)
    shift = build_variety_shift_frame(province_adaptation, top_n=12)
    expected = (
        shift.loc[shift["variety"].ne("Other varieties")]
        .groupby("variety")["weight"]
        .sum()
        .sort_values(ascending=False)
        .index.astype(str)
        .tolist()
    )
    if shift["variety"].eq("Other varieties").any():
        expected.append("Other varieties")

    assert order == expected
    assert order[0] == "Cabernet"


def test_build_historical_province_variety_frame_uses_only_pre2017_reviews() -> None:
    prep = pd.DataFrame(
        {
            "_country": ["A", "A", "A", "A", "A"],
            "province": ["North", "North", "North", "North", "North"],
            "_var": [
                "Cabernet Sauvignon",
                "Cabernet Sauvignon",
                "Shiraz",
                "Shiraz",
                "Shiraz",
            ],
            "_yr": [2015, 2016, 2017, 2018, 2019],
        }
    )

    result = build_historical_province_variety_frame(prep)

    assert len(result) == 1
    assert result.iloc[0]["historical_variety"] == "Cabernet Sauvignon"
    assert int(result.iloc[0]["n_pre2017"]) == 2


def test_slice_flow_sankey_shows_ssp126_shift_when_runs_recommend_alternatives(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact_path = tmp_path / "predict_A_North_Cabernet_Sauvignon_result.json"
    artifact_path.write_text("{}", encoding="utf-8")
    idx = pd.DataFrame(
        [
            {
                "country": "A",
                "province": "North",
                "variety": "Cabernet Sauvignon",
                "n_samples": 100,
                "has_artifact": True,
                "artifact_path": str(artifact_path),
                "lat": 10.0,
                "lon": 20.0,
            },
            {
                "country": "A",
                "province": "North",
                "variety": "Pinot Noir",
                "n_samples": 50,
                "has_artifact": True,
                "artifact_path": str(tmp_path / "predict_A_North_Pinot_Noir_result.json"),
                "lat": 10.2,
                "lon": 20.4,
            },
        ]
    )
    (tmp_path / "predict_A_North_Pinot_Noir_result.json").write_text("{}", encoding="utf-8")

    def fake_geo(frame, *, base=None, ssp="ssp585"):
        return pd.DataFrame(
            [
                {
                    "country": "A",
                    "province": "North",
                    "variety": "Cabernet Sauvignon",
                    "n_samples": 100,
                    "recommended_variety_2080": "Cabernet Sauvignon",
                },
                {
                    "country": "A",
                    "province": "North",
                    "variety": "Pinot Noir",
                    "n_samples": 50,
                    "recommended_variety_2080": "Nebbiolo",
                },
            ]
        )

    def fake_weights(artifact, ssp, *, current_variety):
        if ssp == "ssp126" and current_variety == "Pinot Noir":
            return {"Nebbiolo": 1.0}
        return {variety_display_label(current_variety): 1.0}

    from utils.winemag_variety_labels import variety_display_label

    monkeypatch.setattr(nature_variety, "suitability_2080_geo_frame", fake_geo)
    monkeypatch.setattr(nature_variety, "slice_scenario_variety_weights_from_artifact", fake_weights)
    monkeypatch.setattr(nature_variety, "load_artifact_for_slice", lambda *args, **kwargs: {"meteorologist_runs": []})
    monkeypatch.setattr(
        nature_variety,
        "build_historical_province_variety_frame",
        lambda **kwargs: pd.DataFrame(
            [
                {
                    "country": "A",
                    "province": "North",
                    "historical_variety": "Cabernet Sauvignon",
                    "n_pre2017": 10,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        nature_variety,
        "build_historical_slice_variety_lookup",
        lambda **kwargs: {("A", "North", "Pinot Noir"): "Pinot Noir"},
    )

    slice_flow = build_slice_flow_frame(idx, base=tmp_path)
    shift = build_slice_shift_frame(slice_flow)
    shares = shift.set_index(["period", "variety"])["share"].to_dict()
    assert shares[(HISTORICAL_PERIOD_LABEL, "Cabernet Sauvignon")] == 2 / 3
    assert shares[(ssp_display_name("ssp126"), "Nebbiolo")] == 1 / 3

    labels, links = build_variety_sankey_links(slice_flow, variety_order=["Cabernet Sauvignon", "Nebbiolo", "Pinot Noir"])
    changed = sum(
        weight
        for p0, src, p1, tgt, weight in links
        if p0 == 0 and p1 == 1 and labels[src] != labels[tgt]
    )
    assert changed == 50.0


def test_parse_args_figure_switch() -> None:
    abc = nature_variety.parse_args(["--figure", "abc"])
    suggested = nature_variety.parse_args(["--figure", "suggested"])
    assert abc.figure == "abc"
    assert suggested.figure == "suggested"
    assert suggested.suggested_stem == nature_variety.STEM_SUGGESTED
    assert abc.no_freeze_layout is False


def test_variety_legend_handles_other_varieties_once() -> None:
    province = pd.DataFrame(
        [
            {
                "country": "France",
                "province": "Bordeaux",
                "ssp": "ssp126",
                "historical_variety": "Cabernet Sauvignon",
                "final_variety": "Merlot",
                "n_samples": 100,
            }
        ]
    )
    color_map = {"Cabernet Sauvignon": "#111111", "Merlot": "#222222", "Other varieties": "#999999"}
    handles = nature_variety._variety_legend_handles(province, color_map)
    labels = [handle.get_label() for handle in handles]
    assert labels.count("Other varieties") == 1


def test_figure_variety_tick_label_breaks_style_blends() -> None:
    assert nature_variety._figure_variety_tick_label("Bordeaux-style Red Blend") == (
        "Bordeaux-style\nRed Blend"
    )
    assert nature_variety._figure_variety_tick_label("Rhône-style Red Blend") == (
        "Rhône-style\nRed Blend"
    )
    assert nature_variety._figure_variety_tick_label("Grenache-Syrah-Mourvèdre (G-S-M)") == (
        "Grenache-Syrah-\nMourvèdre"
    )


def test_abc_variety_row_layout_adds_pitch_between_multiline_labels() -> None:
    labels = [
        "Mourvèdre",
        "Pinot Noir",
        "Grenache-Syrah-Mourvèdre",
        "Rhône-style Red Blend",
        "Syrah",
    ]
    ypos, row_heights, ylim = nature_variety._abc_variety_row_layout(labels)
    assert len(ypos) == len(labels)
    gaps = [float(ypos[i + 1] - ypos[i]) for i in range(len(ypos) - 1)]
    base = nature_variety.VARIETY_ABC_PANEL_A_UNIFORM_Y_SPACING
    extra = nature_variety.VARIETY_ABC_PANEL_A_MULTILINE_PITCH_EXTRA
    assert abs(gaps[0] - base) < 1e-9
    assert abs(gaps[1] - (base + extra / 2.0)) < 1e-9
    assert abs(gaps[2] - (base + extra)) < 1e-9
    assert abs(gaps[3] - (base + extra / 2.0)) < 1e-9
    assert all(
        abs(float(height) - base * 0.62) < 1e-9
        for height in row_heights
    )
    end_pad = float(ypos[0] - ylim[1])
    assert end_pad >= nature_variety.VARIETY_ABC_PANEL_A_END_MARGIN
    assert float(ylim[0] - ypos[-1]) >= nature_variety.VARIETY_ABC_PANEL_A_END_MARGIN


def test_sanitize_slice_flow_replaces_missing_scenario_with_historical() -> None:
    flow = pd.DataFrame(
        [
            {
                "country": "France",
                "province": "Bordeaux",
                "variety": "Cabernet Sauvignon",
                "historical_variety": "Cabernet Sauvignon",
                "scenario_variety": pd.NA,
                "n_samples": 100,
                "ssp": "ssp126",
            },
            {
                "country": "France",
                "province": "Burgundy",
                "variety": "Pinot Noir",
                "historical_variety": "Pinot Noir",
                "scenario_variety": "Merlot",
                "n_samples": 50,
                "ssp": "ssp126",
            },
        ]
    )
    cleaned = nature_variety._sanitize_slice_flow(flow)
    shares = cleaned.set_index("scenario_variety")["n_samples"].to_dict()
    assert shares["Cabernet Sauvignon"] == 100
    assert shares["Merlot"] == 50


def test_ac_layout_aligns_heights_and_widens_sankey() -> None:
    pos_a, pos_c, legend_x = nature_variety._compute_ac_layout(None)
    assert pos_a[1] == pos_c[1]
    assert pos_a[3] == pos_c[3]
    assert abs(pos_c[2] / pos_a[2] - nature_variety.VARIETY_ABC_PANEL_B_WIDTH_RATIO) < 1e-9
    assert nature_variety.VARIETY_ABC_LEGEND_NCOL == 2
    assert pos_a[0] < legend_x < pos_c[0] + pos_c[2]


def test_abc_figure_uses_two_panels_and_two_column_legend() -> None:
    frames = nature_variety.VARIETY_ABC_DEFAULT_FRAMES_DIR
    if not nature_variety._abc_frames_complete(frames):
        return
    import matplotlib

    matplotlib.use("Agg")
    sensitivity, suitability, province, flow = nature_variety.load_abc_frames(frames)
    fig = nature_variety.build_nature_variety_abc_figure(
        sensitivity,
        suitability,
        province,
        flow,
        freeze_layout=True,
    )
    try:
        ax_a = next(ax for ax in fig.axes if ax.get_xlabel() == "Rating change per +1 °C")
        ax_c = next(
            ax
            for ax in fig.axes
            if ax is not ax_a and not ax.get_shared_y_axes().joined(ax, ax_a)
        )
        pos_a = ax_a.get_position()
        pos_c = ax_c.get_position()
        assert abs(pos_a.y0 - pos_c.y0) < 1e-9
        assert abs(pos_a.height - pos_c.height) < 1e-9
        assert abs(pos_c.width / pos_a.width - nature_variety.VARIETY_ABC_PANEL_B_WIDTH_RATIO) < 1e-6
        assert any(t.get_text() == "a" for t in ax_a.texts)
        assert any(t.get_text() == "b" for t in ax_c.texts)
        assert not any(t.get_text() == "c" for t in ax_c.texts)
        assert not any(ax.get_label() == "<colorbar>" for ax in fig.axes)
        assert fig.legends
        legend = fig.legends[0]
        ncols = getattr(legend, "ncols", None)
        if ncols is None:
            ncols = getattr(legend, "_ncols", getattr(legend, "_ncol", None))
        assert int(ncols) == 2
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)


def test_abc_frames_roundtrip(tmp_path: Path) -> None:
    sensitivity = pd.DataFrame({"variety": ["Cabernet Sauvignon"], "sensitivity": [0.1]})
    suitability = pd.DataFrame({"ssp126": [0.8]}, index=["Cabernet Sauvignon"])
    province = pd.DataFrame({"country": ["France"], "province": ["Bordeaux"], "ssp": ["ssp126"]})
    flow = pd.DataFrame({"period": [HISTORICAL_PERIOD_LABEL], "variety": ["Cabernet Sauvignon"], "share": [1.0]})
    nature_variety.save_abc_frames(tmp_path, sensitivity, suitability, province, flow)
    loaded = nature_variety.load_abc_frames(tmp_path)
    assert loaded[0]["variety"].tolist() == ["Cabernet Sauvignon"]
    assert loaded[1].index.tolist() == ["Cabernet Sauvignon"]
    assert loaded[2]["country"].tolist() == ["France"]
    assert loaded[3]["variety"].tolist() == ["Cabernet Sauvignon"]


def test_resolve_experiment_catalog_uses_csv_by_default() -> None:
    from wineclimate.winemag.dashboard_artifacts import default_experiment_catalog_csv

    path = default_experiment_catalog_csv()
    if not path.is_file():
        return
    cat = nature_variety._resolve_experiment_catalog(catalog_csv=path, rebuild_catalog=False)
    assert len(cat) >= 70


def test_sankey_first_gap_hides_flow_labels_by_default() -> None:
    assert nature_variety._sankey_flow_label_min_share(0) == 1.0
    assert nature_variety._sankey_flow_label_min_share(1) == nature_variety.SANKEY_FLOW_SHARE_LABEL_MIN


def test_sankey_flow_label_override_applies_manual_nudge() -> None:
    label = {"x": 0.5, "y": 0.52, "text": "20%"}
    nature_variety.SANKEY_FLOW_LABEL_OVERRIDES[
        (ssp_display_name("ssp126"), ssp_display_name("ssp245"), "20%")
    ] = {"dy": 0.05, "dx": -0.02}
    try:
        nature_variety._apply_sankey_flow_label_override(
            label,
            left_period=ssp_display_name("ssp126"),
            right_period=ssp_display_name("ssp245"),
        )
        assert math.isclose(label["x"], 0.48)
        assert math.isclose(label["y"], 0.57)
        assert label.get("pinned") is True
    finally:
        nature_variety.SANKEY_FLOW_LABEL_OVERRIDES.clear()


def test_resolve_sankey_flow_label_positions_separates_overlapping_labels() -> None:
    labels = [
        {"x": 0.5, "y": 0.40, "y_alt": 0.52, "text": "20%"},
        {"x": 0.5, "y": 0.42, "y_alt": 0.55, "text": "15%"},
        {"x": 0.5, "y": 0.18, "y_alt": 0.30, "text": "11%"},
        {"x": 0.5, "y": 0.20, "y_alt": 0.33, "text": "35%"},
    ]
    nature_variety._resolve_sankey_flow_label_positions(labels, min_sep=0.058)

    ys = [float(item["y"]) for item in sorted(labels, key=lambda item: item["y"])]
    assert ys[1] - ys[0] >= 0.058 - 1e-9
    assert ys[3] - ys[2] >= 0.058 - 1e-9
    assert any(float(item["x"]) != 0.5 for item in labels)


def test_build_variety_suitability_matrix_keeps_all_varieties(tmp_path: Path, monkeypatch) -> None:
    artifact_paths = [tmp_path / f"artifact_{i}.json" for i in range(3)]
    for path in artifact_paths:
        path.write_text("{}", encoding="utf-8")
    idx = pd.DataFrame(
        [
            {"country": "A", "province": "One", "variety": "Cabernet", "n_samples": 100, "has_artifact": True, "artifact_path": str(artifact_paths[0])},
            {"country": "A", "province": "Two", "variety": "Pinot Noir", "n_samples": 90, "has_artifact": True, "artifact_path": str(artifact_paths[1])},
            {"country": "A", "province": "Three", "variety": "Malbec", "n_samples": 80, "has_artifact": True, "artifact_path": str(artifact_paths[2])},
        ]
    )

    def fake_load_artifact(path: Path) -> dict:
        score_by_name = {
            "artifact_0.json": 0.50,
            "artifact_1.json": 0.60,
            "artifact_2.json": 0.70,
        }
        score = score_by_name[Path(path).name]
        return {
            "meteorologist_runs": [
                {
                    "ssp": "ssp585",
                    "predictions": [{"year": 2080, "predicted_rating": 88, "growth_suitability": score}],
                }
            ]
        }

    monkeypatch.setattr(nature_variety, "load_artifact", fake_load_artifact)

    result = build_variety_suitability_matrix(idx, ssps=("ssp585",))

    assert set(result.index) == {"Cabernet", "Pinot Noir", "Malbec"}
    assert math.isclose(result.loc["Malbec", "ssp585"], 0.70)
