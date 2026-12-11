"""Tests for variety synonym merges and region display labels."""
from __future__ import annotations

from utils.winemag_region_labels import (
    CHILE_CENTRAL_VALLEY_LABEL,
    catalog_growing_region_label,
    join_growing_region_labels,
    province_display_label,
    province_geo_lookup_key,
)
from utils.winemag_variety_labels import variety_display_label, variety_group_key


def test_variety_group_key_merges_shiraz_syrah():
    assert variety_group_key("Shiraz") == "Syrah"
    assert variety_group_key("Syrah") == "Syrah"


def test_variety_group_key_merges_tinta_de_toro_into_tempranillo():
    assert variety_group_key("Tinta de Toro") == "Tempranillo"
    assert variety_display_label("Tinta de Toro") == "Tempranillo"


def test_variety_display_label_portuguese_red_blends():
    assert variety_display_label("Portuguese Red") == "Portuguese Red Blends"
    assert variety_group_key("Portuguese Red") == "Portuguese Red Blends"


def test_variety_group_key_merges_monastrell_into_mourvedre():
    assert variety_group_key("Monastrell") == "Mourvèdre"
    assert variety_display_label("Monastrell") == "Mourvèdre"


def test_variety_group_key_merges_meritage_into_bordeaux_style_red_blend():
    assert variety_group_key("Meritage") == "Bordeaux-style Red Blend"
    assert variety_display_label("Meritage") == "Bordeaux-style Red Blend"


def test_province_display_label_renames_mendoza_bourgogne_and_new_york():
    assert province_display_label("Argentina", "Mendoza Province") == "Mendoza"
    assert province_display_label("France", "Burgundy") == "Bourgogne"
    assert province_display_label("US", "New York") == "New York State"


def test_province_geo_lookup_key_reverses_display_aliases():
    assert province_geo_lookup_key("France", "Bourgogne") == ("France", "Burgundy")
    assert province_geo_lookup_key("Argentina", "Mendoza") == ("Argentina", "Mendoza Province")
    assert province_geo_lookup_key("US", "New York State") == ("US", "New York")
    assert province_geo_lookup_key("Chile", "Central Valley") == ("Chile", "Central Valley")


def test_chile_inland_valleys_merge_to_central_valley():
    for province in (
        "Central Valley",
        "Maipo Valley",
        "Colchagua Valley",
        "Curicó Valley",
        "Maule Valley",
    ):
        assert province_display_label("Chile", province) == CHILE_CENTRAL_VALLEY_LABEL


def test_casablanca_and_leyda_remain_separate_coastal_regions():
    assert province_display_label("Chile", "Casablanca Valley") == "Casablanca Valley"
    assert province_display_label("Chile", "Leyda Valley") == "Leyda Valley"


def test_join_growing_region_labels_dedupes_merged_chile_central_valley():
    joined = join_growing_region_labels(
        ["Central Valley", "Maipo", "Colchagua", "Bordeaux"]
    )
    assert joined.count("Central Valley") == 1
    assert joined.startswith("Bordeaux; Central Valley")


def test_catalog_growing_region_label_uses_province_mapping():
    row = {"country": "Argentina", "province": "Mendoza Province", "region_display": "Mendoza Province"}
    assert catalog_growing_region_label(row) == "Mendoza"


def test_build_variety_growing_regions_pairs_count_unique_display_regions():
    from scripts.plot_nature_variety_figure import build_variety_growing_regions_from_catalog
    import pandas as pd

    catalog = pd.DataFrame(
        [
            {"country": "Chile", "province": "Maipo Valley", "variety": "Cabernet Sauvignon", "n_samples": 10},
            {"country": "Chile", "province": "Colchagua Valley", "variety": "Cabernet Sauvignon", "n_samples": 20},
            {"country": "France", "province": "Bordeaux", "variety": "Cabernet Sauvignon", "n_samples": 30},
        ]
    )
    _, pairs_map = build_variety_growing_regions_from_catalog(catalog)
    assert pairs_map["Cabernet Sauvignon"] == 2
