"""Red-wine scope: explicit white grape varieties excluded from catalog and exports."""
from __future__ import annotations

import pandas as pd

from wineclimate.data.world.catalog import load_statistical_validate_catalog, load_validate_catalog
from wineclimate.winemag.filters import is_excluded_variety, is_explicit_white_grape
from wineclimate.winemag.prepare import prepare_raw_frame

ITALY_WHITE_SLICES = [
    ("Italy", "Central Italy", "Verdicchio"),
    ("Italy", "Lombardy", "Turbiana"),
    ("Italy", "Northeastern Italy", "Friulano"),
    ("Italy", "Northeastern Italy", "Pinot Bianco"),
    ("Italy", "Sicily & Sardinia", "Grillo"),
    ("Italy", "Southern Italy", "Fiano"),
    ("Italy", "Southern Italy", "Greco"),
    ("Italy", "Tuscany", "Vernaccia"),
    ("Italy", "Veneto", "Garganega"),
    ("Italy", "Veneto", "Glera"),
]


def test_italy_explicit_white_grapes_flagged():
    for _c, _p, variety in ITALY_WHITE_SLICES:
        assert is_explicit_white_grape(variety), variety
        assert is_excluded_variety(variety), variety


def test_shiraz_not_excluded():
    assert not is_excluded_variety("Shiraz")
    assert not is_excluded_variety("Cabernet Sauvignon")


def test_melon_is_excluded_white_grape():
    assert is_explicit_white_grape("Melon")
    assert is_excluded_variety("Melon")


def test_torrontes_is_excluded_white_grape():
    assert is_explicit_white_grape("Torrontés")
    assert is_explicit_white_grape("Torrontes")
    assert is_excluded_variety("Torrontés")
    assert is_excluded_variety("Torrontes")


def test_validate_catalog_excludes_argentina_torrontes():
    load_statistical_validate_catalog.cache_clear()
    load_validate_catalog.cache_clear()
    cat = load_validate_catalog()
    mask = (cat["country"] == "Argentina") & cat["variety"].astype(str).str.contains("Torront", case=False, na=False)
    assert not mask.any(), "Argentina Torrontés must not be in experiment catalog"


def test_validate_catalog_excludes_france_melon():
    load_statistical_validate_catalog.cache_clear()
    load_validate_catalog.cache_clear()
    cat = load_validate_catalog()
    mask = (
        (cat["country"] == "France")
        & (cat["province"] == "Loire Valley")
        & (cat["variety"] == "Melon")
    )
    assert not mask.any(), "France/Loire Valley/Melon must not be in experiment catalog"


def test_prepare_drops_white_grape_row():
    df = pd.DataFrame(
        [
            {
                "country": "Italy",
                "province": "Veneto",
                "region_1": "Veneto",
                "variety": "Glera",
                "title": "Winery 2018 Glera (Veneto)",
            },
            {
                "country": "Australia",
                "province": "South Australia",
                "region_1": "South Australia",
                "variety": "Shiraz",
                "title": "Winery 2018 Shiraz (South Australia)",
            },
        ]
    )
    out = prepare_raw_frame(df)
    assert len(out) == 1
    assert out.iloc[0]["_var"] == "Shiraz"


def test_validate_catalog_excludes_italy_white_slices():
    load_statistical_validate_catalog.cache_clear()
    load_validate_catalog.cache_clear()
    cat = load_validate_catalog()
    for country, province, variety in ITALY_WHITE_SLICES:
        mask = (
            (cat["country"] == country)
            & (cat["province"] == province)
            & (cat["variety"] == variety)
        )
        assert not mask.any(), f"{country}/{province}/{variety} still in catalog"
