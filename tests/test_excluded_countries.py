"""China and other excluded countries must not enter validate catalog."""
from __future__ import annotations

from wineclimate.data.world.catalog import is_validate_slice
from wineclimate.winemag.constants import EXCLUDED_WINEMAG_COUNTRIES
from wineclimate.winemag.prepare import prepare_raw_frame
import pandas as pd


def test_china_excluded_from_prepare():
    df = pd.DataFrame(
        [
            {
                "country": "China",
                "province": "Ningxia",
                "region_1": "Ningxia",
                "variety": "Cabernet Sauvignon",
                "title": "Wine 2015",
            }
        ]
    )
    out = prepare_raw_frame(df)
    assert out.empty


def test_is_validate_slice_false_for_china():
    assert not is_validate_slice("China", "Ningxia", "Cabernet Sauvignon")


def test_excluded_set_contains_china():
    assert "China" in EXCLUDED_WINEMAG_COUNTRIES
