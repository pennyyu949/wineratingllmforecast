"""Shiraz / Syrah synonym handling."""
from __future__ import annotations

from utils.winemag_variety_labels import (
    varieties_same_grape,
    variety_display_label,
    variety_group_key,
)
from wineclimate.experiment.suitability_thresholds import varieties_match


def test_variety_group_key_merges_shiraz_syrah():
    assert variety_group_key("Shiraz") == "Syrah"
    assert variety_group_key("Syrah") == "Syrah"
    assert variety_group_key("shiraz") == "Syrah"


def test_variety_display_label_shows_syrah_for_shiraz_and_syrah():
    assert variety_display_label("Syrah") == "Syrah"
    assert variety_display_label("Shiraz") == "Syrah"


def test_varieties_match_treats_shiraz_as_syrah():
    assert varieties_match("Shiraz", "Syrah")
    assert varieties_same_grape("Shiraz", "Syrah")
    assert varieties_match("Tinta de Toro", "Tempranillo")
    assert varieties_same_grape("Monastrell", "Mourvèdre")
    assert not varieties_match("Shiraz", "Cabernet Sauvignon")


def test_map_palette_lookup_accepts_shiraz_when_keys_are_syrah():
    from utils.winemag_map import _variety_color_key, _variety_colors_hex

    hex_map = _variety_colors_hex(["Syrah"])
    assert _variety_color_key("Syrah") == "Syrah"
    assert _variety_color_key("Shiraz") == "Syrah"
    assert hex_map[_variety_color_key("Shiraz")] == hex_map["Syrah"]
