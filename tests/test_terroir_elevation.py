"""Slice elevation via OpenTopoData with province fallback."""
from __future__ import annotations

from unittest.mock import patch

from wineclimate.terroir import elevation


def test_get_elevation_m_uses_opentopo_when_coords_present():
    with patch("wineclimate.terroir.elevation.elevation_at", return_value=53.0) as mock_elev:
        out = elevation.get_elevation_m(39.9042, 116.4074, country="China", province="Beijing")
    mock_elev.assert_called_once()
    assert out == 53.0


def test_get_elevation_m_falls_back_to_province_without_coords():
    with patch("wineclimate.terroir.elevation.elevation_at") as mock_elev:
        out = elevation.get_elevation_m(
            None,
            None,
            country="France",
            province="Burgundy",
        )
    mock_elev.assert_not_called()
    assert out is not None
    assert out > 100


def test_get_elevation_m_falls_back_when_api_returns_none():
    with patch("wineclimate.terroir.elevation.elevation_at", return_value=None):
        out = elevation.get_elevation_m(0.0, 0.0, country="France", province="Burgundy")
    assert out is not None
