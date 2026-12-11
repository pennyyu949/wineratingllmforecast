"""Experiment slice location: WGS-84 lat/lon and altitude (m)."""
from __future__ import annotations

from typing import Any, Mapping


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # reject NaN


def slice_geo(
    region: Mapping[str, Any] | None,
    terroir: Mapping[str, Any] | None,
) -> dict[str, float | None]:
    """
    Normalize slice coordinates for experiments.

    ``alt_m`` is vineyard elevation in metres (OpenTopoData SRTM when available,
    else province lookup via structurer ``terroir.elevation_m``).
    """
    reg = region or {}
    ter = terroir or {}
    return {
        "lat": _as_float(reg.get("lat")),
        "lon": _as_float(reg.get("lon")),
        "alt_m": _as_float(ter.get("elevation_m")),
    }


def slice_geo_from_structurer(structurer: Mapping[str, Any]) -> dict[str, float | None]:
    """Extract ``lat``, ``lon``, ``alt_m`` from a Structurer JSON dict."""
    return slice_geo(structurer.get("region"), structurer.get("terroir"))
