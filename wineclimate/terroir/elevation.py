"""Slice elevation (m): OpenTopoData SRTM with province-table fallback."""
from __future__ import annotations

import logging

from wineclimate.terroir.opentopo import DEFAULT_DATASET, elevation_at

logger = logging.getLogger(__name__)


def get_elevation_m(
    lat: float | None,
    lon: float | None,
    *,
    country: str | None = None,
    province: str | None = None,
    dataset: str = DEFAULT_DATASET,
) -> float | None:
    """
    Vineyard elevation in metres for a slice location.

    When ``lat`` and ``lon`` are set, uses OpenTopoData (SRTM 30m by default).
    Otherwise, or if the API returns no value, falls back to the province elevation table.
    """
    elev: float | None = None
    if lat is not None and lon is not None:
        try:
            elev = elevation_at(float(lat), float(lon), dataset=dataset)
        except (TypeError, ValueError) as exc:
            logger.warning("Invalid coordinates for elevation lookup: %s", exc)
    if elev is None and country:
        from utils.winemag_geo_centroids import province_elevation_m

        elev = province_elevation_m(country, province or "")
    return elev
