"""GeoSim: Haversine great-circle distance for literature / site locality (GROVE-inspired)."""
from __future__ import annotations

import math

_EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two WGS84 points."""
    rlat1, rlon1, rlat2, rlon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat = rlat2 - rlat1
    dlon = rlon2 - rlon1
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(min(1.0, math.sqrt(a)))
    return _EARTH_RADIUS_KM * c


def geosim_score_from_km(distance_km: float, *, scale_km: float = 1500.0) -> float:
    """Similarity in (0, 1]; closer sites score higher."""
    if distance_km < 0 or not math.isfinite(distance_km):
        return 0.0
    scale = max(scale_km, 1.0)
    return float(math.exp(-distance_km / scale))
