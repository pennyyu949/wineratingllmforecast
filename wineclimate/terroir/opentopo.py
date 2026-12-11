"""Point and batch elevation from OpenTopoData (SRTM / ASTER / EU-DEM)."""
from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Sequence

logger = logging.getLogger(__name__)

DEFAULT_DATASET = "srtm30m"
OPENTOPO_BASE = "https://api.opentopodata.org/v1"
DEFAULT_CHUNK_SIZE = 100
DEFAULT_CHUNK_DELAY_S = 0.5


def _fetch_chunk(
    locations: str,
    *,
    dataset: str,
    timeout_s: float,
) -> dict:
    query = urllib.parse.urlencode({"locations": locations})
    url = f"{OPENTOPO_BASE}/{dataset}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "wineandclimatellm/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode())


def batch_elevation_opentopo(
    lats: Sequence[float],
    lons: Sequence[float],
    *,
    dataset: str = DEFAULT_DATASET,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_delay_s: float = DEFAULT_CHUNK_DELAY_S,
    timeout_s: float = 30.0,
) -> list[float | None]:
    """
    Batch-query elevation (m) for parallel lat/lon arrays.

    ``dataset`` examples: ``srtm30m``, ``aster30m``, ``eudem25m`` (Europe only).
    """
    if len(lats) != len(lons):
        raise ValueError("lats and lons must have the same length")
    elevations: list[float | None] = []
    n = len(lats)
    for i in range(0, n, chunk_size):
        chunk_lats = list(lats[i : i + chunk_size])
        chunk_lons = list(lons[i : i + chunk_size])
        locations = "|".join(f"{lat},{lon}" for lat, lon in zip(chunk_lats, chunk_lons))
        try:
            data = _fetch_chunk(locations, dataset=dataset, timeout_s=timeout_s)
            if data.get("status") == "OK":
                for res in data["results"]:
                    elevations.append(res.get("elevation"))
            else:
                logger.warning(
                    "OpenTopoData chunk %s: status=%s error=%s",
                    i,
                    data.get("status"),
                    data.get("error"),
                )
                elevations.extend([None] * len(chunk_lats))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            logger.warning("OpenTopoData chunk %s failed: %s", i, exc)
            elevations.extend([None] * len(chunk_lats))
        if i + chunk_size < n and chunk_delay_s > 0:
            time.sleep(chunk_delay_s)
    return elevations


def elevation_at(
    lat: float,
    lon: float,
    *,
    dataset: str = DEFAULT_DATASET,
    timeout_s: float = 30.0,
) -> float | None:
    """Single-point elevation (m) at WGS-84 ``(lat, lon)``."""
    results = batch_elevation_opentopo(
        [lat],
        [lon],
        dataset=dataset,
        chunk_size=1,
        chunk_delay_s=0.0,
        timeout_s=timeout_s,
    )
    return results[0] if results else None
