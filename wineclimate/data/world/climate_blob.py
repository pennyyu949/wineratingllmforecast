"""Monthly climate dicts from world CSV rows (historical + future)."""
from __future__ import annotations

from typing import Any

import pandas as pd

_VAR_KEYS = ("temperature", "precipitation", "wind", "rsds", "humidity")
_PREFIXES = {
    "temperature": "temperature",
    "precipitation": "precipitation",
    "wind": "wind",
    "rsds": "rsds",
    "humidity": "humidity",
}


def monthly_columns_from_blob(blob: dict[str, dict[int, float]]) -> dict[str, float]:
    """Flatten a climate blob to ``{temperature_month01: …, …}`` CSV columns."""
    out: dict[str, float] = {}
    for key, prefix in _PREFIXES.items():
        for m, v in (blob.get(key) or {}).items():
            out[f"{prefix}_month{m:02d}"] = float(v)
    return out


def climate_blob_from_row(row: pd.Series) -> dict[str, dict[int, float]]:
    climate: dict[str, dict[int, float]] = {k: {} for k in _VAR_KEYS}
    for m in range(1, 13):
        ms = f"{m:02d}"
        for key, prefix in _PREFIXES.items():
            col = f"{prefix}_month{ms}"
            if col in row.index:
                v = row[col]
                if pd.notna(v):
                    climate[key][m] = float(v)
    return climate


def interpolate_climate_blobs(
    blob_a: dict[str, dict[int, float]],
    blob_b: dict[str, dict[int, float]],
    *,
    weight_b: float,
) -> dict[str, dict[int, float]]:
    """Linear blend: (1 - weight_b) * A + weight_b * B for each month/variable."""
    w = max(0.0, min(1.0, float(weight_b)))
    out: dict[str, dict[int, float]] = {k: {} for k in _VAR_KEYS}
    for key in _VAR_KEYS:
        months = set((blob_a.get(key) or {}).keys()) | set((blob_b.get(key) or {}).keys())
        for m in months:
            va = (blob_a.get(key) or {}).get(m)
            vb = (blob_b.get(key) or {}).get(m)
            if va is not None and vb is not None:
                out[key][m] = (1.0 - w) * float(va) + w * float(vb)
            elif vb is not None:
                out[key][m] = float(vb)
            elif va is not None:
                out[key][m] = float(va)
    return out
