"""Load historical and future world climate CSVs."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from wineclimate.data.world.paths import (
    SSP_IDS,
    future_climate_path,
    historical_climate_merged_path,
    historical_climate_path,
)


def _read_climate_csv(path: Path) -> pd.DataFrame:
    """Read world climate CSV without chunked dtype inference (avoids Designation warnings)."""
    return pd.read_csv(path, low_memory=False)


def _norm_geo_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("Country", "Province", "Region", "Variety", "Designation", "Name", "Winery"):
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str).str.strip()
    if "Year" in out.columns:
        out["Year"] = pd.to_numeric(out["Year"], errors="coerce")
    return out


def _prefer_holdout_historical() -> bool:
    raw = os.environ.get("WINEMAG_USE_HOLDOUT_HISTORICAL", "1").strip().lower()
    return raw in ("1", "true", "yes")


def resolve_historical_climate_path(
    ssp: str = "ssp126",
    *,
    prefer_holdout: bool | None = None,
) -> Path:
    """Use ``*_with_holdout.csv`` when present (2017–2020 scraped ratings merged)."""
    s = str(ssp).strip().lower()
    if s not in SSP_IDS:
        raise ValueError(f"Unknown SSP: {ssp}")
    use_holdout = _prefer_holdout_historical() if prefer_holdout is None else prefer_holdout
    merged = historical_climate_merged_path(s)
    if use_holdout and merged.is_file():
        return merged
    return historical_climate_path(s)


@lru_cache(maxsize=8)
def load_historical_climate(
    ssp: str = "ssp126",
    prefer_holdout: bool | None = None,
) -> pd.DataFrame:
    path = resolve_historical_climate_path(ssp, prefer_holdout=prefer_holdout)
    if not path.is_file():
        raise FileNotFoundError(path)
    return _norm_geo_cols(_read_climate_csv(path))


def load_future_climate(ssp: str) -> pd.DataFrame:
    s = str(ssp).strip().lower()
    if s not in SSP_IDS:
        raise ValueError(f"Unknown SSP: {ssp}")
    path = future_climate_path(s)
    if not path.is_file():
        raise FileNotFoundError(path)
    df = _norm_geo_cols(_read_climate_csv(path))
    if "scenario" in df.columns:
        df["scenario"] = df["scenario"].fillna("").astype(str).str.strip().str.lower()
    return df
