"""Paths for WineMag world climate CSVs."""
from __future__ import annotations

from pathlib import Path

from wineclimate.paths import project_root

SSP_IDS = ("ssp126", "ssp245", "ssp585")


def world_data_dir() -> Path:
    return project_root() / "datasets" / "world"


def historical_climate_path(ssp: str = "ssp126") -> Path:
    s = str(ssp).strip().lower()
    if s not in SSP_IDS:
        raise ValueError(f"Unknown SSP: {ssp}")
    return world_data_dir() / f"winemag_dashboard_filtered_rows_with_climate_{s}.csv"


def historical_climate_merged_path(
    ssp: str = "ssp126",
    *,
    suffix: str = "_with_holdout",
) -> Path:
    """Path for historical + holdout merge (original filename + suffix before ``.csv``)."""
    base = historical_climate_path(ssp)
    suf = suffix if str(suffix).startswith("_") else f"_{suffix}"
    return base.with_name(f"{base.stem}{suf}{base.suffix}")


def historical_climate_val_2425_merged_path(ssp: str = "ssp126") -> Path:
    """Historical + 2024–2025 holdout overlay (separate from 2017–2020 ``_with_holdout``)."""
    return historical_climate_merged_path(ssp, suffix="_with_holdout_2425")


def future_climate_path(ssp: str = "ssp126") -> Path:
    s = str(ssp).strip().lower()
    if s not in SSP_IDS:
        raise ValueError(f"Unknown SSP: {ssp}")
    return world_data_dir() / f"region_climate_future_{s}.csv"


def future_coverage_report_path() -> Path:
    return world_data_dir() / "future_climate_coverage.json"
