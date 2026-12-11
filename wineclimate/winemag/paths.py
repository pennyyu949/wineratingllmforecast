"""WineMag dataset path resolution (env overrides)."""
from __future__ import annotations

import os
from pathlib import Path

from wineclimate.winemag.constants import DEFAULT_CSV, DEFAULT_SAMPLE_GEO_CACHE, DEFAULT_VINEYARD_XLSX


def default_csv_path() -> Path:
    return Path(os.environ.get("WINEMAG_CSV", DEFAULT_CSV)).resolve()


def default_vineyard_xlsx_path() -> Path:
    return Path(os.environ.get("WINEMAG_VINEYARD_XLSX", DEFAULT_VINEYARD_XLSX)).resolve()


def default_sample_geo_cache_path() -> Path:
    return Path(os.environ.get("WINEMAG_SAMPLE_GEO_CACHE", DEFAULT_SAMPLE_GEO_CACHE)).resolve()
