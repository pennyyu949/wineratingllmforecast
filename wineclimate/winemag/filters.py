"""WineMag row filters (red-wine focus, drop catch-all provinces)."""
from __future__ import annotations

import pandas as pd

from wineclimate.winemag.constants import (
    DROP_PROVINCE_OR_REGION1_OTHER,
    DROP_VARIETY_EXACT,
    EXPLICIT_WHITE_GRAPE_VARIETIES,
    NON_RED_VARIETY_RES,
)


def is_explicit_white_grape(variety: str) -> bool:
    """Exact catalog variety names that are white (audit: ``explicit_white_grape``)."""
    v = str(variety or "").strip()
    if not v or v.casefold() == "nan":
        return False
    return v.casefold() in EXPLICIT_WHITE_GRAPE_VARIETIES


def is_non_red_variety(variety: str) -> bool:
    v = str(variety).strip()
    if not v or v.lower() == "nan":
        return True
    if is_explicit_white_grape(v):
        return True
    return any(rx.search(v) for rx in NON_RED_VARIETY_RES)


def is_excluded_variety(variety: str) -> bool:
    v = str(variety).strip()
    if not v or v.casefold() == "nan":
        return True
    if v.casefold() in DROP_VARIETY_EXACT:
        return True
    return is_non_red_variety(v)


def drop_other_province_and_non_red(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    po = out["province"].fillna("").astype(str).str.strip().str.lower()
    r1 = out["region_1"].fillna("").astype(str).str.strip().str.lower()
    bad = po.isin(DROP_PROVINCE_OR_REGION1_OTHER) | (po.eq("") & r1.isin(DROP_PROVINCE_OR_REGION1_OTHER))
    out = out.loc[~bad].copy()
    v = out["variety"].fillna("").astype(str).str.strip()
    out = out.loc[~v.apply(is_excluded_variety)].copy()
    return out
