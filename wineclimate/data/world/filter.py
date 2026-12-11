"""Filter rows to validate slices only (N>=100)."""
from __future__ import annotations

import pandas as pd


def filter_to_validate_slices(df: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    if catalog.empty or df.empty:
        return df.iloc[0:0].copy()
    keys = catalog[["country", "province", "variety"]].drop_duplicates()
    keys = keys.rename(
        columns={"country": "Country", "province": "Province", "variety": "Variety"}
    )
    merged = df.merge(keys, on=["Country", "Province", "Variety"], how="inner")
    return merged.copy()
