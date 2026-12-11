"""Align future climate CSV to historical validate (Country, Province) keys."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import FUTURE_TARGET_YEARS, SSP_SCENARIO_IDS
from config import bridge_forecast_years, pre_csv_knot_climate_years, years_required_in_future_csv
from wineclimate.data.world.catalog import load_validate_catalog, province_keys_from_catalog
from wineclimate.data.world.climate_blob import climate_blob_from_row
from wineclimate.data.world.loaders import load_future_climate
from wineclimate.data.world.paths import future_coverage_report_path


def align_future_to_catalog(
    future_df: pd.DataFrame,
    catalog: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Inner join: keep only (Country, Province) present in historical validate catalog."""
    cat = catalog if catalog is not None else load_validate_catalog()
    prov = province_keys_from_catalog(cat).rename(
        columns={"country": "Country", "province": "Province"}
    )
    return future_df.merge(prov, on=["Country", "Province"], how="inner").copy()


def report_future_coverage(
    *,
    catalog: pd.DataFrame | None = None,
    write_path: Path | None = None,
) -> dict:
    cat = catalog if catalog is not None else load_validate_catalog()
    prov = province_keys_from_catalog(cat)
    expected_csv_years = years_required_in_future_csv()
    report: dict = {
        "provinces_in_catalog": len(prov),
        "target_years_all": list(FUTURE_TARGET_YEARS),
        "years_pre_csv_knot_climate": pre_csv_knot_climate_years(),
        "years_bridge_between_csv_knots": bridge_forecast_years(),
        "years_required_in_future_csv": expected_csv_years,
        "scenarios": {},
    }

    for ssp in SSP_SCENARIO_IDS:
        try:
            fut = load_future_climate(ssp)
        except FileNotFoundError as e:
            report["scenarios"][ssp] = {"error": str(e)}
            continue
        aligned = align_future_to_catalog(fut, cat)
        keys = prov.rename(columns={"country": "Country", "province": "Province"})
        missing = []
        for _, row in keys.iterrows():
            sub = aligned[
                (aligned["Country"] == row["Country"]) & (aligned["Province"] == row["Province"])
            ]
            have_years = set(pd.to_numeric(sub["Year"], errors="coerce").dropna().astype(int).tolist())
            need = set(expected_csv_years)
            if not need.issubset(have_years):
                missing.append(
                    {
                        "country": row["Country"],
                        "province": row["Province"],
                        "missing_years": sorted(need - have_years),
                    }
                )
        extra_provinces = set(zip(fut["Country"], fut["Province"])) - set(zip(keys["Country"], keys["Province"]))
        report["scenarios"][ssp] = {
            "rows_aligned": len(aligned),
            "province_year_gaps": missing[:50],
            "n_province_year_gaps": len(missing),
            "n_extra_future_only_provinces": len(extra_provinces),
        }

    out_path = write_path or future_coverage_report_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def future_climate_for_slice(
    future_df: pd.DataFrame,
    country: str,
    province: str,
    years: list[int] | None = None,
) -> dict[int, dict]:
    sub = future_df[
        (future_df["Country"].astype(str).str.strip() == country.strip())
        & (future_df["Province"].astype(str).str.strip() == province.strip())
    ]
    if years:
        sub = sub[sub["Year"].isin(years)]
    out: dict[int, dict] = {}
    for _, row in sub.iterrows():
        out[int(row["Year"])] = climate_blob_from_row(row)
    return out
