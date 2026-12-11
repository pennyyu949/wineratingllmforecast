"""Gate LLM experiments by data-quality / anomaly rules."""
from __future__ import annotations

import pandas as pd

from config import EXPERIMENT_REQUIRE_RECOMMENDED
from wineclimate.data.world.aggregate_yearly import aggregate_yearly_for_slice
from wineclimate.data.world.catalog import is_validate_slice, load_validate_catalog
from wineclimate.winemag.filters import is_excluded_variety
from wineclimate.data.world.filter import filter_to_validate_slices
from wineclimate.data.world.loaders import load_historical_climate
from wineclimate.rag.data_quality import DataQualityReport, assess_slice_data_quality_detailed


def assess_slice_eligibility(
    country: str,
    province: str,
    variety: str,
    *,
    ssp: str = "ssp126",
    catalog: pd.DataFrame | None = None,
    hist_filtered: pd.DataFrame | None = None,
) -> DataQualityReport:
    """Assess slice without running LLM (same rules as Structurer meta)."""
    cat = catalog if catalog is not None else load_validate_catalog()
    if not is_validate_slice(country, province, variety, cat):
        rep = DataQualityReport(
            label="low",
            score=0,
            experiment_recommended=False,
            uncertainty_rag_recommended=True,
        )
        rep.anomalies.append("not a validate catalog slice")
        return rep

    row_meta = cat[
        (cat["country"] == country.strip())
        & (cat["province"] == province.strip())
        & (cat["variety"] == variety.strip())
    ].iloc[0]

    if hist_filtered is not None:
        hist = hist_filtered
    else:
        hist = filter_to_validate_slices(load_historical_climate(ssp), cat)
    hist_sub = hist[
        (hist["Country"].astype(str).str.strip() == country.strip())
        & (hist["Province"].astype(str).str.strip() == province.strip())
        & (hist["Variety"].astype(str).str.strip() == variety.strip())
    ]
    yearly_df = aggregate_yearly_for_slice(hist, country, province, variety)
    return assess_slice_data_quality_detailed(
        yearly_df,
        hist_sub,
        catalog_n_samples=int(row_meta["n_samples"]),
        country=country.strip(),
    )


def require_experiment_eligible(
    country: str,
    province: str,
    variety: str,
    *,
    ssp: str = "ssp126",
    allow_override: bool = False,
) -> DataQualityReport:
    """
    Raise ValueError if slice must not enter primary LLM benchmark runs.

    Set env ``EXPERIMENT_REQUIRE_RECOMMENDED=0`` or ``allow_override=True`` to skip.
    """
    report = assess_slice_eligibility(country, province, variety, ssp=ssp)
    if allow_override or not EXPERIMENT_REQUIRE_RECOMMENDED:
        return report
    if report.anomalies:
        raise ValueError(
            f"Slice {country}/{province}/{variety} has data anomalies: "
            + "; ".join(report.anomalies[:3])
        )
    if not report.experiment_recommended:
        raise ValueError(
            f"Slice {country}/{province}/{variety} not recommended for experiment "
            f"(quality={report.label}, score={report.score})"
        )
    return report


def filter_catalog_for_experiment(
    catalog: pd.DataFrame | None = None,
    *,
    ssp: str = "ssp126",
    only_recommended: bool = True,
    exclude_anomalies: bool = True,
) -> pd.DataFrame:
    """Return catalog rows eligible for benchmark LLM runs."""
    cat = catalog if catalog is not None else load_validate_catalog()
    if cat.empty:
        return cat.copy()

    hist_filtered = filter_to_validate_slices(load_historical_climate(ssp), cat)
    kept = []
    for _, row in cat.iterrows():
        if is_excluded_variety(str(row["variety"])):
            continue
        rep = assess_slice_eligibility(
            str(row["country"]),
            str(row["province"]),
            str(row["variety"]),
            ssp=ssp,
            catalog=cat,
            hist_filtered=hist_filtered,
        )
        if exclude_anomalies and rep.anomalies:
            continue
        if only_recommended and not rep.experiment_recommended:
            continue
        kept.append(row)
    if not kept:
        return cat.iloc[0:0].copy()
    return pd.DataFrame(kept).reset_index(drop=True)
