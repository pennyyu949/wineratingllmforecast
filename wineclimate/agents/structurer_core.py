"""Build Structurer output for one validate slice."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from utils.winemag_geo_centroids import province_centroid
from wineclimate.terroir.elevation import get_elevation_m
from wineclimate.agents.schemas.structurer import (
    MonthlySignal,
    RegionInfo,
    StructurerMeta,
    StructurerOutput,
    TerroirInfo,
    Trends,
    VineyardInfo,
    YearlyPoint,
)
from wineclimate.data.world.aggregate_yearly import (
    aggregate_yearly_for_slice,
    build_trends,
    monthly_rating_correlations,
)
from wineclimate.data.world.catalog import build_validate_catalog, is_validate_slice, load_validate_catalog
from wineclimate.data.world.filter import filter_to_validate_slices
from wineclimate.data.world.loaders import load_historical_climate
import logging

from wineclimate.rag.data_quality import assess_slice_data_quality_detailed

logger = logging.getLogger(__name__)
from wineclimate.winemag.paths import default_vineyard_xlsx_path
from wineclimate.winemag.vineyard import (
    load_national_vineyard_context,
    national_vineyard_area_ha_for_year,
)


def run_structurer(
    country: str,
    province: str,
    variety: str,
    *,
    ssp: str = "ssp126",
    catalog: pd.DataFrame | None = None,
) -> StructurerOutput:
    cat = catalog if catalog is not None else load_validate_catalog()
    if not is_validate_slice(country, province, variety, cat):
        raise ValueError(f"Not a validate slice (N>=100): {country} / {province} / {variety}")

    hist_all = load_historical_climate(ssp)
    hist = filter_to_validate_slices(hist_all, cat)
    row_meta = cat[
        (cat["country"] == country.strip())
        & (cat["province"] == province.strip())
        & (cat["variety"] == variety.strip())
    ].iloc[0]

    hist_sub = hist[
        (hist["Country"].astype(str).str.strip() == country.strip())
        & (hist["Province"].astype(str).str.strip() == province.strip())
        & (hist["Variety"].astype(str).str.strip() == variety.strip())
    ]
    yearly_df = aggregate_yearly_for_slice(hist, country, province, variety)
    trends_dict = build_trends(
        yearly_df, country=country, province=province, hist_df=hist, catalog=cat
    )
    dq_report = assess_slice_data_quality_detailed(
        yearly_df,
        hist_sub,
        catalog_n_samples=int(row_meta["n_samples"]),
        country=country.strip(),
    )
    quality_notes = list(dq_report.notes)
    for a in dq_report.anomalies:
        quality_notes.append(f"ANOMALY: {a}")
        logger.warning("Data quality anomaly %s/%s/%s: %s", country, province, variety, a)
    for w in dq_report.warnings:
        quality_notes.append(f"WARNING: {w}")
    if not dq_report.experiment_recommended:
        logger.info(
            "Slice %s/%s/%s not recommended for primary experiment (label=%s score=%s)",
            country,
            province,
            variety,
            dq_report.label,
            dq_report.score,
        )
    monthly = monthly_rating_correlations(hist, country, province, variety)

    coord = province_centroid(country, province)
    lat, lon = (coord[0], coord[1]) if coord else (None, None)
    v_path = default_vineyard_xlsx_path()
    v_rc, v_unit, v_by_year, v_latest = (
        load_national_vineyard_context(country, v_path)
        if v_path.is_file()
        else (None, None, {}, None)
    )

    yearly_series = [
        YearlyPoint(
            year=int(r["year"]),
            n_samples=int(r["n_samples"]),
            rating_mean=r["rating_mean"],
            rating_std=r["rating_std"],
            gs_mean_temp_c=r["gs_mean_temp_c"],
            gs_total_prec_mm=r["gs_total_prec_mm"],
            gs_mean_rsds_wm2=r.get("gs_mean_rsds_wm2"),
            gs_mean_huss_kgkg=r.get("gs_mean_huss_kgkg"),
            national_vineyard_area_ha=national_vineyard_area_ha_for_year(
                v_by_year, int(r["year"])
            ),
        )
        for _, r in yearly_df.iterrows()
    ]

    return StructurerOutput(
        region=RegionInfo(
            country=country.strip(),
            province=province.strip(),
            region_display=str(row_meta.get("region_display", province)),
            lat=lat,
            lon=lon,
        ),
        variety=variety.strip(),
        vineyard=VineyardInfo(
            region_country=v_rc,
            unit=v_unit or "ha",
            area_ha=v_latest,
        ),
        yearly_series=yearly_series,
        trends=Trends(**trends_dict),
        monthly_signals=[MonthlySignal(**m) for m in monthly],
        terroir=TerroirInfo(
            elevation_m=get_elevation_m(lat, lon, country=country, province=province),
        ),
        meta=StructurerMeta(
            ssp=ssp,
            n_samples_slice=int(row_meta["n_samples"]),
            data_quality=dq_report.label,
            data_quality_score=dq_report.score,
            experiment_recommended=dq_report.experiment_recommended,
            quality_notes=quality_notes,
        ),
    )
