"""Aggregate meteorologist runs into intervals and map layers."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wineclimate.agents.schemas.meteorologist import MeteorologistOutput
from wineclimate.data.world.catalog import load_validate_catalog
from wineclimate.winemag.rating_aggregate import build_prediction_intervals
from utils.winemag_geo_centroids import province_centroid


def build_rating_intervals(runs: list[MeteorologistOutput | dict]) -> list[dict[str, Any]]:
    """Align predicted ratings to 0–100 and aggregate by (ssp, year) with ``rating_mean``."""
    dict_runs: list[dict[str, Any]] = []
    for run in runs:
        if isinstance(run, dict):
            dict_runs.append(run)
        else:
            dict_runs.append(run.model_dump(mode="json"))
    return build_prediction_intervals(dict_runs)


def build_scenario_comparison(intervals: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(intervals)


def build_global_map_layers(
    catalog: pd.DataFrame | None = None,
    meteorologist_runs_2080: list[MeteorologistOutput | dict] | None = None,
) -> dict[str, Any]:
    cat = catalog if catalog is not None else load_validate_catalog()
    current = []
    for _, row in cat.iterrows():
        c, p, v = row["country"], row["province"], row["variety"]
        coord = province_centroid(str(c), str(p))
        current.append(
            {
                "country": c,
                "province": p,
                "variety": v,
                "n_samples": int(row["n_samples"]),
                "lat": coord[0] if coord else None,
                "lon": coord[1] if coord else None,
            }
        )

    future_2080 = []
    if meteorologist_runs_2080:
        for run in meteorologist_runs_2080:
            if isinstance(run, dict):
                from models.validation import normalize_meteorologist_result

                run = MeteorologistOutput.model_validate(normalize_meteorologist_result(run))
            pred2080 = next((p for p in run.predictions if p.year == 2080), None)
            coord = province_centroid(run.country, run.province)
            future_2080.append(
                {
                    "country": run.country,
                    "province": run.province,
                    "variety": run.variety,
                    "predicted_rating_2080": pred2080.predicted_rating if pred2080 else None,
                    "growth_suitability_2080": pred2080.growth_suitability if pred2080 else None,
                    "top_alternative_variety_2080": (
                        run.variety_recommendations_2080[0].model_dump()
                        if run.variety_recommendations_2080
                        else None
                    ),
                    "lat": coord[0] if coord else None,
                    "lon": coord[1] if coord else None,
                }
            )

    return {"current_varieties": current, "future_2080": future_2080}
