"""Pydantic schemas for Structurer agent."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TrendLabel = Literal["steady", "grow", "down"]


class RegionInfo(BaseModel):
    country: str
    province: str
    region_display: str
    lat: float | None = None
    lon: float | None = None


class VineyardInfo(BaseModel):
    """National grape area (``vineyard.xlsx``), not province/variety."""

    region_country: str | None = None
    unit: str = "ha"
    area_ha: float | None = None  # latest stat year in the xlsx


class YearlyPoint(BaseModel):
    year: int
    n_samples: int
    rating_mean: float | None = None
    rating_std: float | None = None
    gs_mean_temp_c: float | None = None
    gs_total_prec_mm: float | None = None
    gs_mean_rsds_wm2: float | None = None
    gs_mean_huss_kgkg: float | None = None
    national_vineyard_area_ha: float | None = None


class Trends(BaseModel):
    rating: TrendLabel = "steady"
    gs_temp: TrendLabel = "steady"
    gs_prec: TrendLabel = "steady"
    gs_rsds: TrendLabel = "steady"
    gs_huss: TrendLabel = "steady"


class MonthlySignal(BaseModel):
    month: int
    temp_corr_with_rating: float | None = None
    prec_corr_with_rating: float | None = None


class TerroirInfo(BaseModel):
    elevation_m: float | None = None


class StructurerMeta(BaseModel):
    data_version: str = "1"
    ssp: str = "ssp126"
    n_samples_slice: int = 0
    data_quality: Literal["high", "medium", "low"] = "medium"
    data_quality_score: int | None = None
    experiment_recommended: bool = True
    quality_notes: list[str] = Field(default_factory=list)


class StructurerOutput(BaseModel):
    region: RegionInfo
    variety: str
    vineyard: VineyardInfo = Field(default_factory=VineyardInfo)
    yearly_series: list[YearlyPoint] = Field(default_factory=list)
    trends: Trends = Field(default_factory=Trends)
    monthly_signals: list[MonthlySignal] = Field(default_factory=list)
    terroir: TerroirInfo = Field(default_factory=TerroirInfo)
    meta: StructurerMeta = Field(default_factory=StructurerMeta)

    def model_dump_json_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
