"""WineMag world CSV loaders, validate catalog, yearly aggregates."""
from wineclimate.data.world.aggregate_yearly import (
    aggregate_yearly_for_slice,
    classify_trend,
    growing_season_mean_temp,
    growing_season_total_prec_mm,
)
from wineclimate.data.world.align_future import align_future_to_catalog, report_future_coverage
from wineclimate.data.world.catalog import (
    build_validate_catalog,
    is_validate_slice,
    load_holdout_scrape_targets,
    load_slice_catalog,
    load_statistical_validate_catalog,
    load_validate_catalog,
    slice_key,
)
from wineclimate.data.world.filter import filter_to_validate_slices
from wineclimate.data.world.loaders import load_future_climate, load_historical_climate
from wineclimate.data.world.paths import future_climate_path, historical_climate_path

__all__ = [
    "aggregate_yearly_for_slice",
    "align_future_to_catalog",
    "build_validate_catalog",
    "classify_trend",
    "filter_to_validate_slices",
    "future_climate_path",
    "growing_season_mean_temp",
    "growing_season_total_prec_mm",
    "historical_climate_path",
    "is_validate_slice",
    "load_future_climate",
    "load_historical_climate",
    "load_holdout_scrape_targets",
    "load_slice_catalog",
    "load_statistical_validate_catalog",
    "load_validate_catalog",
    "report_future_coverage",
    "slice_key",
]
