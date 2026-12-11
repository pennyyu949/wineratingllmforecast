"""
WineMag 130k — data prep, validate-pair catalog, maps (decoupled from Streamlit UI).
"""
from wineclimate.winemag.catalog import (
    build_validate_provinces_table,
    catalog_from_prepared,
    format_province_varieties,
    whole_world_province_varieties_table,
)
from wineclimate.winemag.constants import (
    DEFAULT_VARIETY_MERGE_THRESHOLD,
    ENABLE_SAMPLE_LLM_GEO,
    MIN_SAMPLES_PER_SLICE,
    PREP_DATA_CACHE_VERSION,
    REGION_MERGE_HIGH,
    REGION_MERGE_LOW,
    WHOLE_WORLD_CHOICE,
)
from wineclimate.winemag.geo_cache import (
    attach_sample_geo,
    country_for_llm,
    ensure_sample_geo_cache_file,
    load_sample_geo_cache,
    resolve_sample_geocode_with_llm,
    sample_geo_key,
    save_sample_geo_cache,
)
from wineclimate.winemag.paths import (
    default_csv_path,
    default_sample_geo_cache_path,
    default_vineyard_xlsx_path,
)
from wineclimate.winemag.prepare import prepare_winemag_frame
from wineclimate.winemag.ratings import yearly_rating_summary
from wineclimate.winemag.vineyard import load_vineyard_prepared, resolve_vineyard_region_country, vineyard_series_for_country

__all__ = [
    "DEFAULT_VARIETY_MERGE_THRESHOLD",
    "ENABLE_SAMPLE_LLM_GEO",
    "MIN_SAMPLES_PER_SLICE",
    "PREP_DATA_CACHE_VERSION",
    "REGION_MERGE_HIGH",
    "REGION_MERGE_LOW",
    "WHOLE_WORLD_CHOICE",
    "attach_sample_geo",
    "build_validate_provinces_table",
    "catalog_from_prepared",
    "country_for_llm",
    "default_csv_path",
    "default_sample_geo_cache_path",
    "default_vineyard_xlsx_path",
    "ensure_sample_geo_cache_file",
    "format_province_varieties",
    "load_sample_geo_cache",
    "load_vineyard_prepared",
    "prepare_winemag_frame",
    "resolve_sample_geocode_with_llm",
    "resolve_vineyard_region_country",
    "sample_geo_key",
    "save_sample_geo_cache",
    "vineyard_series_for_country",
    "whole_world_province_varieties_table",
    "yearly_rating_summary",
]
