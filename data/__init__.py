"""
Data loading and processing modules.
"""

from .loaders import load_ssp_data
from .processors import (
    get_historical_ratings_by_variety,
    get_historical_climate,
    get_historical_climate_by_variety,
    get_target_year_climate,
    get_true_rating,
    format_climate_summary,
    get_available_validation_years,
    get_earliest_five_years_for_few_shot
)

__all__ = [
    'load_ssp_data',
    'get_historical_ratings_by_variety',
    'get_historical_climate',
    'get_historical_climate_by_variety',
    'get_target_year_climate',
    'get_true_rating',
    'format_climate_summary',
    'get_available_validation_years',
    'get_earliest_five_years_for_few_shot'
]
