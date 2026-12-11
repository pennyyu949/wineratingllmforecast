"""
Data processing functions for extracting ratings and climate data.
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional, List


def get_historical_ratings_by_variety(df: pd.DataFrame, grape_variety: str, 
                                      max_year: int) -> pd.DataFrame:
    """
    Get aggregated historical ratings for a grape variety (across all wineries).
    Returns DataFrame grouped by year with rating statistics.
    """
    # Filter historical data for this grape variety
    historical = df[
        (df['grape_variety'] == grape_variety) &
        (df['Yr'] <= max_year) &
        (df['rating'].notna())
    ].copy()
    
    if len(historical) == 0:
        return pd.DataFrame()
    
    # Group by Yr and grape_variety, calculate statistics
    grouped = historical.groupby(['Yr', 'grape_variety']).agg({
        'rating': ['mean', 'std', 'min', 'max', 'count']
    }).reset_index()
    
    # Flatten column names
    grouped.columns = ['Yr', 'grape_variety', 'rating_mean', 'rating_std', 
                       'rating_min', 'rating_max', 'rating_count']
    
    return grouped.sort_values('Yr')


def get_historical_climate(df: pd.DataFrame, winery: str, grape_variety: str,
                          max_year: int) -> Dict[int, Dict]:
    """
    Get historical climate data for a winery and grape variety.
    Returns dict mapping year -> climate data.
    
    For historical years (< 2022), use winery-specific data.
    For future years (>= 2022), use aggregated data (Winery may be NaN).
    """
    # Normalize column names (handle case-insensitive matching)
    winery_col = 'Winery' if 'Winery' in df.columns else ('winery' if 'winery' in df.columns else None)
    yr_col = 'Yr' if 'Yr' in df.columns else ('yr' if 'yr' in df.columns else None)
    
    if not all([winery_col, yr_col]):
        raise ValueError(f"Missing required columns. Available: {list(df.columns)}")
    
    # Get historical data (before 2022) with winery match
    historical = df[
        (df[winery_col] == winery) &
        (df['grape_variety'] == grape_variety) &
        (df[yr_col] < 2022)
    ].copy()
    
    # Get future data (>= 2022) without winery requirement (aggregated)
    future = df[
        (df['grape_variety'] == grape_variety) &
        (df[yr_col] >= 2022) &
        (df[yr_col] <= max_year)
    ].copy()
    
    # Combine
    combined = pd.concat([historical, future], ignore_index=True)
    
    climate_data = {}
    
    for year in combined[yr_col].unique():
        year_data = combined[combined[yr_col] == year].iloc[0]
        
        # Extract monthly climate features
        climate = {
            'temperature': {},
            'precipitation': {},
            'wind': {},
            'rsds': {},
            'humidity': {}
        }
        
        for month in range(1, 13):
            month_str = f'{month:02d}'
            climate['temperature'][month] = year_data.get(f'temperature_month{month_str}', np.nan)
            climate['precipitation'][month] = year_data.get(f'precipitation_month{month_str}', np.nan)
            climate['wind'][month] = year_data.get(f'wind_month{month_str}', np.nan)
            climate['rsds'][month] = year_data.get(f'rsds_month{month_str}', np.nan)
            climate['humidity'][month] = year_data.get(f'humidity_month{month_str}', np.nan)
        
        climate_data[int(year)] = climate
    
    return climate_data


def get_historical_climate_by_variety(df: pd.DataFrame, grape_variety: str,
                                     max_year: int) -> Dict[int, Dict]:
    """
    Get aggregated historical climate data for a grape variety (across all wineries).
    Returns dict mapping year -> climate data.
    """
    # Normalize column names (handle case-insensitive matching)
    yr_col = 'Yr' if 'Yr' in df.columns else ('yr' if 'yr' in df.columns else None)
    
    if not yr_col:
        raise ValueError(f"Missing required column 'Yr'. Available: {list(df.columns)}")
    
    # Get all data for this grape variety
    variety_data = df[
        (df['grape_variety'] == grape_variety) &
        (df[yr_col] <= max_year)
    ].copy()
    
    if len(variety_data) == 0:
        return {}
    
    climate_data = {}
    
    for year in variety_data[yr_col].unique():
        year_data = variety_data[variety_data[yr_col] == year].iloc[0]
        
        # Extract monthly climate features
        climate = {
            'temperature': {},
            'precipitation': {},
            'wind': {},
            'rsds': {},
            'humidity': {}
        }
        
        for month in range(1, 13):
            month_str = f'{month:02d}'
            climate['temperature'][month] = year_data.get(f'temperature_month{month_str}', np.nan)
            climate['precipitation'][month] = year_data.get(f'precipitation_month{month_str}', np.nan)
            climate['wind'][month] = year_data.get(f'wind_month{month_str}', np.nan)
            climate['rsds'][month] = year_data.get(f'rsds_month{month_str}', np.nan)
            climate['humidity'][month] = year_data.get(f'humidity_month{month_str}', np.nan)
        
        climate_data[int(year)] = climate
    
    return climate_data


def get_target_year_climate(df: pd.DataFrame, winery: str, grape_variety: str,
                            target_year: int) -> Optional[Dict]:
    """
    Get climate data for target prediction year.
    
    Strategy:
    1. First: try exact match with winery and grape_variety
    2. If not found: use aggregated data for that year and grape_variety
       (This handles cases where winery-specific data doesn't exist for that year)
    """
    # Normalize column names (handle case-insensitive matching)
    winery_col = 'Winery' if 'Winery' in df.columns else ('winery' if 'winery' in df.columns else None)
    yr_col = 'Yr' if 'Yr' in df.columns else ('yr' if 'yr' in df.columns else None)
    
    if not all([winery_col, yr_col]):
        raise ValueError(f"Missing required columns. Available: {list(df.columns)}")
    
    # Try exact match first (winery-specific data)
    target_data = df[
        (df[winery_col] == winery) &
        (df['grape_variety'] == grape_variety) &
        (df[yr_col] == target_year)
    ]
    
    # If not found, use aggregated data for that year and grape_variety
    # (This works for both historical and future years)
    if len(target_data) == 0:
        target_data = df[
            (df['grape_variety'] == grape_variety) &
            (df[yr_col] == target_year)
        ]
    
    if len(target_data) == 0:
        return None
    
    year_data = target_data.iloc[0]
    
    climate = {
        'temperature': {},
        'precipitation': {},
        'wind': {},
        'rsds': {},
        'humidity': {}
    }
    
    for month in range(1, 13):
        month_str = f'{month:02d}'
        climate['temperature'][month] = year_data.get(f'temperature_month{month_str}', np.nan)
        climate['precipitation'][month] = year_data.get(f'precipitation_month{month_str}', np.nan)
        climate['wind'][month] = year_data.get(f'wind_month{month_str}', np.nan)
        climate['rsds'][month] = year_data.get(f'rsds_month{month_str}', np.nan)
        climate['humidity'][month] = year_data.get(f'humidity_month{month_str}', np.nan)
    
    return climate


def get_true_rating(df: pd.DataFrame, grape_variety: str,
                   target_year: int) -> Optional[float]:
    """
    Get aggregated true rating for a grape variety and year if available in data.
    
    Note: Only returns true ratings for historical years (< 2022). 
    Future years (>= 2022) should not have true ratings and will return None.
    """
    # Normalize column names (handle case-insensitive matching)
    yr_col = 'Yr' if 'Yr' in df.columns else ('yr' if 'yr' in df.columns else None)
    rating_col = 'rating' if 'rating' in df.columns else ('Rating' if 'Rating' in df.columns else None)
    
    if not all([yr_col, rating_col]):
        raise ValueError(f"Missing required columns. Available: {list(df.columns)}")
    
    # Only return true ratings for historical years (< 2022)
    # Future years (>= 2022) should not have true ratings
    if target_year >= 2022:
        return None
    
    true_data = df[
        (df['grape_variety'] == grape_variety) &
        (df[yr_col] == target_year) &
        (df[rating_col].notna())
    ]
    
    if len(true_data) > 0:
        # Return mean rating across all wineries
        return float(true_data[rating_col].mean())
    return None


def get_available_validation_years(df: pd.DataFrame) -> List[int]:
    """
    Get all years < 2022 that have true rating data (for validation).
    Returns sorted list of years.
    """
    # Normalize column names (handle case-insensitive matching)
    yr_col = 'Yr' if 'Yr' in df.columns else ('yr' if 'yr' in df.columns else None)
    rating_col = 'rating' if 'rating' in df.columns else ('Rating' if 'Rating' in df.columns else None)
    
    if not all([yr_col, rating_col]):
        raise ValueError(f"Missing required columns. Available: {list(df.columns)}")
    
    validation_data = df[
        (df[yr_col] < 2022) &
        (df[rating_col].notna())
    ]
    
    if len(validation_data) == 0:
        return []
    
    # Get unique years
    validation_years = sorted(validation_data[yr_col].unique().tolist())
    return [int(year) for year in validation_years]


def get_earliest_five_years_for_few_shot(df: pd.DataFrame, grape_variety: str) -> Dict[int, Dict]:
    """
    Get the earliest 5 years with rating data for few-shot prompting.
    Returns a dictionary mapping year -> {
        'year': int,
        'rating': float (mean rating for that year),
        'climate': Dict (climate data for that year)
    }
    
    Args:
        df: DataFrame with wine data
        grape_variety: Grape variety to filter by
    
    Returns:
        Dictionary with earliest 5 years' data, or empty dict if not enough data
    """
    # Normalize column names (handle case-insensitive matching)
    yr_col = 'Yr' if 'Yr' in df.columns else ('yr' if 'yr' in df.columns else None)
    rating_col = 'rating' if 'rating' in df.columns else ('Rating' if 'Rating' in df.columns else None)
    
    if not all([yr_col, rating_col]):
        raise ValueError(f"Missing required columns. Available: {list(df.columns)}")
    
    # Filter for this grape variety with rating data
    variety_data = df[
        (df['grape_variety'] == grape_variety) &
        (df[rating_col].notna())
    ].copy()
    
    if len(variety_data) == 0:
        return {}
    
    # Get unique years with ratings, sorted
    years_with_ratings = sorted(variety_data[yr_col].unique().tolist())
    
    if len(years_with_ratings) == 0:
        return {}
    
    # Take earliest 5 years
    earliest_years = years_with_ratings[:5]
    
    result = {}
    for year in earliest_years:
        year_data = variety_data[variety_data[yr_col] == year]
        
        # Get mean rating for this year
        mean_rating = float(year_data[rating_col].mean())
        
        # Get climate data (use first row's climate data for this year)
        sample_row = year_data.iloc[0]
        climate = {
            'temperature': {},
            'precipitation': {},
            'wind': {},
            'rsds': {},
            'humidity': {}
        }
        
        for month in range(1, 13):
            month_str = f'{month:02d}'
            climate['temperature'][month] = sample_row.get(f'temperature_month{month_str}', np.nan)
            climate['precipitation'][month] = sample_row.get(f'precipitation_month{month_str}', np.nan)
            climate['wind'][month] = sample_row.get(f'wind_month{month_str}', np.nan)
            climate['rsds'][month] = sample_row.get(f'rsds_month{month_str}', np.nan)
            climate['humidity'][month] = sample_row.get(f'humidity_month{month_str}', np.nan)
        
        result[int(year)] = {
            'year': int(year),
            'rating': mean_rating,
            'climate': climate
        }
    
    return result


def format_climate_summary(climate: Dict, year: Optional[int] = None, 
                           hemisphere: str = 'northern') -> str:
    """Format climate data as a readable summary."""
    lines = []
    if year:
        lines.append(f"Year {year} Climate Data:")
    else:
        lines.append("Climate Data:")
    
    # Growing season months (April to October for Northern Hemisphere, October to April for Southern)
    if hemisphere.lower() == 'southern':
        growing_months = [10, 11, 12, 1, 2, 3, 4]  # October to April
    else:
        growing_months = [4, 5, 6, 7, 8, 9, 10]  # April to October
    
    # Month names for display
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    # Temperature
    temps = [climate['temperature'].get(m, np.nan) for m in growing_months]
    avg_temp = np.nanmean(temps)
    lines.append(f"  Growing Season Avg Temperature: {avg_temp:.2f}°C")
    lines.append(f"  Monthly Temperatures:")
    for month, temp in zip(growing_months, temps):
        month_name = month_names[month - 1]
        temp_str = f"{temp:.2f}°C" if not np.isnan(temp) else 'N/A'
        lines.append(f"    {month_name}: {temp_str}")
    
    from wineclimate.data.world.climate_units import monthly_precip_mm

    yr = int(year) if year is not None else 2000
    precs = [climate["precipitation"].get(m, np.nan) for m in growing_months]
    precs_mm = [
        monthly_precip_mm(p, yr, m) if not np.isnan(p) else np.nan
        for m, p in zip(growing_months, precs)
    ]
    total_prec = np.nansum(precs_mm)
    lines.append(f"  Growing Season Total Precipitation: {total_prec:.2f} mm")
    lines.append(f"  Monthly Precipitation:")
    for month, prec_mm in zip(growing_months, precs_mm):
        month_name = month_names[month - 1]
        prec_str = f"{prec_mm:.2f} mm" if not np.isnan(prec_mm) else 'N/A'
        lines.append(f"    {month_name}: {prec_str}")
    
    # Wind
    winds = [climate['wind'].get(m, np.nan) for m in growing_months]
    avg_wind = np.nanmean(winds)
    lines.append(f"  Growing Season Avg Wind Speed: {avg_wind:.2f} m/s")
    lines.append(f"  Monthly Wind Speed:")
    for month, wind in zip(growing_months, winds):
        month_name = month_names[month - 1]
        wind_str = f"{wind:.2f} m/s" if not np.isnan(wind) else 'N/A'
        lines.append(f"    {month_name}: {wind_str}")
    
    # Solar radiation
    rsds = [climate['rsds'].get(m, np.nan) for m in growing_months]
    avg_rsds = np.nanmean(rsds)
    lines.append(f"  Growing Season Avg Solar Radiation: {avg_rsds:.2f} W/m²")
    lines.append(f"  Monthly Solar Radiation:")
    for month, rsd in zip(growing_months, rsds):
        month_name = month_names[month - 1]
        rsd_str = f"{rsd:.2f} W/m²" if not np.isnan(rsd) else 'N/A'
        lines.append(f"    {month_name}: {rsd_str}")
    
    # Humidity
    humidity = [climate['humidity'].get(m, np.nan) for m in growing_months]
    avg_humidity = np.nanmean(humidity)
    lines.append(f"  Growing Season Avg Specific Humidity (huss): {avg_humidity:.6f} kg/kg")
    lines.append(f"  Monthly Humidity:")
    for month, hum in zip(growing_months, humidity):
        month_name = month_names[month - 1]
        hum_str = f"{hum:.4f} kg/kg" if not np.isnan(hum) else 'N/A'
        lines.append(f"    {month_name}: {hum_str}")
    
    return '\n'.join(lines)
