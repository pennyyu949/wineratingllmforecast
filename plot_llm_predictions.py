#!/usr/bin/env python3
"""
Plot LLM-based wine rating predictions for different SSP scenarios.
Similar structure to plot_merged_results.py but for LLM predictions.
"""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')

import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
from utils.grape_variety_info import get_variety_info
from config import PREPROCESSED_DIRS
import matplotlib.colors as mcolors


def load_llm_predictions(llm_predictions_dir: Path, prompt_technique: str = None) -> Dict[str, pd.DataFrame]:
    """
    Load LLM prediction CSV files.
    
    Args:
        llm_predictions_dir: Directory containing LLM prediction CSV files
        prompt_technique: Prompt technique used (e.g., 'few-shot', 'meta-prompt', 'none').
                         If None, will try to auto-detect from available files.
    
    Returns:
        Dict mapping variety_name to DataFrame with all SSP scenarios
    """
    # Try to load predictions_all_scenarios file first
    if prompt_technique:
        all_scenarios_file = llm_predictions_dir / f'predictions_all_scenarios_{prompt_technique}.csv'
    else:
        # Auto-detect: try common prompt techniques
        for technique in ['few-shot', 'meta-prompt', 'none']:
            candidate_file = llm_predictions_dir / f'predictions_all_scenarios_{technique}.csv'
            if candidate_file.exists():
                all_scenarios_file = candidate_file
                prompt_technique = technique
                print(f"Auto-detected prompt technique: {prompt_technique}")
                break
        else:
            # Fallback to old format
            all_scenarios_file = llm_predictions_dir / 'predictions_all_scenarios.csv'
    
    if all_scenarios_file.exists():
        df_all = pd.read_csv(all_scenarios_file)
        varieties = {}
        for variety in df_all['Grape_variety'].unique():
            variety_df = df_all[df_all['Grape_variety'] == variety].copy()
            varieties[variety] = variety_df
        return varieties
    
    # Otherwise, load individual scenario files
    if prompt_technique:
        scenario_files = {
            'ssp126': llm_predictions_dir / f'predictions_ssp126_{prompt_technique}.csv',
            'ssp245': llm_predictions_dir / f'predictions_ssp245_{prompt_technique}.csv',
            'ssp585': llm_predictions_dir / f'predictions_ssp585_{prompt_technique}.csv'
        }
    else:
        # Auto-detect: try to find files with prompt technique
        found_technique = None
        for technique in ['few-shot', 'meta-prompt', 'none']:
            test_file = llm_predictions_dir / f'predictions_ssp126_{technique}.csv'
            if test_file.exists():
                found_technique = technique
                print(f"Auto-detected prompt technique: {found_technique}")
                break
        
        if found_technique:
            scenario_files = {
                'ssp126': llm_predictions_dir / f'predictions_ssp126_{found_technique}.csv',
                'ssp245': llm_predictions_dir / f'predictions_ssp245_{found_technique}.csv',
                'ssp585': llm_predictions_dir / f'predictions_ssp585_{found_technique}.csv'
            }
            prompt_technique = found_technique
        else:
            # Fallback to old format
            scenario_files = {
                'ssp126': llm_predictions_dir / 'predictions_ssp126.csv',
                'ssp245': llm_predictions_dir / 'predictions_ssp245.csv',
                'ssp585': llm_predictions_dir / 'predictions_ssp585.csv'
            }
    
    all_data = []
    for scenario, file_path in scenario_files.items():
        if file_path.exists():
            df = pd.read_csv(file_path)
            all_data.append(df)
    
    if not all_data:
        raise ValueError(f"No LLM prediction files found in {llm_predictions_dir} (tried prompt_technique={prompt_technique})")
    
    df_all = pd.concat(all_data, ignore_index=True)
    varieties = {}
    for variety in df_all['Grape_variety'].unique():
        variety_df = df_all[df_all['Grape_variety'] == variety].copy()
        varieties[variety] = variety_df
    
    return varieties


def convert_llm_predictions_to_result_dfs(variety_df: pd.DataFrame, variety_name: str) -> List[Tuple[pd.DataFrame, str, str, dict]]:
    """
    Convert LLM predictions DataFrame into separate DataFrames for each SSP scenario.
    
    Args:
        variety_df: DataFrame with LLM predictions for a variety
        variety_name: Name of the grape variety
    
    Returns:
        List of tuples: [(df_ssp126, color, label, metadata), (df_ssp245, color, label, metadata), (df_ssp585, color, label, metadata)]
        where metadata contains additional info like Growth_suitability, Is_variety_suitable, etc.
    """
    # SSP scenario colors and labels
    ssp_configs = {
        'ssp126': {
            'color': '#13B187',  # Green - Low carbon pathway
            'label': 'SSP1-2.6 (Low carbon pathway)'
        },
        'ssp245': {
            'color': '#E9A449',  # Orange - Intermediate pathway
            'label': 'SSP2-4.5 (Intermediate pathway)'
        },
        'ssp585': {
            'color': '#D57979',  # Red - High carbon pathway
            'label': 'SSP5-8.5 (High carbon pathway)'
        }
    }
    
    result_dfs = []
    
    for ssp_scenario, config in ssp_configs.items():
        ssp_df = variety_df[variety_df['SSP_scenario'] == ssp_scenario].copy()
        
        if len(ssp_df) == 0:
            continue
        
        result_df = pd.DataFrame({
            'year': ssp_df['Year'],
            'Pred_rating': ssp_df['Pred_rating'],
            'True_rating': ssp_df['True_rating'].replace(0.0, np.nan)  # Replace 0.0 with NaN for missing values
        })
        
        # Add Growth_suitability if available
        if 'Growth_suitability' in ssp_df.columns:
            result_df['growth_suitability'] = pd.to_numeric(ssp_df['Growth_suitability'], errors='coerce')
            # Debug: print info about suitability data
            valid_count = result_df['growth_suitability'].notna().sum()
            total_count = len(result_df)
            if valid_count > 0:
                print(f"  {ssp_scenario}: Found {valid_count}/{total_count} valid growth_suitability values "
                      f"(range: {result_df['growth_suitability'].min():.2f}-{result_df['growth_suitability'].max():.2f})")
            else:
                print(f"  {ssp_scenario}: Warning - All growth_suitability values are NaN")
        else:
            print(f"  {ssp_scenario}: Warning - No 'Growth_suitability' column found in data")
        
        # Add Confidence if available
        if 'Confidence' in ssp_df.columns:
            result_df['confidence'] = pd.to_numeric(ssp_df['Confidence'], errors='coerce')
        
        # Store metadata for the final year (variety suitability info)
        metadata = {}
        final_year_df = ssp_df[ssp_df['Year'] == ssp_df['Year'].max()]
        if len(final_year_df) > 0:
            final_row = final_year_df.iloc[0]
            if pd.notna(final_row.get('Is_variety_suitable')):
                metadata['is_variety_suitable'] = final_row['Is_variety_suitable']
            if pd.notna(final_row.get('Suitability_reasoning')):
                metadata['suitability_reasoning'] = final_row['Suitability_reasoning']
            if pd.notna(final_row.get('Recommended_varieties')):
                metadata['recommended_varieties'] = final_row['Recommended_varieties']
        
        result_dfs.append((result_df, config['color'], config['label'], metadata))
    
    return result_dfs


def create_colormap_for_ssp(base_color_hex: str) -> mcolors.LinearSegmentedColormap:
    """
    Create a colormap for an SSP scenario based on its base color.
    The colormap goes from dark (low suitability) to bright (high suitability).
    Uses more extreme contrast for better visibility.
    
    Args:
        base_color_hex: Base color in hex format (e.g., '#13B187')
        
    Returns:
        LinearSegmentedColormap from dark to bright version of base color
    """
    # Convert base color to RGB
    base_rgb = mcolors.hex2color(base_color_hex)
    
    # Create very dark version (for low suitability, 0.0) - more extreme contrast
    dark_factor = 0.15  # Reduced from 0.3 for more contrast
    dark_rgb = tuple(c * dark_factor for c in base_rgb)
    
    # Create medium-dark version (for low-medium suitability, 0.33)
    medium_dark_factor = 0.4
    medium_dark_rgb = tuple(c * medium_dark_factor for c in base_rgb)
    
    # Create medium version (for medium suitability, 0.66)
    medium_factor = 0.7
    medium_rgb = tuple(c * medium_factor for c in base_rgb)
    
    # Base color is bright version (for high suitability, 1.0)
    bright_rgb = base_rgb
    
    # Create colormap with more contrast points
    colors = [dark_rgb, medium_dark_rgb, medium_rgb, bright_rgb]
    n_bins = 256
    cmap = mcolors.LinearSegmentedColormap.from_list(
        f'colormap_{base_color_hex}', colors, N=n_bins
    )
    return cmap


def adjust_color_brightness(color_hex: str, suitability: float) -> str:
    """
    Adjust color brightness based on growth_suitability.
    
    Args:
        color_hex: Base color in hex format (e.g., '#13B187')
        suitability: Growth suitability value (0-1), where 1 is most suitable
        
    Returns:
        Adjusted color in hex format (darker for low suitability, brighter for high suitability)
    """
    # Convert hex to RGB
    rgb = mcolors.hex2color(color_hex)
    
    # Map suitability (0-1) to brightness factor (0.3-1.0)
    # Low suitability (0) -> darker (0.3), High suitability (1) -> brighter (1.0)
    brightness_factor = 0.3 + (suitability * 0.7)
    
    # Adjust RGB values
    adjusted_rgb = tuple(min(1.0, c * brightness_factor) for c in rgb)
    
    # Convert back to hex
    return mcolors.rgb2hex(adjusted_rgb)


def plot_llm_predictions_multi_subplot(
    all_variety_result_dfs: Dict[str, List[Tuple[pd.DataFrame, str, str, dict]]],
    train_mean_path: Optional[str],
    region: str,
    split_year: int = 2017,
    historical_end_year: int = 2022,
    result_directory: str = 'llm_demonstration',
    smooth_sigma: float = 2.0,
    prompt_technique: str = None
) -> None:
    """
    Plot LLM predictions for all varieties in separate subplots.
    
    Args:
        all_variety_result_dfs: Dict mapping variety_name to list of (df, color, label, metadata) tuples
        train_mean_path: Path to CSV file with historical data
        region: Region name
        split_year: Year that separates training and validation
        historical_end_year: Last year of historical data
        result_directory: Directory to save results
        smooth_sigma: Smoothing parameter
    """
    FONT_SIZE_SMALL = 12
    FONT_SIZE_MEDIUM = 14
    FONT_SIZE_LARGE = 16
    FONT_SIZE_TITLE = 18
    FONT_SIZE_LEGEND = 10
    
    # Region-specific configurations
    REGION_CONFIGS = {
        'California': {
            'key_years': [2010, 2014, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1.1, 1.1, 1.1, 0.7, 0.7, 0.7],
            'smooth_sigma': 2.0
        },
        'Bordeaux': {
            'key_years': [1989, 1996, 2002, 2008, 2014, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1, 1, 1, 1, 1, 1, 0.7, 0.8, 0.8],
            'smooth_sigma': 2.0
        },
        'Burgundy': {
            'key_years': [2008, 2014, 2018, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1, 1, 1, 1, 0.7, 0.8, 0.8],
            'smooth_sigma': 2.0
        },
        'Rioja': {
            'key_years': [2010, 2014, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1.1, 1.1, 1.1, 0.7, 0.7, 0.7],
            'smooth_sigma': 2.0
        },
        'Toscana': {
            'key_years': [2003, 2008, 2014, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1, 1, 1, 1, 0.7, 0.8, 0.8],
            'smooth_sigma': 2.0
        },
        'South Australia': {
            'key_years': [2008, 2014, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1.1, 1.1, 1.1, 0.7, 0.7, 0.7],
            'smooth_sigma': 1.8
        },
        'Rheinland-Pfalz': {
            'key_years': [2009, 2014, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1.1, 1.1, 1.1, 0.7, 0.7, 0.7],
            'smooth_sigma': 2.0
        },
        'Coastal Region': {
            'key_years': [2012, 2016, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1.1, 1.1, 1.1, 0.7, 0.7, 0.7],
            'smooth_sigma': 2.0
        },
        'Central Valley': {
            'key_years': [2009, 2014, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1.1, 1.1, 1.1, 0.7, 0.7, 0.7],
            'smooth_sigma': 2.0
        },
        'default': {
            'key_years': [2010, 2014, 2020, 2030, 2050, 2080],
            'spacing_ratio': [1.1, 1.1, 1.1, 0.7, 0.7, 0.7],
            'smooth_sigma': 2.0
        }
    }
    
    config = REGION_CONFIGS.get(region, REGION_CONFIGS['default'])
    key_years = config['key_years']
    spacing_ratio = config['spacing_ratio']
    region_smooth_sigma = config.get('smooth_sigma', smooth_sigma)
    
    cum_ratio = np.cumsum([0] + spacing_ratio)
    cum_ratio = cum_ratio / cum_ratio[-1]
    year_to_pos_dict = {year: pos for year, pos in zip(key_years, cum_ratio[1:])}
    
    def year_to_uniform_position(year):
        """Convert a given year to its uniform position based on spacing ratio."""
        if year in year_to_pos_dict:
            return year_to_pos_dict[year]
        for i in range(len(key_years) - 1):
            if key_years[i] <= year <= key_years[i + 1]:
                ratio = (year - key_years[i]) / (key_years[i + 1] - key_years[i])
                return cum_ratio[i + 1] + ratio * (cum_ratio[i + 2] - cum_ratio[i + 1])
        return cum_ratio[1] if year < key_years[0] else cum_ratio[-1]
    
    # Load historical data
    historical_data_by_variety = {}
    if train_mean_path and os.path.exists(train_mean_path):
        try:
            hist_df = pd.read_csv(train_mean_path)
            if 'grape_variety' in hist_df.columns:
                hist_df.rename(columns={'Yr': 'year'}, inplace=True)
                for variety_name in all_variety_result_dfs.keys():
                    variety_hist = hist_df[
                        (hist_df['grape_variety'] == variety_name) & 
                        (hist_df['year'] <= historical_end_year)
                    ].copy()
                    if 'rating' in variety_hist.columns:
                        historical_data_by_variety[variety_name] = variety_hist[['year', 'rating']]
                        num_records = len(variety_hist)
                        num_years = variety_hist['year'].nunique()
                        year_range = f"{variety_hist['year'].min()}-{variety_hist['year'].max()}"
                        print(f"Loaded {num_records} historical records for {variety_name} "
                              f"({num_years} unique years, {year_range})")
        except Exception as e:
            print(f"Warning: Could not load historical data from {train_mean_path}: {e}")
    
    num_varieties = len(all_variety_result_dfs)
    subplot_height = 5.5
    fig_width = 20
    fig_height = subplot_height * num_varieties
    fig, axes = plt.subplots(num_varieties, 1, figsize=(fig_width, fig_height), sharex=True)
    if num_varieties == 1:
        axes = [axes]
    
    # Plot each variety in its own subplot
    for idx, (variety_name, result_dfs) in enumerate(all_variety_result_dfs.items()):
        ax = axes[idx]
        
        variety_hist_df = historical_data_by_variety.get(variety_name, pd.DataFrame())
    
        if len(variety_hist_df) > 0:
            hist_years = variety_hist_df['year'].values
            hist_ratings = variety_hist_df['rating'].values
            hist_positions = [year_to_uniform_position(y) for y in hist_years]
            
            if len(hist_positions) > 1:
                from scipy.stats import gaussian_kde
                positions_ratings = np.vstack([hist_positions, hist_ratings])
                density = gaussian_kde(positions_ratings)(positions_ratings)
                density_normalized = (density - density.min()) / (density.max() - density.min() + 1e-6)
                point_sizes = 30 - (30 - 10) * density_normalized
                alphas = 0.2 + (0.4 - 0.2) * density_normalized
                
                ax.scatter(hist_positions, hist_ratings,
                          c="#403990", s=point_sizes, alpha=alphas, zorder=2,
                          label='All historical wine ratings')
            
            # Calculate year statistics
            hist_stats = variety_hist_df.groupby('year')['rating'].agg(['mean', 'min', 'max']).reset_index()
            if len(hist_stats) > 0:
                hist_stats['position'] = hist_stats['year'].apply(year_to_uniform_position)
                stats_positions = hist_stats['position'].values
                mean_values = hist_stats['mean'].values
                
                ax.scatter(stats_positions, mean_values,
                          color="#403990", s=100, alpha=0.9, marker='o',
                          edgecolors='black', linewidths=1, zorder=5,
                          label='Average historical rating')
        
        # Plot LLM predictions for each SSP scenario
        for (result_df, color_pred, label, metadata) in result_dfs:
            # Use 'Pred_rating' column name (matching CSV format)
            rating_col = 'Pred_rating' if 'Pred_rating' in result_df.columns else 'pred_rating_0'
            
            # Sort by year to ensure correct order
            result_df = result_df.sort_values('year').copy()
            years = result_df['year'].values
            values = result_df[rating_col].values
            
            if len(years) < 2:
                continue
            
            x_arr = np.array([year_to_uniform_position(y) for y in years])
            y_arr = np.array(values)
            
            x_smooth = np.linspace(min(x_arr), max(x_arr), 200)
            y_smooth = np.interp(x_smooth, x_arr, y_arr)
            y_smooth = gaussian_filter1d(y_smooth, sigma=region_smooth_sigma)
            
            # Create colormap for this SSP scenario (always create, even if no suitability data)
            cmap = create_colormap_for_ssp(color_pred)
            
            # Get growth_suitability values for color mapping
            if 'growth_suitability' in result_df.columns:
                # Interpolate suitability values to match smoothed line
                suitability_values = result_df['growth_suitability'].values
                
                # Check if we have valid suitability data
                valid_suitability = ~np.isnan(suitability_values)
                if np.any(valid_suitability):
                    # Fill NaN values with mean of valid values, or 0.5 if all are NaN
                    mean_suitability = np.nanmean(suitability_values) if np.any(valid_suitability) else 0.5
                    suitability_values = np.nan_to_num(suitability_values, nan=mean_suitability)
                    
                    # Interpolate to match smoothed x coordinates
                    suitability_smooth = np.interp(x_smooth, x_arr, suitability_values)
                    
                    # Normalize suitability values to [0, 1] range for better color contrast
                    # This ensures the full colormap range is used, making differences more visible
                    min_suitability = np.nanmin(suitability_smooth)
                    max_suitability = np.nanmax(suitability_smooth)
                    if max_suitability > min_suitability:
                        # Normalize to [0, 1] using min-max scaling
                        suitability_smooth = (suitability_smooth - min_suitability) / (max_suitability - min_suitability)
                    else:
                        # All values are the same, set to 0.5 (middle of colormap)
                        suitability_smooth = np.full_like(suitability_smooth, 0.5)
                    
                    # Ensure values are in [0, 1] range
                    suitability_smooth = np.clip(suitability_smooth, 0.0, 1.0)
                    
                    # Plot line segments with colors based on suitability (segment-by-segment)
                    # This makes the colormap more visible
                    for i in range(len(x_smooth) - 1):
                        segment_x = [x_smooth[i], x_smooth[i+1]]
                        segment_y = [y_smooth[i], y_smooth[i+1]]
                        # Get suitability for this segment (use the starting point)
                        segment_suitability = suitability_smooth[i]
                        # Get color from colormap based on normalized suitability
                        segment_color = cmap(segment_suitability)
                        ax.plot(segment_x, segment_y, '--', color=segment_color, 
                               linewidth=3, alpha=0.9, label='', zorder=4)
                    
                    # Use average suitability for legend color (normalized)
                    avg_suitability_raw = np.nanmean(suitability_values)
                    # Normalize average suitability using same min-max as the line
                    if max_suitability > min_suitability:
                        avg_suitability = (avg_suitability_raw - min_suitability) / (max_suitability - min_suitability)
                    else:
                        avg_suitability = 0.5
                    avg_suitability = np.clip(avg_suitability, 0.0, 1.0)
                    legend_color = cmap(avg_suitability)
                    # Create a proxy line for legend with average color
                    ax.plot([], [], '--', color=legend_color, linewidth=3,
                           alpha=0.9, label=label, zorder=4)
                    
                    # Debug output
                    print(f"    Applied colormap to {label}: raw range={min_suitability:.3f}-{max_suitability:.3f}, "
                          f"normalized range={suitability_smooth.min():.3f}-{suitability_smooth.max():.3f}, "
                          f"avg normalized={avg_suitability:.3f}")
                else:
                    # All suitability values are NaN, use base color
                    print(f"    Warning: All growth_suitability values are NaN for {label}, using base color")
                    ax.plot(x_smooth, y_smooth, '--', color=color_pred, linewidth=3,
                           alpha=0.9, label=label, zorder=4)
            else:
                # No suitability data column, use base color
                print(f"    Warning: No growth_suitability column found for {label}, using base color")
                ax.plot(x_smooth, y_smooth, '--', color=color_pred, linewidth=3,
                       alpha=0.9, label=label, zorder=4)
            
        ax.set_title(f"{variety_name}", fontsize=FONT_SIZE_MEDIUM, fontweight='bold', pad=40)
        ax.set_ylabel("Wine rating", fontsize=FONT_SIZE_MEDIUM)
        ax.set_ylim(0, 5.5)
        ax.grid(False)
        
        handles, labels = ax.get_legend_handles_labels()
        # Remove duplicate labels
        seen = set()
        unique_handles = []
        unique_labels = []
        for handle, label in zip(handles, labels):
            if label not in seen:
                seen.add(label)
                unique_handles.append(handle)
                unique_labels.append(label)
        
        # Check if colormap is used by checking if any result_df has growth_suitability
        has_colormap = False
        for (result_df, _, _, _) in result_dfs:
            if 'growth_suitability' in result_df.columns:
                valid_suitability = result_df['growth_suitability'].notna().any()
                if valid_suitability:
                    has_colormap = True
                    break
        
        # Add color meaning note as the last legend entry if colormap is used
        if has_colormap and unique_handles:
            # Add an invisible line entry for the color meaning note
            note_handle = Line2D([0], [0], linestyle='None', marker='None', label='')
            note_label = "Line color intensity indicates growth suitability\n(darker = lower, brighter = higher)"
            unique_handles.append(note_handle)
            unique_labels.append(note_label)
        
        if unique_handles:
            ax.legend(unique_handles, unique_labels, loc='lower left', frameon=True, 
                     fontsize=FONT_SIZE_LEGEND)
        
        # Set X-axis range (extend right side to show last year clearly)
        x_min = year_to_uniform_position(key_years[0])
        x_max = year_to_uniform_position(key_years[-1])
        ax.set_xlim(x_min-0.02, x_max)
        
        y_min, y_max = ax.get_ylim()
        split_pos = year_to_uniform_position(split_year + 1)
        hist_end_pos = year_to_uniform_position(historical_end_year)
        
        x_lim_min = x_min - 0.02
        x_lim_max = x_max
        ax.axvspan(x_lim_min, split_pos, color='#D9C5E6', alpha=0.1, zorder=0)
        text_x_hist = (x_min + split_pos) / 2
        text_y_hist = y_max * 0.95
        ax.text(text_x_hist, text_y_hist, 'Historical training era',
                ha='center', va='top', fontsize=FONT_SIZE_SMALL,
                color='black', alpha=0.7, rotation=0, zorder=1,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='none', alpha=0.8, edgecolor='none'))
        ax.axvline(x=split_pos, color='grey', linestyle='--', linewidth=1.5, alpha=0.6, zorder=2)
        
        # Validation era
        ax.axvspan(split_pos, hist_end_pos, color='#E7FAEB', alpha=0.1, zorder=0)
        text_x_test = (split_pos + hist_end_pos) / 2
        text_y_test = y_max * 0.95
        ax.text(text_x_test, text_y_test, 'Validation era',
                ha='center', va='top', fontsize=FONT_SIZE_SMALL,
                color='black', alpha=0.7, rotation=0, zorder=1,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='none', alpha=0.8, edgecolor='none'))
        ax.axvline(x=hist_end_pos, color='grey', linestyle='--', linewidth=1.5, alpha=0.6, zorder=2)
        
        # Future projection era (use extended x_max)
        ax.axvspan(hist_end_pos, x_lim_max, color='#FAF2A8', alpha=0.1, zorder=0)
        text_x_future = (hist_end_pos + x_lim_max) / 2
        text_y_future = y_max * 0.95
        ax.text(text_x_future, text_y_future, 'Future projection era',
                ha='center', va='top', fontsize=FONT_SIZE_SMALL,
                color='black', alpha=0.7, rotation=0, zorder=1,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='none', alpha=0.8, edgecolor='none'))
        
        # Only show X-axis labels on the bottom subplot
        if idx < num_varieties - 1:
            ax.set_xticklabels([])
        else:
            display_years = list(key_years)
            if (split_year + 1) not in display_years:
                display_years.append(split_year + 1)
            display_years = sorted(display_years)
            
            uniform_positions = [year_to_uniform_position(y) for y in display_years]
            ax.set_xticks(uniform_positions)
            ax.set_xticklabels(display_years, rotation=45, ha='right', fontsize=FONT_SIZE_SMALL)
            ax.set_xlabel("Year", fontsize=FONT_SIZE_LARGE, labelpad=15)
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    
    # Set subplot top adjustment
    region_top_adjust_map = {
        'Bordeaux': 0.75,
        'California': 0.9,
        'Burgundy': 0.75,
        'Rheinland-Pfalz': 0.75,
        'Rioja': 0.75,
        'Toscana': 0.75,
        'South Australia': 0.85,
        'Coastal Region': 0.85,
        'Central Valley': 0.9,
    }
    top_adjust = region_top_adjust_map.get(region, 0.75) 
    plt.subplots_adjust(top=top_adjust)
    
    region_title_map = {
        'California': "Wine rating predictions for California in United States",
        'Bordeaux': "Wine rating predictions for Bordeaux in France",
        'Burgundy': "Wine rating predictions for Burgundy in France",
        'Rheinland-Pfalz': "Wine rating predictions for Rheinland-Pfalz in Germany",
        'Rioja': "Wine rating predictions for Rioja in Spain",
        'Toscana': "Wine rating predictions for Toscana in Italy",
        'South Australia': "Wine rating predictions for South Australia in Australia",
        'Coastal Region': "Wine rating predictions for Coastal Region in South Africa",
        'Central Valley': "Wine rating predictions for Central Valley in Chile",
    }
    base_title = region_title_map.get(region, f"Wine rating predictions for {region}")
    fig.suptitle(f"{base_title}", fontsize=FONT_SIZE_TITLE, fontweight='bold', y=1)
    
    if prompt_technique:
        file_name = f"{region}_wine_rating_predictions_{prompt_technique}"
    else:
        file_name = f"{region}_wine_rating_predictions"
    
    os.makedirs(result_directory, exist_ok=True)
    output_path = f"{result_directory}/{file_name}.png"
    fig.savefig(output_path, dpi=300)
    print(f"Plot saved as: {output_path}")
    
    plt.close()


def plot_llm_predictions(region_name: str, llm_predictions_dir: Optional[str] = None, prompt_technique: str = None):
    """
    Plot LLM predictions for all grape varieties in a given region.
    
    Args:
        region_name: Name of the region (e.g., 'Burgundy')
        llm_predictions_dir: Path to LLM predictions directory (default: results/{region})
        prompt_technique: Prompt technique used (e.g., 'few-shot', 'meta-prompt', 'none').
                         If None, will try to auto-detect from available files.
    """
    # Build REGION_CONFIGS from PREPROCESSED_DIRS in config.py
    REGION_CONFIGS = {}
    for region_key, preprocessed_dir in PREPROCESSED_DIRS.items():
        REGION_CONFIGS[region_key] = {
            'region': region_key,
            'preprocessed_dir': preprocessed_dir,
            'split_year': 2017,
        }
    
    if region_name not in REGION_CONFIGS:
        raise ValueError(f"Region '{region_name}' not configured. Available regions: {list(REGION_CONFIGS.keys())}")
    
    config = REGION_CONFIGS[region_name]
    
    # Find LLM predictions directory
    # Note: experiments/main.py outputs to results/{region}/llm_predictions/ (old structure)
    region_path_name = region_name.lower().replace(" ", "_")
    
    if llm_predictions_dir is None:
        # Try new structure first: results/{region}/
        new_path = Path(f'results/{region_path_name}')
        # Try old structure: results/{region}/llm_predictions/
        old_path = Path(f'results/{region_path_name}/llm_predictions')
        
        # Check if new_path exists and has CSV files directly
        new_path_has_files = new_path.exists() and any(new_path.glob('predictions_*.csv'))
        # Check if old_path exists
        old_path_exists = old_path.exists()
        
        if new_path_has_files:
            llm_predictions_dir = new_path
            print(f"Using new directory structure: {llm_predictions_dir}")
        elif old_path_exists:
            llm_predictions_dir = old_path
            print(f"Using old directory structure: {llm_predictions_dir}")
        elif new_path.exists():
            # New path exists but no CSV files - check if llm_predictions subdirectory exists
            if old_path_exists:
                llm_predictions_dir = old_path
                print(f"Using old directory structure: {llm_predictions_dir}")
            else:
                raise ValueError(
                    f"LLM predictions directory found but no prediction files in {new_path.absolute()}\n"
                    f"Also checked: {old_path.absolute()}\n"
                    f"Please ensure prediction results exist for region '{region_name}'"
                )
        else:
            # Neither exists - provide helpful error message
            raise ValueError(
                f"LLM predictions directory not found for region '{region_name}'.\n"
                f"Checked paths:\n"
                f"  - {new_path.absolute()}\n"
                f"  - {old_path.absolute()}\n"
                f"\nTo generate predictions, run:\n"
                f"  python3 -m experiments.main --region {region_name} --data_dir <data_dir> --prompt_technique <technique>"
            )
    else:
        llm_predictions_dir = Path(llm_predictions_dir)
        if not llm_predictions_dir.exists():
            raise ValueError(
                f"Specified LLM predictions directory does not exist: {llm_predictions_dir.absolute()}\n"
                f"Please ensure prediction results exist for region '{region_name}'"
            )
    
    print(f"Using LLM predictions directory: {llm_predictions_dir}")
    if prompt_technique:
        print(f"Using prompt technique: {prompt_technique}")
    
    # Load LLM predictions
    variety_predictions = load_llm_predictions(llm_predictions_dir, prompt_technique=prompt_technique)
    if not variety_predictions:
        raise ValueError(f"No LLM predictions found in {llm_predictions_dir}")
    
    print(f"Found predictions for {len(variety_predictions)} varieties: {', '.join(variety_predictions.keys())}")
    
    # Setup paths
    preprocessed_dir = Path(config['preprocessed_dir'])
    train_mean_path = preprocessed_dir / 'wine_data_ssp245_with_variety.csv'
    

    split_year = config['split_year']
    historical_end_year = 2022
    region = config['region']
    
    if not train_mean_path.exists():
        print(f"Warning: Training data file not found: {train_mean_path}. Historical data will not be shown.")
        train_mean_path = None
    
    # Collect all result DataFrames grouped by variety
    print(f"\n{'='*60}")
    print(f"Plotting LLM predictions for {region}")
    print(f"{'='*60}")
    
    all_variety_result_dfs = {}
    for variety_name, variety_df in variety_predictions.items():
        try:
            variety_result_dfs = convert_llm_predictions_to_result_dfs(variety_df, variety_name)
            if variety_result_dfs:  # Only add if we have data
                all_variety_result_dfs[variety_name] = variety_result_dfs
        except Exception as e:
            print(f"Warning: Error processing {variety_name}: {e}")
            import traceback
            traceback.print_exc()
    
    try:
        # Plot all varieties in subplots
        plot_llm_predictions_multi_subplot(
            all_variety_result_dfs=all_variety_result_dfs,
            train_mean_path=str(train_mean_path) if train_mean_path else None,
            region=region,
            split_year=split_year,
            historical_end_year=historical_end_year,
            result_directory=f'llm_demonstration/{region}',
            smooth_sigma=2.0,
            prompt_technique=prompt_technique
        )
        
        print(f"\n✓ Completed plotting LLM predictions for {region}")
        print(f"  Results saved to: llm_demonstration/{region}/")
    except Exception as e:
        print(f"✗ Error plotting {region}: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot wine rating predictions for different SSP scenarios')
    parser.add_argument('--region', type=str, required=True,
                       help='Region name (e.g., Burgundy, Bordeaux, California)')
    parser.add_argument('--llm_predictions_dir', type=str, default=None,
                       help='Path to wine rating predictions directory (default: results/{region})')
    parser.add_argument('--prompt_technique', type=str, default=None,
                       choices=['few-shot', 'meta-prompt', 'none'],
                       help='Prompt technique used (e.g., few-shot, meta-prompt, none). If not specified, will auto-detect from available files.')
    
    args = parser.parse_args()
    
    plot_llm_predictions(region_name=args.region, llm_predictions_dir=args.llm_predictions_dir, 
                        prompt_technique=args.prompt_technique)
