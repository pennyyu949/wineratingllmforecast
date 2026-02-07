#!/usr/bin/env python3
"""
Plot world map showing wine rating changes from present to target year
for SSP scenarios using LLM models.
"""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon
from pathlib import Path
from typing import Dict, Optional, Tuple
from config import PREPROCESSED_DIRS, DEFAULT_LLM_MODEL, DEFAULT_PROMPT_TECHNIQUE, SSP_SCENARIOS
import warnings

# Try to import Cartopy for better map rendering
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    warnings.warn("Cartopy not available. Using simplified polygon-based map. "
                  "Install cartopy for better map quality: pip install cartopy")

warnings.filterwarnings('ignore', category=UserWarning, module='cartopy')


def get_region_coordinates(region_name: str, data_dir: Path) -> Optional[Tuple[float, float]]:
    """
    Get average latitude and longitude for a region from the dataset.
    
    Args:
        region_name: Name of the region
        data_dir: Path to the region's data directory
    
    Returns:
        Tuple of (latitude, longitude) or None if not found
    """
    # Try to read any SSP scenario file to get coordinates
    for ssp in ['ssp245', 'ssp126', 'ssp585']:
        data_file = data_dir / f'wine_data_{ssp}_with_variety.csv'
        if data_file.exists():
            try:
                df = pd.read_csv(data_file, nrows=100)  # Read first 100 rows to get coordinates
                if 'Latitude' in df.columns and 'Longitude' in df.columns:
                    lat = df['Latitude'].dropna().mean()
                    lon = df['Longitude'].dropna().mean()
                    if not np.isnan(lat) and not np.isnan(lon):
                        return (lat, lon)
            except Exception as e:
                print(f"Warning: Could not read coordinates from {data_file}: {e}")
                continue
    return None


def calculate_rating_difference(region_name: str, ssp_scenario: str = 'ssp245', 
                                model: str = None, prompt_technique: str = None,
                                target_year: int = 2080) -> Optional[Dict]:
    """
    Calculate rating difference from present (latest year before 2020) to target year.
    
    Args:
        region_name: Name of the region
        ssp_scenario: SSP scenario (default: 'ssp245')
        model: LLM model name (default: from config)
        prompt_technique: Prompt technique (default: from config)
        target_year: Target future year for comparison (default: 2080)
    
    Returns:
        Dictionary with:
        - 'mean_diff': Average rating difference across all varieties
        - 'varieties': Dict mapping variety_name to rating difference
        - 'present_year': Present year used (latest year before 2020)
        - 'target_year': Target year used for comparison
        - 'data': Full DataFrame for detailed plotting
        Or None if not available
    """
    if model is None:
        model = DEFAULT_LLM_MODEL
    if prompt_technique is None:
        prompt_technique = DEFAULT_PROMPT_TECHNIQUE
    
    # Try different possible result directory structures
    # Handle various naming conventions
    region_lower = region_name.lower()
    region_variants = [
        region_lower,
        region_name,
        region_name.replace(' ', '_').lower(),
        region_name.replace(' ', '_'),
        region_name.replace('-', '_').lower(),
        region_name.replace('-', '_'),
    ]
    
    # Special case: handle common misspellings/variations for Rheinland-Pfalz
    # The actual directory is "rheiland-pfalz" (missing 'n' in Rheinland)
    if 'Rheinland' in region_name or 'rheinland' in region_name.lower():
        region_variants.extend([
            region_name.replace('Rheinland', 'Rheiland').lower(),
            region_name.replace('Rheinland', 'Rheiland'),
            region_name.replace('rheinland', 'rheiland').lower(),
        ])
    
    possible_dirs = []
    for variant in region_variants:
        possible_dirs.extend([
            Path(f'results/{variant}/llm_predictions'),
            Path(f'results/{variant}'),
        ])
    
    # Remove duplicates while preserving order
    seen = set()
    possible_dirs = [d for d in possible_dirs if not (d in seen or seen.add(d))]
    
    predictions_file = None
    for result_dir in possible_dirs:
        candidate_file = result_dir / f'predictions_{ssp_scenario}_{prompt_technique}.csv'
        if candidate_file.exists():
            predictions_file = candidate_file
            break
    
    if predictions_file is None:
        print(f"Debug: {region_name} - No predictions file found. Tried: {[str(d / f'predictions_{ssp_scenario}_{prompt_technique}.csv') for d in possible_dirs[:3]]}")
        return None
    
    try:
        df = pd.read_csv(predictions_file)
        
        # Get present: latest year before 2020
        present_years = df[df['Year'] < 2020]['Year'].unique()
        if len(present_years) == 0:
            print(f"Debug: {region_name} - No years < 2020 found. Available years: {sorted(df['Year'].unique())}")
            return None
        
        present_year = max(present_years)
        present_data = df[df['Year'] == present_year]
        
        # Get target year data
        data_target = df[df['Year'] == target_year]
        
        if len(present_data) == 0 or len(data_target) == 0:
            print(f"Debug: {region_name} - Missing data: present_year={present_year} (rows={len(present_data)}), {target_year} (rows={len(data_target)})")
            return None
        
        # Calculate rating difference for each variety
        varieties_diff = {}
        for variety in df['Grape_variety'].unique():
            var_present = present_data[present_data['Grape_variety'] == variety]['Pred_rating'].mean()
            var_target = data_target[data_target['Grape_variety'] == variety]['Pred_rating'].mean()
            if not (np.isnan(var_present) or np.isnan(var_target)):
                varieties_diff[variety] = var_target - var_present
        
        if len(varieties_diff) == 0:
            print(f"Debug: {region_name} - No valid variety differences calculated (all NaN)")
            return None
        
        # Calculate average rating difference across all varieties
        mean_diff = np.mean(list(varieties_diff.values()))
        
        return {
            'mean_diff': mean_diff,
            'varieties': varieties_diff,
            'present_year': present_year,
            'target_year': target_year,
            'data': df
        }
    except Exception as e:
        print(f"Warning: Error calculating rating difference for {region_name}: {e}")
        import traceback
        traceback.print_exc()
        return None


def plot_world_map_rating_difference(ssp_scenario: str = 'ssp245', 
                                     model: str = None,
                                     prompt_technique: str = None,
                                     target_year: int = 2080,
                                     output_file: str = None):
    """
    Plot world map showing wine rating changes from present to target year.
    
    Args:
        ssp_scenario: SSP scenario (default: 'ssp245')
        model: LLM model name (default: from config)
        prompt_technique: Prompt technique (default: from config)
        target_year: Target future year for comparison (default: 2080)
        output_file: Output file path (default: auto-generated)
    """
    if model is None:
        model = DEFAULT_LLM_MODEL
    if prompt_technique is None:
        prompt_technique = DEFAULT_PROMPT_TECHNIQUE
    
    # Collect data for all regions
    region_data = []
    
    for region_name, data_dir_str in PREPROCESSED_DIRS.items():
        data_dir = Path(data_dir_str)
        
        # Check if data directory exists
        if not data_dir.exists():
            print(f"Skipping {region_name}: data directory not found ({data_dir})")
            continue
        
        # Get coordinates
        coords = get_region_coordinates(region_name, data_dir)
        if coords is None:
            print(f"Skipping {region_name}: could not get coordinates")
            continue
        
        # Calculate rating difference
        rating_diff_data = calculate_rating_difference(region_name, ssp_scenario, model, prompt_technique, target_year)
        if rating_diff_data is None:
            print(f"Skipping {region_name}: could not calculate rating difference")
            continue
        
        region_data.append({
            'region': region_name,
            'lat': coords[0],
            'lon': coords[1],
            'rating_diff': rating_diff_data['mean_diff'],
            'varieties': rating_diff_data['varieties'],
            'present_year': rating_diff_data['present_year'],
            'target_year': rating_diff_data.get('target_year', target_year),
            'data': rating_diff_data['data']
        })
        num_varieties = len(rating_diff_data['varieties'])
        print(f"✓ {region_name}: mean rating difference = {rating_diff_data['mean_diff']:.3f} ({num_varieties} varieties)")
    
    if len(region_data) == 0:
        print("Error: No region data available for plotting")
        return
    
    # Store region data as list of dicts (DataFrame doesn't handle nested dicts well)
    # Create figure with better aspect ratio
    fig = plt.figure(figsize=(18, 10))
    
    # Use Cartopy if available, otherwise fall back to polygon-based map
    if HAS_CARTOPY:
        # Create map using Cartopy with PlateCarree projection
        ax = fig.add_axes([0.05, 0.15, 0.9, 0.75], projection=ccrs.PlateCarree())
        ax.set_global()
        
        # Add high-quality geographic features
        ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='lightblue', alpha=0.8, zorder=0)
        ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='lightgray', alpha=0.6, zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.8, edgecolor='black', alpha=0.9, zorder=1)
        ax.add_feature(cfeature.BORDERS.with_scale('50m'), linewidth=0.4, edgecolor='gray', alpha=0.7, zorder=1)
        
        # Add rivers and lakes (optional, may fail if data not available)
        try:
            ax.add_feature(cfeature.RIVERS.with_scale('50m'), edgecolor='blue', alpha=0.3, linewidth=0.5, zorder=1)
            ax.add_feature(cfeature.LAKES.with_scale('50m'), facecolor='blue', alpha=0.2, zorder=1)
        except:
            pass
        
        # Add gridlines
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                         linewidth=0.6, color='black', alpha=0.4, linestyle='--', zorder=2)
        gl.top_labels = False
        gl.right_labels = False
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        gl.xlabel_style = {'size': 9}
        gl.ylabel_style = {'size': 9}
        
        # Transform coordinates for plotting (Cartopy uses transform parameter)
        transform = ccrs.PlateCarree()
    else:
        # Fallback: use regular matplotlib axes with polygon-based map
        ax = fig.add_axes([0.05, 0.15, 0.9, 0.75])
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_aspect('equal')
        ax.set_facecolor('#E6F3FF')  # Light blue background for oceans
        transform = None  # No transform needed for regular axes
        
        # Draw continents with polygons (fallback method)
        # North America
        north_america = Polygon([
            (-170, 15), (-160, 18), (-150, 20), (-140, 25), (-130, 30), (-120, 35),
            (-110, 40), (-100, 45), (-90, 50), (-85, 55), (-80, 58), (-75, 60),
            (-70, 62), (-65, 65), (-70, 68), (-80, 70), (-90, 72), (-100, 72),
            (-110, 70), (-120, 68), (-130, 65), (-140, 62), (-150, 58), (-160, 55),
            (-170, 50), (-170, 40), (-170, 30), (-170, 20), (-170, 15)
        ], closed=True, facecolor='#D0D0D0', edgecolor='#333333', linewidth=2.0, alpha=1.0, zorder=0)
        ax.add_patch(north_america)
        
        # South America
        south_america = Polygon([
            (-85, 12), (-80, 10), (-75, 8), (-70, 5), (-65, 0), (-60, -5),
            (-55, -10), (-50, -15), (-45, -20), (-40, -25), (-35, -30), (-30, -35),
            (-25, -40), (-20, -45), (-25, -50), (-30, -55), (-35, -55), (-40, -52),
            (-45, -48), (-50, -45), (-55, -40), (-60, -35), (-65, -30), (-70, -25),
            (-75, -20), (-80, -15), (-85, -10), (-85, -5), (-85, 0), (-85, 5),
            (-85, 12)
        ], closed=True, facecolor='#D0D0D0', edgecolor='#333333', linewidth=2.0, alpha=1.0, zorder=0)
        ax.add_patch(south_america)
        
        # Europe
        europe = Polygon([
            (-15, 35), (-10, 36), (-5, 38), (0, 40), (5, 42), (10, 44),
            (15, 46), (20, 48), (25, 50), (30, 52), (35, 54), (40, 56),
            (45, 58), (40, 60), (35, 62), (30, 64), (25, 66), (20, 68),
            (15, 70), (10, 71), (5, 71), (0, 70), (-5, 68), (-10, 65),
            (-15, 60), (-15, 55), (-15, 50), (-15, 45), (-15, 40), (-15, 35)
        ], closed=True, facecolor='#D0D0D0', edgecolor='#333333', linewidth=2.0, alpha=1.0, zorder=0)
        ax.add_patch(europe)
        
        # Africa
        africa = Polygon([
            (-20, 35), (-15, 32), (-10, 30), (-5, 28), (0, 25), (5, 22),
            (10, 18), (15, 15), (20, 12), (25, 8), (30, 5), (35, 0),
            (40, -5), (45, -10), (50, -15), (52, -20), (50, -25), (48, -30),
            (45, -32), (40, -33), (35, -33), (30, -32), (25, -30), (20, -28),
            (15, -25), (10, -22), (5, -18), (0, -15), (-5, -12), (-10, -8),
            (-15, -5), (-20, 0), (-20, 5), (-20, 10), (-20, 15), (-20, 20),
            (-20, 25), (-20, 30), (-20, 35)
        ], closed=True, facecolor='#D0D0D0', edgecolor='#333333', linewidth=2.0, alpha=1.0, zorder=0)
        ax.add_patch(africa)
        
        # Asia
        asia = Polygon([
            (35, 10), (40, 12), (45, 15), (50, 18), (55, 20), (60, 22),
            (65, 25), (70, 28), (75, 32), (80, 35), (85, 38), (90, 42),
            (95, 45), (100, 48), (105, 52), (110, 55), (115, 58), (120, 60),
            (125, 62), (130, 64), (135, 66), (140, 68), (145, 70), (150, 72),
            (155, 70), (160, 68), (165, 65), (170, 62), (175, 58), (180, 55),
            (180, 50), (180, 45), (180, 40), (175, 38), (170, 35), (165, 32),
            (160, 30), (155, 28), (150, 25), (145, 22), (140, 20), (135, 18),
            (130, 15), (125, 12), (120, 10), (115, 8), (110, 5), (105, 3),
            (100, 0), (95, -2), (90, -5), (85, -8), (80, -10), (75, -12),
            (70, -10), (65, -8), (60, -5), (55, -2), (50, 0), (45, 3),
            (40, 5), (35, 8), (35, 10)
        ], closed=True, facecolor='#D0D0D0', edgecolor='#333333', linewidth=2.0, alpha=1.0, zorder=0)
        ax.add_patch(asia)
        
        # Australia
        australia = Polygon([
            (110, -10), (115, -12), (120, -15), (125, -18), (130, -20),
            (135, -22), (140, -25), (145, -28), (150, -30), (152, -32),
            (150, -35), (148, -38), (145, -40), (140, -42), (135, -43),
            (130, -43), (125, -42), (120, -40), (115, -38), (110, -35),
            (110, -30), (110, -25), (110, -20), (110, -15), (110, -10)
        ], closed=True, facecolor='#D0D0D0', edgecolor='#333333', linewidth=2.0, alpha=1.0, zorder=0)
        ax.add_patch(australia)
        
        # Set up axis labels for fallback mode
        ax.set_xticks(range(-180, 181, 30))
        ax.set_yticks(range(-90, 91, 30))
    
    # Set up colormap: red for positive (increase), blue for negative (decrease)
    rating_diffs = [r['rating_diff'] for r in region_data]
    max_abs_diff = max(abs(d) for d in rating_diffs)
    vmin = -max_abs_diff
    vmax = max_abs_diff
    
    # Use RdBu_r colormap (red for positive, blue for negative)
    cmap = plt.cm.RdBu_r
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    
    # Identify regions with multiple varieties for inset plots
    multi_variety_regions = []
    for region_info in region_data:
        if len(region_info['varieties']) > 1:
            multi_variety_regions.append(region_info)
    
    # Plot regions on main map
    for region_info in region_data:
        color = cmap(norm(region_info['rating_diff']))
        # Size proportional to absolute difference, with minimum size
        size = max(400, 400 + abs(region_info['rating_diff']) * 150)
        
        # Use transform parameter if Cartopy is available
        scatter_kwargs = {
            's': size, 'c': [color], 'edgecolors': 'black', 
            'linewidths': 2, 'alpha': 0.85, 'zorder': 5
        }
        if transform is not None:
            scatter_kwargs['transform'] = transform
        
        ax.scatter(region_info['lon'], region_info['lat'], **scatter_kwargs)
        
        # Add region label with better positioning
        # If multiple varieties, add indicator
        label = region_info['region']
        if len(region_info['varieties']) > 1:
            label += f" ({len(region_info['varieties'])} varieties)"
        
        # Add region label with better positioning
        # Keep current font settings: fontsize=10, fontweight='bold'
        if transform is not None:
            # For Cartopy, use annotate with transform
            ax.annotate(label, (region_info['lon'], region_info['lat']),
                       xytext=(8, 8), textcoords='offset points',
                       fontsize=10, fontweight='bold',  # Keep current font settings
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                edgecolor='black', alpha=0.7, linewidth=0.5),
                       xycoords=transform, zorder=6)
        else:
            # For regular matplotlib, use annotate
            ax.annotate(label, (region_info['lon'], region_info['lat']), 
                       xytext=(8, 8), textcoords='offset points',
                       fontsize=10, fontweight='bold',  # Keep current font settings
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                edgecolor='black', alpha=0.7, linewidth=0.5),
                       zorder=6)
        
        # Add rating difference value (mean)
        # Keep current font settings: fontsize=9, fontweight='bold'
        diff_str = f"{region_info['rating_diff']:+.2f}"
        if transform is not None:
            # For Cartopy, use annotate with transform
            ax.annotate(diff_str, (region_info['lon'], region_info['lat']),
                       xytext=(8, -15), textcoords='offset points',
                       fontsize=9, fontweight='bold', color='black',  # Keep current font settings
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', 
                                edgecolor='black', alpha=0.8, linewidth=0.5),
                       xycoords=transform, zorder=6)
        else:
            # For regular matplotlib, use annotate
            ax.annotate(diff_str, (region_info['lon'], region_info['lat']), 
                       xytext=(8, -15), textcoords='offset points',
                       fontsize=9, fontweight='bold', color='black',  # Keep current font settings
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', 
                                edgecolor='black', alpha=0.8, linewidth=0.5),
                       zorder=6)
    
    # Create inset plots for regions with multiple varieties
    if len(multi_variety_regions) > 0:
        # Calculate inset positions (arrange around the map)
        num_insets = len(multi_variety_regions)
        inset_positions = []
        
        # Arrange insets in a grid or around the map edges
        if num_insets <= 4:
            # Place in corners
            positions = [
                [0.02, 0.7, 0.25, 0.25],  # Top left
                [0.73, 0.7, 0.25, 0.25],  # Top right
                [0.02, 0.02, 0.25, 0.25],  # Bottom left
                [0.73, 0.02, 0.25, 0.25],  # Bottom right
            ]
            inset_positions = positions[:num_insets]
        else:
            # For more insets, arrange in a grid
            cols = 3
            rows = (num_insets + cols - 1) // cols
            for i in range(num_insets):
                row_idx = i // cols
                col_idx = i % cols
                x = 0.02 + col_idx * 0.32
                y = 0.7 - row_idx * 0.35
                inset_positions.append([x, y, 0.28, 0.28])
        
        for idx, region_info in enumerate(multi_variety_regions):
            if idx >= len(inset_positions):
                break
            
            # Create inset axes
            ax_inset = fig.add_axes(inset_positions[idx])
            
            # Get data for this region
            region_df = region_info['data']
            varieties = region_info['varieties']
            present_year = region_info['present_year']
            inset_target_year = region_info.get('target_year', target_year)  # Use from region_info if available, else function parameter
            
            # Plot each variety's trend
            years_to_plot = sorted([present_year, 2030, 2040, 2050, 2060, 2070, inset_target_year])
            years_to_plot = [y for y in years_to_plot if y >= present_year]
            
            colors_variety = plt.cm.tab10(np.linspace(0, 1, len(varieties)))
            
            for variety_idx, (variety_name, diff_value) in enumerate(varieties.items()):
                variety_data = region_df[region_df['Grape_variety'] == variety_name]
                
                # Get ratings for each year
                ratings = []
                years_available = []
                for year in years_to_plot:
                    year_data = variety_data[variety_data['Year'] == year]
                    if len(year_data) > 0:
                        ratings.append(year_data['Pred_rating'].iloc[0])
                        years_available.append(year)
                
                if len(ratings) > 0:
                    ax_inset.plot(years_available, ratings, 
                                 marker='o', linewidth=2, markersize=6,
                                 color=colors_variety[variety_idx], 
                                 label=f"{variety_name} ({diff_value:+.2f})",
                                 alpha=0.8)
            
            # Customize inset
            ax_inset.set_title(f"{region_info['region']}\nVariety trends", 
                              fontsize=10, fontweight='bold', pad=5)
            ax_inset.set_xlabel('Year', fontsize=9)
            ax_inset.set_ylabel('Rating', fontsize=9)
            ax_inset.grid(True, alpha=0.3, linestyle='--')
            ax_inset.legend(fontsize=7, loc='best', framealpha=0.9)
            ax_inset.set_ylim(0, 5.5)
            
            # Add present year and target year indicators
            ax_inset.axvline(x=present_year, color='gray', linestyle='--', 
                           linewidth=1, alpha=0.5)
            ax_inset.axvline(x=inset_target_year, color='red', linestyle='--', 
                           linewidth=1, alpha=0.5)
            
            # Add text annotations for present and target year
            ax_inset.text(present_year, ax_inset.get_ylim()[1] * 0.95, 
                         f'Present\n({present_year})', 
                         ha='center', va='top', fontsize=7, 
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray', 
                                  alpha=0.7, edgecolor='gray'))
            ax_inset.text(inset_target_year, ax_inset.get_ylim()[1] * 0.95, 
                         str(inset_target_year), ha='center', va='top', fontsize=7,
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', 
                                  alpha=0.7, edgecolor='red'))
    
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='horizontal', pad=0.05, aspect=40)
    cbar.set_label(f'Projected evolution of wine ratings (Present to {target_year})', fontsize=12, fontweight='bold')
    cbar.ax.tick_params(labelsize=10)
    
    # Set axis labels (only for non-Cartopy mode, Cartopy handles this via gridlines)
    if not HAS_CARTOPY:
        ax.grid(True, linestyle='--', alpha=0.4, linewidth=0.5, color='gray')
        ax.set_xlabel('Longitude (°E)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Latitude (°N)', fontsize=12, fontweight='bold')
    
    ssp_name = SSP_SCENARIOS.get(ssp_scenario, ssp_scenario)
    title = f'Wine rating change map: {ssp_name}\n'
    title += f'Present to {target_year} | Model: {model} | Prompt: {prompt_technique}'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Add legend for color meaning
    red_patch = mpatches.Patch(color='red', label='Rating increase (Positive change)')
    blue_patch = mpatches.Patch(color='blue', label='Rating decrease (Negative change)')
    ax.legend(handles=[red_patch, blue_patch], loc='upper left', fontsize=10)
    
    plt.tight_layout()
    
    # Save figure
    if output_file is None:
        output_file = f'rating_change_map_{ssp_scenario}_{model}_{prompt_technique}.png'
    
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Map saved to: {output_path.absolute()}")
    
    plt.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Plot world map of wine rating changes')
    parser.add_argument('--ssp_scenario', type=str, default='ssp245',
                       choices=['ssp126', 'ssp245', 'ssp585'],
                       help='SSP scenario (default: ssp245)')
    parser.add_argument('--model', type=str, default=None,
                       help=f'LLM model (default: {DEFAULT_LLM_MODEL})')
    parser.add_argument('--prompt_technique', type=str, default=None,
                       choices=['few-shot', 'meta-prompt', 'none'],
                       help=f'Prompt technique (default: {DEFAULT_PROMPT_TECHNIQUE})')
    parser.add_argument('--target_year', type=int, default=2080,
                       help='Target future year for comparison (default: 2080)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file path (default: auto-generated)')
    
    args = parser.parse_args()
    
    plot_world_map_rating_difference(
        ssp_scenario=args.ssp_scenario,
        model=args.model,
        prompt_technique=args.prompt_technique,
        target_year=args.target_year,
        output_file=args.output
    )
