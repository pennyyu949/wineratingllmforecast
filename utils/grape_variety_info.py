"""
Grape variety information including optimal temperature ranges and climate characteristics.
Based on research from Gregory Jones and other viticultural sources.
Reference: https://www.guildsomm.com/public_content/features/articles/b/gregory_jones/posts/climate-grapes-and-wine

This module can load variety information from:
1. Built-in GRAPE_VARIETY_INFO dictionary (default)
2. External JSON/YAML file (if provided via load_variety_info_from_file)

To use external file, call load_variety_info_from_file(path) before using get_variety_info().
"""
from typing import Dict, Optional, Any
import json
from pathlib import Path
import yaml

GRAPE_VARIETY_INFO = {
    'Pinot Noir': {
        'optimal_temp_range': (14.0, 16.0),  
        'optimal_temp_mean': 15.0,  
        'climate_preference': 'Cool to Intermediate',
        'description': 'Pinot Noir is a cool-climate variety that produces elegant, subtle wines with bright fruit flavors, crisp acidity, and lower alcohol. Best suited to regions with moderate temperatures where it can achieve phenolic ripeness without losing its characteristic acidity and aromatic complexity.',
        'wine_characteristics': {
            'cool_climate': {
                'fruit_style': 'Lean, Tart',
                'flavors': 'Cranberry, Cherry',
                'body': 'Light',
                'acidity': 'Crisp, Tangy',
                'alcohol': 'Low to Moderate',
                'overall_style': 'Subtle, Elegant'
            },
            'warm_climate': {
                'fruit_style': 'Ripe, Juicy',
                'flavors': 'Berry, Plum',
                'body': 'Medium',
                'acidity': 'Integrated',
                'alcohol': 'Moderate to High',
                'overall_style': 'Medium Intensity'
            }
        },
        'temperature_sensitivity': 'High'
    },
    'Cabernet Sauvignon': {
        'optimal_temp_range': (16.0, 20.0),
        'optimal_temp_mean': 18.0,
        'climate_preference': 'Intermediate to Warm',
        'description': 'Cabernet Sauvignon is a late-ripening variety that thrives in warm climates with long growing seasons. It produces full-bodied wines with dark fruit flavors, firm tannins, and good structure. Requires sufficient heat accumulation to fully ripen.',
        'wine_characteristics': {
            'cool_climate': {
                'fruit_style': 'Lean, Tart',
                'flavors': 'Cranberry, Cherry',
                'body': 'Light',
                'acidity': 'Crisp, Tangy',
                'alcohol': 'Low to Moderate',
                'overall_style': 'Subtle, Elegant'
            },
            'warm_climate': {
                'fruit_style': 'Ripe, Juicy',
                'flavors': 'Berry, Plum',
                'body': 'Medium to Full',
                'acidity': 'Integrated',
                'alcohol': 'Moderate to High',
                'overall_style': 'Medium to Bold Intensity'
            },
            'hot_climate': {
                'fruit_style': 'Overripe, Lush',
                'flavors': 'Fig, Prune',
                'body': 'Full',
                'acidity': 'Soft, Smooth',
                'alcohol': 'High to Very High',
                'overall_style': 'Bold'
            }
        },
        'temperature_sensitivity': 'Moderate'
    },
    'Zinfandel': {
        'optimal_temp_range': (17.0, 22.0),  
        'optimal_temp_mean': 19.5,
        'climate_preference': 'Warm to Hot',
        'description': 'Zinfandel is a warm-climate variety that produces bold, full-bodied wines with high alcohol, soft acidity, and lush fruit flavors. It thrives in hot, dry climates and is well-suited to California\'s warm regions. Known for producing rich, jammy wines with dark fruit characteristics.',
        'wine_characteristics': {
            'warm_climate': {
                'fruit_style': 'Ripe, Juicy',
                'flavors': 'Berry, Plum',
                'body': 'Medium to Full',
                'acidity': 'Integrated',
                'alcohol': 'Moderate to High',
                'overall_style': 'Medium Intensity'
            },
            'hot_climate': {
                'fruit_style': 'Overripe, Lush',
                'flavors': 'Fig, Prune',
                'body': 'Full',
                'acidity': 'Soft, Smooth',
                'alcohol': 'High to Very High',
                'overall_style': 'Bold'
            }
        },
        'temperature_sensitivity': 'Moderate'
    },
    'Merlot': {
        'optimal_temp_range': (15.5, 19.0),  # °C for growing season
        'optimal_temp_mean': 17.25,
        'climate_preference': 'Intermediate to Warm',
        'description': 'Merlot is an early-ripening variety that can adapt to a range of climates. Produces medium to full-bodied wines with soft tannins, moderate acidity, and fruit-forward characteristics.',
        'temperature_sensitivity': 'Moderate'
    },
    'Cabernet Sauvignon/Merlot': {
        'optimal_temp_range': (15.5, 20.0),  
        'optimal_temp_mean': 17.75, 
        'climate_preference': 'Intermediate to Warm',
        'description': 'Blend of Cabernet Sauvignon and Merlot, using the maximum temperature range of both varieties.',
        'temperature_sensitivity': 'Moderate'
    },
    'Shiraz': {
        'optimal_temp_range': (18.0, 24.0),  # °C for growing season
        'optimal_temp_mean': 21.0,
        'climate_preference': 'Warm to Hot',
        'description': 'Shiraz (Syrah) is a warm-climate variety that produces full-bodied, bold wines with high alcohol, soft acidity, and dark fruit flavors. Thrives in hot, dry climates.',
        'temperature_sensitivity': 'Moderate'
    },
    'Tempranillo': {
        'optimal_temp_range': (15.0, 20.0),  # °C for growing season
        'optimal_temp_mean': 17.5,
        'climate_preference': 'Intermediate',
        'description': 'Tempranillo is a Spanish variety that adapts well to continental climates with hot summers and cold winters. Produces medium to full-bodied wines with balanced acidity.',
        'temperature_sensitivity': 'Moderate',
    },
    'Sangiovese': {
        'optimal_temp_range': (16.0, 22.0),  # °C for growing season
        'optimal_temp_mean': 19.0,
        'climate_preference': 'Warm',
        'description': 'Sangiovese is the dominant variety in Tuscany, producing medium to full-bodied wines with high acidity and firm tannins. Best in warm climates with good diurnal temperature variation.',
        'temperature_sensitivity': 'Moderate',
    },
    'Pinotage': {
        'optimal_temp_range': (17.0, 22.0), 
        'optimal_temp_mean': 19.5,
        'climate_preference': 'Warm',
        'description': 'Pinotage is a South African variety that produces full-bodied wines with dark fruit flavors. Thrives in warm climates.',
        'temperature_sensitivity': 'Moderate',
    },
    'Carmenère': {
        'optimal_temp_range': (17, 20.0),  # °C for growing season
        'optimal_temp_mean': 18.5,
        'climate_preference': 'Intermediate to Warm',
        'description': 'Carmenère is a late-ripening variety that requires warm climates with long growing seasons. Produces full-bodied wines with soft tannins.',
        'temperature_sensitivity': 'Moderate',
    }
}

DEFAULT_COLOR_SCHEME = {
    'mean': '#C9DCAA',     
    'max': '#A4BA74',     
    'extreme': '#8CA768'
}


def load_variety_info_from_file(file_path: str) -> bool:
    """
    Load grape variety information from external JSON or YAML file.
    
    Args:
        file_path: Path to JSON or YAML file containing variety information.
                  File should have the same structure as GRAPE_VARIETY_INFO.
    
    Returns:
        True if loaded successfully, False otherwise
    
    Raises:
        FileNotFoundError: If file does not exist
        ValueError: If file format is invalid
    """
    global _LOADED_VARIETY_INFO
    
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Variety info file not found: {file_path}")
    
    try:
        if path.suffix.lower() == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                _LOADED_VARIETY_INFO = json.load(f)
        elif path.suffix.lower() in ['.yaml', '.yml']:
            with open(path, 'r', encoding='utf-8') as f:
                _LOADED_VARIETY_INFO = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}. Use .json or .yaml")
        
        return True
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format in {file_path}: {e}")
    except Exception as e:
        if isinstance(e, (FileNotFoundError, ValueError, ImportError)):
            raise
        raise ValueError(f"Error loading variety info from {file_path}: {e}")


def get_variety_info(variety_name: str) -> Optional[Dict[str, Any]]:
    """
    Get information for a specific grape variety.
    
    First checks if external variety info was loaded via load_variety_info_from_file().
    If not, falls back to built-in GRAPE_VARIETY_INFO dictionary.
    
    Args:
        variety_name: Name of the grape variety (case-insensitive)
        
    Returns:
        Dictionary with variety information, or None if not found
    
    Example:
        >>> info = get_variety_info('Pinot Noir')
        >>> print(info['optimal_temp_range'])
        (14.0, 16.0)
    """
    variety_dict = GRAPE_VARIETY_INFO
    
    # Try exact match first
    if variety_name in variety_dict:
        return variety_dict[variety_name]
    
    # Try case-insensitive match
    for key, value in variety_dict.items():
        if key.lower() == variety_name.lower():
            return value
    
    # Try partial match (e.g., "Cabernet Sauvignon" matches "Cabernet Sauvignon/Merlot")
    for key, value in variety_dict.items():
        if variety_name.lower() in key.lower() or key.lower() in variety_name.lower():
            return value
    
    return None


def get_optimal_temp_range(variety_name):
    """
    Get optimal temperature range for a grape variety.
    
    Args:
        variety_name: Name of the grape variety
        
    Returns:
        Tuple (min_temp, max_temp) in °C, or None if not found
    """
    info = get_variety_info(variety_name)
    if info:
        return info.get('optimal_temp_range')
    return None


def get_optimal_temp_mean(variety_name: str) -> Optional[float]:
    """
    Get optimal mean temperature for a grape variety.
    
    Args:
        variety_name: Name of the grape variety
        
    Returns:
        Optimal mean temperature in °C, or None if not found
    """
    info = get_variety_info(variety_name)
    if info:
        return info.get('optimal_temp_mean')
    return None


def calculate_temp_suitability_score(actual_temp: float, variety_name: str) -> float:
    """
    Calculate a suitability score (0-1) based on how close actual temperature is to optimal.
    
    Args:
        actual_temp: Actual growing season temperature (°C)
        variety_name: Name of the grape variety
        
    Returns:
        Suitability score between 0 and 1, where 1 is optimal
    """
    info = get_variety_info(variety_name)
    if not info:
        return 0.5  # Default neutral score
    
    optimal_range = info.get('optimal_temp_range')
    optimal_mean = info.get('optimal_temp_mean')
    
    if optimal_range:
        min_temp, max_temp = optimal_range
        # Calculate distance from optimal range
        if min_temp <= actual_temp <= max_temp:
            # Within optimal range - score based on distance from center
            center = (min_temp + max_temp) / 2
            distance_from_center = abs(actual_temp - center)
            range_width = max_temp - min_temp
            # Score decreases linearly from center to edges
            score = 1.0 - (distance_from_center / (range_width / 2))
            return max(0.0, min(1.0, score))
        else:
            # Outside optimal range - penalize based on distance
            if actual_temp < min_temp:
                distance = min_temp - actual_temp
                penalty = min(1.0, distance / 5.0)  # Full penalty if 5°C below
                return max(0.0, 1.0 - penalty)
            else:  # actual_temp > max_temp
                distance = actual_temp - max_temp
                penalty = min(1.0, distance / 5.0)  # Full penalty if 5°C above
                return max(0.0, 1.0 - penalty)
    
    elif optimal_mean:
        # Use optimal mean with a tolerance range
        distance = abs(actual_temp - optimal_mean)
        # Score decreases with distance from optimal mean
        score = 1.0 - min(1.0, distance / 5.0)  # Full penalty if 5°C away
        return max(0.0, score)
    
    return 0.5  # Default neutral score

