"""
Configuration constants for LLM-based wine rating prediction.
"""
from typing import List

# SSP scenario mapping
SSP_SCENARIOS = {
    'ssp126': 'SSP1-2.6 (Low Carbon Pathway - Mild Climate Change)',
    'ssp245': 'SSP2-4.5 (Intermediate Pathway - Moderate Climate Change)',
    'ssp585': 'SSP5-8.5 (High Carbon Pathway - Severe Climate Change)'
}

# Default target years for prediction
DEFAULT_TARGET_YEARS = [2018, 2030, 2040, 2050, 2060, 2070, 2080]

# LLM Model configurations
LLM_MODELS = {
    'deepseek-v3.2': {
        'model_name': 'deepseek-ai/DeepSeek-V3.2-exp',
        'temperature': 0.3,
        'max_tokens': 4000, 
        'description': 'DeepSeek V3.2 Experimental'
    },
    # 'gpt-4o': {
    #     'model_name': 'gpt-4o',
    #     'temperature': 0.3,
    #     'max_tokens': 2000,
    #     'description': 'GPT-4 Optimized'
    # },
    # 'gpt-4o-mini': {
    #     'model_name': 'gpt-4o-mini',
    #     'temperature': 0.3,
    #     'max_tokens': 2000,
    #     'description': 'GPT-4 Optimized Mini'
    # },
    # 'claude-3-5-sonnet': {
    #     'model_name': 'claude-3-5-sonnet-20241022',
    #     'temperature': 0.3,
    #     'max_tokens': 2000,
    #     'description': 'Claude 3.5 Sonnet'
    # },
}

# Default LLM model
DEFAULT_LLM_MODEL = 'deepseek-v3.2'

# Prompt techniques configuration
PROMPT_TECHNIQUES = {
    'few-shot': {
        'name': 'Few-Shot Prompting',
        'description': 'Uses earliest 5 years as examples to guide predictions',
        'enabled': True
    },
    'meta-prompt': {
        'name': 'Meta-Prompting',
        'description': 'Uses meta-cognitive approach: LLM analyzes task and develops strategy before predicting',
        'enabled': False
    }
}

# Default prompt technique
DEFAULT_PROMPT_TECHNIQUE = 'few-shot'  # Options: 'few-shot', 'meta-prompt', or 'none'

# Preprocessed data directory mapping for regions
PREPROCESSED_DIRS = {
    'California': 'datasets/california',
    'Bordeaux': 'datasets/bordeaux',
    'Burgundy': 'datasets/burgundy',
    'Coastal Region': 'datasets/coastal_region',
    'Rioja': 'datasets/rioja',
    'Toscana': 'datasets/toscana',
    'South Australia': 'datasets/south_australia',
    'Rheinland-Pfalz': 'datasets/rheiland',
    'Central Valley': 'datasets/central_valley_region',
}

# Hemisphere mapping for regions (southern hemisphere regions)
SOUTHERN_HEMISPHERE_REGIONS = {
    'South Australia': 'southern',
    'Coastal Region': 'southern',  # South Africa
    'Central Valley': 'southern',  # Chile (if applicable)
}

# Northern hemisphere regions (default, explicit for clarity)
NORTHERN_HEMISPHERE_REGIONS = {
    'California': 'northern',
    'Bordeaux': 'northern',
    'Burgundy': 'northern',
    'Rioja': 'northern',
    'Toscana': 'northern',
    'Rheinland-Pfalz': 'northern',
}


def get_hemisphere_for_region(region_name: str) -> str:
    """
    Get hemisphere for a given region name.
    
    Args:
        region_name: Name of the wine region
        
    Returns:
        'southern' if region is in southern hemisphere, 'northern' otherwise
    """
    return SOUTHERN_HEMISPHERE_REGIONS.get(region_name, 'northern')


# Region-specific target years configuration
REGION_TARGET_YEARS = {
    'Coastal Region': [2018, 2019, 2030, 2040, 2050, 2060, 2070, 2080],
    # Add other region-specific configurations as needed
}


def get_target_years_for_region(region_name: str) -> List[int]:
    """
    Get target years for a given region.
    
    Args:
        region_name: Name of the wine region
        
    Returns:
        List of target years for the region, or DEFAULT_TARGET_YEARS if not specified
    """
    return REGION_TARGET_YEARS.get(region_name, DEFAULT_TARGET_YEARS) 
