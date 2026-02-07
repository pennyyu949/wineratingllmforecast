"""
Data loading functions for SSP scenario data.
"""
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def load_ssp_data(ssp_scenario: str, data_dir: Path) -> pd.DataFrame:
    """
    Load SSP scenario data.
    
    First tries to load from the provided data_dir. If not found, tries to load
    from datasets/ directory (for backward compatibility).
    
    Args:
        ssp_scenario: SSP scenario name (e.g., 'ssp126', 'ssp245', 'ssp585')
        data_dir: Path to data directory. Can be:
                 - Absolute path
                 - Relative path (will try datasets/ folder if not found)
                 - Just the folder name (will look in datasets/)
    
    Returns:
        DataFrame with SSP scenario data
    """
    file_path = data_dir / f'wine_data_{ssp_scenario}_with_variety.csv'
    
    # If file doesn't exist in data_dir, try datasets folder
    if not file_path.exists():
        # Get project root (parent of data/ folder)
        project_root = Path(__file__).parent.parent
        
        # Try datasets folder with the data_dir name
        if not data_dir.is_absolute():
            # If relative path, try datasets subfolder
            datasets_path = project_root / 'datasets' / data_dir.name / f'wine_data_{ssp_scenario}_with_variety.csv'
            if datasets_path.exists():
                file_path = datasets_path
                logger.info(f"Loading from datasets folder: {file_path}")
            else:
                # Try if data_dir is just a name and exists in datasets
                datasets_path = project_root / 'datasets' / str(data_dir) / f'wine_data_{ssp_scenario}_with_variety.csv'
                if datasets_path.exists():
                    file_path = datasets_path
                    logger.info(f"Loading from datasets folder: {file_path}")
                else:
                    raise FileNotFoundError(f"Data file not found in {data_dir} or datasets/{data_dir.name}: {file_path}")
        else:
            raise FileNotFoundError(f"Data file not found: {file_path}")
    
    df = pd.read_csv(file_path)
    
    # Normalize column names for consistency across regions
    # Rioja uses lowercase 'winery', 'wine', 'country' while others use 'Winery', 'Name', etc.
    column_mapping = {}
    
    # Normalize winery column (winery -> Winery)
    if 'winery' in df.columns and 'Winery' not in df.columns:
        column_mapping['winery'] = 'Winery'
    
    # Normalize wine/Name column (wine -> Name for consistency, or keep both)
    if 'wine' in df.columns and 'Name' not in df.columns:
        # Keep 'wine' but also add 'Name' as alias if needed
        # For now, we'll keep 'wine' as is since it's used in Rioja
        pass
    
    # Normalize Yr column (should be consistent, but check)
    if 'yr' in df.columns and 'Yr' not in df.columns:
        column_mapping['yr'] = 'Yr'
    
    # Normalize rating column (should be consistent, but check)
    if 'Rating' in df.columns and 'rating' not in df.columns:
        column_mapping['Rating'] = 'rating'
    
    # Apply column mapping
    if column_mapping:
        df = df.rename(columns=column_mapping)
        logger.info(f"Normalized column names: {column_mapping}")
    
    # Ensure required columns exist (case-insensitive check)
    required_columns = ['Winery', 'Yr', 'rating', 'grape_variety']
    available_columns = {col.lower(): col for col in df.columns}
    
    # Check if we have the required columns (case-insensitive)
    missing_columns = []
    for req_col in required_columns:
        if req_col.lower() not in available_columns:
            missing_columns.append(req_col)
    
    if missing_columns:
        logger.warning(f"Missing columns (case-insensitive): {missing_columns}")
        logger.warning(f"Available columns: {list(df.columns)}")
    
    logger.info(f"Loaded {len(df)} records from {ssp_scenario}")
    return df
