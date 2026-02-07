"""
Main prediction logic for wine rating predictions.
"""
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import List

from config import SSP_SCENARIOS
from data import (
    load_ssp_data,
    get_historical_ratings_by_variety,
    get_historical_climate_by_variety,
    get_true_rating,
    get_earliest_five_years_for_few_shot
)
from models import build_initial_prompt, call_llm_for_prediction, get_openai_client

logger = logging.getLogger(__name__)


def predict_ratings_for_scenario(ssp_scenario: str, data_dir: Path,
                                 output_dir: Path, region: str,
                                 target_years: List[int],
                                 hemisphere: str = 'northern',
                                 model_key: str = None,
                                 prompt_technique: str = 'few-shot') -> pd.DataFrame:
    """Predict ratings for all grape varieties and target years for a given SSP scenario."""
    logger.info(f"\n{'='*80}")
    logger.info(f"Processing SSP Scenario: {ssp_scenario} ({SSP_SCENARIOS.get(ssp_scenario, ssp_scenario)})")
    logger.info(f"Region: {region}")
    logger.info(f"{'='*80}")
    
    # Load data
    df = load_ssp_data(ssp_scenario, data_dir)
    
    # Get unique grape varieties
    grape_varieties = df['grape_variety'].dropna().unique().tolist()
    
    # Initialize LLM client
    client = get_openai_client()
    
    # Store results
    results = []
    all_key_factors = []  # Store overall key factors for all varieties
    
    # Process by grape variety: for each variety, predict all target years together
    for grape_variety in grape_varieties:
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing Grape Variety: {grape_variety}")
        logger.info(f"Target Years: {', '.join(map(str, target_years))}")
        logger.info(f"{'='*80}")
        
        # Get aggregated historical ratings for this variety
        historical_ratings = get_historical_ratings_by_variety(df, grape_variety, max(target_years))
        
        # Get aggregated historical climate data for this variety
        historical_climate = get_historical_climate_by_variety(df, grape_variety, max(target_years))
        
        # Skip if no historical data at all
        if len(historical_ratings) == 0 and len(historical_climate) == 0:
            logger.warning(f"No historical data for {grape_variety}, skipping")
            continue
        
        # Get climate data for all target years
        target_climates = {}
        for target_year in target_years:
            variety_data = df[(df['grape_variety'] == grape_variety) & (df['Yr'] == target_year)]
            if len(variety_data) == 0:
                logger.warning(f"Missing climate data for {grape_variety} year {target_year}, skipping")
                continue
            
            year_data = variety_data.iloc[0]
            target_climate = {key: {} for key in ['temperature', 'precipitation', 'wind', 'rsds', 'humidity']}
            for month in range(1, 13):
                month_str = f'{month:02d}'
                for key in target_climate.keys():
                    target_climate[key][month] = year_data.get(f'{key}_month{month_str}', np.nan)
            target_climates[target_year] = target_climate
        
        if not target_climates:
            logger.warning(f"No climate data for {grape_variety}, skipping")
            continue
        
        # Get true ratings for target years (if available) to use as reference
        true_ratings = {}
        for target_year in target_years:
            true_rating = get_true_rating(df, grape_variety, target_year)
            if true_rating is not None:
                true_ratings[target_year] = true_rating
        
        if len(true_ratings) > 0:
            logger.info(f"Found true ratings for {len(true_ratings)} target years: {sorted(true_ratings.keys())}")
        
        # Get few-shot examples if enabled
        few_shot_examples = None
        if prompt_technique == 'few-shot':
            few_shot_examples = get_earliest_five_years_for_few_shot(df, grape_variety)
            if few_shot_examples:
                logger.info(f"Few-shot: Using {len(few_shot_examples)} examples from years {sorted(few_shot_examples.keys())}")
            else:
                logger.warning(f"Few-shot requested but no examples found for {grape_variety}")
        
        # Build initial prompt for multi-turn conversation
        initial_prompt = build_initial_prompt(grape_variety, target_years, ssp_scenario,
                                             historical_ratings, historical_climate, target_climates, 
                                             true_ratings, region, hemisphere,
                                             few_shot_examples=few_shot_examples,
                                             prompt_technique=prompt_technique)
        
        # Call LLM with multi-turn conversation
        logger.info(f"Starting multi-turn conversation with LLM for {grape_variety} (all {len(target_years)} years)...")
        prediction_result = call_llm_for_prediction(client, initial_prompt, target_years, 
                                                     max_turns=5, model_key=model_key,
                                                     grape_variety=grape_variety, region=region)
        
        if prediction_result is None:
            logger.error(f"Failed to get predictions for {grape_variety}")
            continue
        
        # Store overall key factors
        variety_overall_factors = prediction_result.get('overall_key_factors')
        if variety_overall_factors and isinstance(variety_overall_factors, list):
            for factor in variety_overall_factors:
                if isinstance(factor, dict):
                    all_key_factors.append({
                        'Grape_variety': grape_variety,
                        'SSP_scenario': ssp_scenario,
                        'Factor': factor.get('factor', ''),
                        'Importance': factor.get('importance', ''),
                        'Description': factor.get('description', '')
                    })
                else:
                    all_key_factors.append({
                        'Grape_variety': grape_variety,
                        'SSP_scenario': ssp_scenario,
                        'Factor': str(factor),
                        'Importance': '',
                        'Description': ''
                    })
        
        # Log overall key factors
        if variety_overall_factors and isinstance(variety_overall_factors, list):
            logger.info(f"\n{'='*80}")
            logger.info(f"Overall Key Factors for {grape_variety}:")
            for i, factor in enumerate(variety_overall_factors[:7], 1):
                if isinstance(factor, dict):
                    logger.info(f"  {i}. {factor.get('factor', 'N/A')} ({factor.get('importance', 'N/A')}): {factor.get('description', 'N/A')}")
                else:
                    logger.info(f"  {i}. {str(factor)}")
            logger.info(f"{'='*80}\n")
        
        # Log variety suitability assessment if available
        if 'variety_suitability' in prediction_result:
            suitability = prediction_result['variety_suitability']
            final_year = max(target_years)
            logger.info(f"\n{'='*80}")
            logger.info(f"Variety Suitability Assessment for {final_year}:")
            logger.info(f"  Current Variety: {grape_variety}")
            logger.info(f"  Is Suitable: {suitability.get('is_suitable', 'N/A')}")
            logger.info(f"  Reasoning: {suitability.get('suitability_reasoning', 'N/A')}")
            if suitability.get('recommended_varieties'):
                logger.info(f"  Recommended Varieties:")
                for rec in suitability['recommended_varieties']:
                    logger.info(f"    - {rec.get('variety_name', 'N/A')}: {rec.get('reasoning', 'N/A')}")
            logger.info(f"{'='*80}\n")
        
        # Process predictions for each year
        variety_results = []
        for pred in prediction_result['predictions']:
            year = int(pred.get('year'))
            
            if year not in target_years:
                logger.warning(f"Unexpected year {year} in prediction, skipping")
                continue
            
            # Get true rating if available (aggregated)
            true_rating = get_true_rating(df, grape_variety, year)
            
            # Format key factors
            key_factors = pred.get('key_factors', [])
            if key_factors and isinstance(key_factors, list):
                factors_str = '; '.join([
                    f.get('factor', '') if isinstance(f, dict) else str(f) 
                    for f in key_factors[:5]
                ])
            else:
                factors_str = ''
            
            # Store result
            result = {
                'Year': year,
                'Grape_variety': grape_variety,
                'Pred_rating': float(pred['predicted_rating']),
                'Growth_suitability': float(pred.get('growth_suitability', np.nan)),
                'True_rating': true_rating if true_rating is not None else np.nan,
                'Confidence': pred.get('confidence', np.nan),
                'Reasoning': pred.get('reasoning', ''),
                'Key_factors': factors_str,
                'SSP_scenario': ssp_scenario,
                'Model': model_key if model_key else 'default',
                'Is_variety_suitable': np.nan,
                'Suitability_reasoning': '',
                'Recommended_varieties': ''
            }
            
            # Add variety suitability info for the final year
            if year == max(target_years) and 'variety_suitability' in prediction_result:
                suitability = prediction_result['variety_suitability']
                result['Is_variety_suitable'] = suitability.get('is_suitable', np.nan)
                result['Suitability_reasoning'] = suitability.get('suitability_reasoning', '')
                recommended = suitability.get('recommended_varieties', [])
                if recommended:
                    rec_names = [r.get('variety_name', '') for r in recommended]
                    result['Recommended_varieties'] = '; '.join(rec_names)
            variety_results.append(result)
            results.append(result)
        
        # Output summary
        if variety_results:
            variety_df = pd.DataFrame(variety_results)
            logger.info(f"\n{'-'*80}")
            logger.info(f"{grape_variety}: {len(variety_df)} predictions, avg {variety_df['Pred_rating'].mean():.2f}")
            for _, row in variety_df.iterrows():
                true_str = f"{row['True_rating']:.2f}" if not pd.isna(row['True_rating']) else 'N/A'
                logger.info(f"  {int(row['Year'])}: Pred {row['Pred_rating']:.2f}, True: {true_str}")
            logger.info(f"{'-'*80}")
    
    # Create DataFrame
    results_df = pd.DataFrame(results)
    
    # Save overall key factors to a separate file
    if len(all_key_factors) > 0:
        factors_df = pd.DataFrame(all_key_factors)
        factors_file = output_dir / f'key_factors_{ssp_scenario}_{prompt_technique}.csv'
        factors_df.to_csv(factors_file, index=False)
        logger.info(f"Saved key factors analysis to {factors_file}")
    
    return results_df


def calculate_validation_metrics(results_df: pd.DataFrame, validation_years: List[int] = None) -> None:
    """
    Calculate and log validation metrics for validation years.
    
    Args:
        results_df: DataFrame with predictions and true ratings
        validation_years: List of years to validate. If None, automatically detect all years < 2022 with true ratings.
    """
    if len(results_df) == 0:
        return
    
    # If validation_years not provided, auto-detect from results
    if validation_years is None:
        validation_data_all = results_df[
            (results_df['Year'] < 2022) &
            (results_df['True_rating'].notna())
        ]
        if len(validation_data_all) == 0:
            logger.info("\nNo validation data available (no years < 2022 with true ratings)")
            return
        validation_years = sorted(validation_data_all['Year'].unique().tolist())
        logger.info(f"\nValidation years: {validation_years}")
    
    if len(validation_years) == 0:
        logger.info("\nNo validation years specified")
        return
    
    # Calculate metrics for each validation year
    all_validation_data = []
    for validation_year in validation_years:
        validation_data = results_df[
            (results_df['Year'] == validation_year) &
            (results_df['True_rating'].notna())
        ]
        
        if len(validation_data) > 0:
            mse = np.mean((validation_data['Pred_rating'] - validation_data['True_rating'])**2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(validation_data['Pred_rating'] - validation_data['True_rating']))
            
            logger.info(f"\n{'='*80}")
            logger.info(f"Validation Results for {validation_year}:")
            logger.info(f"  MSE: {mse:.4f}")
            logger.info(f"  RMSE: {rmse:.4f}")
            logger.info(f"  MAE: {mae:.4f}")
            logger.info(f"  Samples: {len(validation_data)}")
            logger.info(f"{'='*80}")
            
            all_validation_data.append(validation_data)
    
    # Calculate overall metrics across all validation years
    if len(all_validation_data) > 1:
        combined_validation = pd.concat(all_validation_data, ignore_index=True)
        overall_mse = np.mean((combined_validation['Pred_rating'] - combined_validation['True_rating'])**2)
        overall_rmse = np.sqrt(overall_mse)
        overall_mae = np.mean(np.abs(combined_validation['Pred_rating'] - combined_validation['True_rating']))
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Overall Validation Results (across all validation years):")
        logger.info(f"  MSE: {overall_mse:.4f}")
        logger.info(f"  RMSE: {overall_rmse:.4f}")
        logger.info(f"  MAE: {overall_mae:.4f}")
        logger.info(f"  Total Samples: {len(combined_validation)}")
        logger.info(f"  Validation Years: {validation_years}")
        logger.info(f"{'='*80}")
