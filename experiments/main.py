"""
Main entry point for LLM-based wine rating prediction experiments.
"""
import logging
import argparse
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

from config import (DEFAULT_TARGET_YEARS, LLM_MODELS, DEFAULT_LLM_MODEL, 
                    PROMPT_TECHNIQUES, DEFAULT_PROMPT_TECHNIQUE, get_hemisphere_for_region,
                    get_target_years_for_region)
from data import load_ssp_data, get_available_validation_years
from experiments.predictor import predict_ratings_for_scenario, calculate_validation_metrics


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='LLM-based wine rating prediction for wine regions across different SSP scenarios',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  conda run -n solar python3 -m experiments.main --region Burgundy --data_dir burgundy --prompt_technique few-shot
  conda run -n solar python3 -m experiments.main --region Burgundy --data_dir burgundy --prompt_technique meta-prompt
  python3 -m experiments.main --region Burgundy --data_dir burgundy --target_years 2018 2030 2040
        """
    )
    
    parser.add_argument('--region', type=str, required=True,
                       help='Wine region name (e.g., Burgundy, Bordeaux, South Australia)')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to data directory containing SSP scenario CSV files')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for results (default: results/{region}/llm_predictions)')
    parser.add_argument('--ssp_scenarios', nargs='+', default=['ssp126', 'ssp245', 'ssp585'],
                       choices=['ssp126', 'ssp245', 'ssp585'],
                       help='SSP scenarios to process (default: all three)')
    parser.add_argument('--target_years', nargs='+', type=int, default=None,
                       help=f'Target years for prediction (default: auto-detect from region, or {DEFAULT_TARGET_YEARS})')
    parser.add_argument('--validation_years', nargs='+', type=int, default=None,
                       help='Years for validation/MSE calculation. If not specified, detect all years < 2022 with true ratings.')
    parser.add_argument('--hemisphere', type=str, default=None,
                       choices=['northern', 'southern'],
                       help='Hemisphere for growing season calculation (default: auto-detect from region name)')
    parser.add_argument('--model', type=str, default=DEFAULT_LLM_MODEL,
                       choices=list(LLM_MODELS.keys()),
                       help=f'LLM model to use (default: {DEFAULT_LLM_MODEL}). Available: {", ".join(LLM_MODELS.keys())}')
    parser.add_argument('--prompt_technique', type=str, default=DEFAULT_PROMPT_TECHNIQUE,
                       choices=['few-shot', 'meta-prompt', 'none'],
                       help=f'Prompt technique to use (default: {DEFAULT_PROMPT_TECHNIQUE}). Options: few-shot, meta-prompt, none')
    parser.add_argument('--log_file', type=str, default=None,
                       help='Log file path (default: {region}_llm_predictions_YYYYMMDD_HHMMSS.log)')
    
    return parser.parse_args()


def main():
    """Main function."""
    args = parse_arguments()
    
    # Set up paths
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        project_root = Path(__file__).parent.parent
        datasets_path = project_root / 'datasets' / data_dir.name
        if not datasets_path.exists():
            datasets_path = project_root / 'datasets' / str(data_dir)
            if not datasets_path.exists():
                raise FileNotFoundError(f"Data directory not found: {data_dir} (also checked: {datasets_path})")
    
    output_dir = Path(args.output_dir) if args.output_dir else Path(f'results/{args.region.lower().replace(" ", "_")}/llm_predictions')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create log directory structure: llm_results_log/{region}/
    log_base_dir = Path('llm_results_log')
    region_name = args.region.lower().replace(" ", "_")
    log_dir = log_base_dir / region_name
    log_dir.mkdir(parents=True, exist_ok=True)
    
    if args.log_file:
        log_file = Path(args.log_file) if Path(args.log_file).is_absolute() else log_dir / args.log_file
    else:
        log_file = log_dir / f'{region_name}_llm_predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ],
        force=True  # Override existing configuration
    )
    logger = logging.getLogger(__name__)
    
    # Auto-detect hemisphere if not specified
    if args.hemisphere is None:
        hemisphere = get_hemisphere_for_region(args.region)
        logger.info(f"Auto-detected hemisphere for {args.region}: {hemisphere}")
    else:
        hemisphere = args.hemisphere
    
    # Auto-detect target years if not specified
    if args.target_years is None:
        target_years = get_target_years_for_region(args.region)
        logger.info(f"Auto-detected target years for {args.region}: {target_years}")
    else:
        target_years = args.target_years
    
    logger.info("="*80)
    logger.info(f"Starting LLM Rating Predictions for {args.region}")
    logger.info("="*80)
    logger.info(f"Data directory: {data_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Target years: {target_years}")
    logger.info(f"Hemisphere: {hemisphere}")
    logger.info(f"SSP scenarios: {args.ssp_scenarios}")
    model_config = LLM_MODELS[args.model]
    logger.info(f"LLM Model: {args.model} ({model_config['description']}) - {model_config['model_name']}")
    prompt_tech_info = PROMPT_TECHNIQUES.get(args.prompt_technique, {})
    logger.info(f"Prompt Technique: {args.prompt_technique} - {prompt_tech_info.get('description', 'N/A')}")
    logger.info(f"Log file: {log_file.absolute()}")
    print(f"\n📝 Log file location: {log_file.absolute()}\n")
    
    # Validation years if not specified
    validation_years = args.validation_years
    if validation_years is None:
        try:
            df_sample = load_ssp_data(args.ssp_scenarios[0], data_dir)
            validation_years = get_available_validation_years(df_sample)
            if validation_years:
                logger.info(f"Validation years: {validation_years}")
            else:
                logger.warning("No validation years found (no years < 2022 with true ratings)")
        except Exception as e:
            logger.warning(f"Could not detect validation years: {e}")
            validation_years = []
    
    all_results = []
    
    # Process each SSP scenario
    for ssp_scenario in args.ssp_scenarios:
        try:
            results_df = predict_ratings_for_scenario(
                ssp_scenario, data_dir, output_dir, args.region,
                target_years, hemisphere, model_key=args.model,
                prompt_technique=args.prompt_technique
            )
            
            if len(results_df) > 0:
                # Calculate validation metrics
                calculate_validation_metrics(results_df, validation_years)
                
                # Save per-scenario results
                output_file = output_dir / f'predictions_{ssp_scenario}_{args.prompt_technique}.csv'
                results_df.to_csv(output_file, index=False)
                logger.info(f"Saved {len(results_df)} predictions to {output_file}")
                
                all_results.append(results_df)
        except Exception as e:
            logger.error(f"Error processing {ssp_scenario}: {e}", exc_info=True)
    
    # Combine all results
    if len(all_results) > 0:
        combined_df = pd.concat(all_results, ignore_index=True)
        
        # Reorder columns
        column_order = ['Year', 'Grape_variety', 'Pred_rating', 'Growth_suitability', 'True_rating', 
                       'SSP_scenario', 'Model', 'Confidence', 'Key_factors', 'Reasoning',
                       'Is_variety_suitable', 'Suitability_reasoning', 'Recommended_varieties']
        combined_df = combined_df[[col for col in column_order if col in combined_df.columns]]
        
        # Save combined results
        output_file = output_dir / f'predictions_all_scenarios_{args.prompt_technique}.csv'
        combined_df.to_csv(output_file, index=False)
        logger.info(f"\n{'='*80}")
        logger.info(f"Saved {len(combined_df)} total predictions to {output_file}")
        logger.info(f"{'='*80}")
        
        # Summary statistics
        logger.info("\nSummary Statistics:")
        for ssp in combined_df['SSP_scenario'].unique():
            ssp_data = combined_df[combined_df['SSP_scenario'] == ssp]
            logger.info(f"\n{ssp}:")
            logger.info(f"  Total predictions: {len(ssp_data)}")
            logger.info(f"  Avg predicted rating: {ssp_data['Pred_rating'].mean():.2f}")
            if ssp_data['True_rating'].notna().sum() > 0 and validation_years:
                validation_ssp = ssp_data[(ssp_data['Year'].isin(validation_years)) & (ssp_data['True_rating'].notna())]
                if len(validation_ssp) > 0:
                    mse = np.mean((validation_ssp['Pred_rating'] - validation_ssp['True_rating'])**2)
                    logger.info(f"  Validation Metrics (years {validation_years}):")
                    logger.info(f"    MSE: {mse:.4f}, RMSE: {np.sqrt(mse):.4f}, MAE: {np.mean(np.abs(validation_ssp['Pred_rating'] - validation_ssp['True_rating'])):.4f}")
                    logger.info(f"    Samples: {len(validation_ssp)}")
    
    logger.info("\n" + "="*80)
    logger.info("Prediction completed!")
    logger.info("="*80)


if __name__ == '__main__':
    main()
