"""
Prompt building functions for LLM interactions.
"""
import pandas as pd
from typing import Dict, List, Optional
from config import SSP_SCENARIOS
from data.processors import format_climate_summary
from utils.grape_variety_info import get_variety_info


def build_meta_prompt_section(grape_variety: str, target_years: List[int],
                               historical_ratings: pd.DataFrame,
                               region: str) -> str:
    """Build meta-prompt section that guides LLM to analyze and develop strategy."""
    target_years_str = ', '.join(map(str, sorted(target_years)))
    
    meta_prompt = f"""
---

## Meta-Cognitive Analysis Framework

Before making predictions, please follow this structured thinking process:

### Step 1: Task Understanding
Analyze the prediction task for **{grape_variety}** in **{region}**:
- What are the key factors that historically influence wine ratings for this variety?
- How do climate conditions in {region} specifically affect this grape variety?
- What patterns do you observe in the historical rating data?

### Step 2: Strategy Development
Develop your prediction strategy:
- What climate indicators are most critical for each target year ({target_years_str})?
- How will you weight different climate factors (temperature, precipitation, etc.)?
- What thresholds or patterns will you use to assess quality?

### Step 3: Pattern Recognition
Identify patterns from historical data:
"""
    
    if len(historical_ratings) > 0:
        overall_mean = historical_ratings['rating_mean'].mean()
        overall_std = historical_ratings['rating_mean'].std()
        meta_prompt += f"- Historical average rating: {overall_mean:.2f} ± {overall_std:.2f}\n"
        meta_prompt += f"- Rating range: {historical_ratings['rating_min'].min():.2f} to {historical_ratings['rating_max'].max():.2f}\n"
        meta_prompt += f"- Consider: What years had exceptional ratings? What climate conditions contributed?\n"
    
    meta_prompt += f"""
### Step 4: Prediction Framework
Establish your prediction framework:
- How will you evaluate climate suitability (0.0-1.0 scale) for each year?
- What combination of factors will determine the final rating (0.0-5.0)?
- How will you handle extreme climate conditions or anomalies?

### Step 5: Validation Check
Before finalizing predictions:
- Are your predictions consistent with historical patterns?
- Do the ratings reflect the climate conditions appropriately?
- Are growth_suitability scores aligned with predicted ratings?

**Please start by sharing your analysis from Steps 1-3, then we'll proceed to predictions.**

---
"""
    return meta_prompt


def build_initial_prompt(grape_variety: str, target_years: List[int],
                        ssp_scenario: str, historical_ratings: pd.DataFrame,
                        historical_climate: Dict[int, Dict],
                        target_climates: Dict[int, Dict], 
                        true_ratings: Dict[int, float],
                        region: str = 'Burgundy',
                        hemisphere: str = 'northern',
                        few_shot_examples: Dict[int, Dict] = None,
                        prompt_technique: str = 'few-shot') -> str:
    """Build initial LLM prompt for multi-turn conversation."""
    
    scenario_desc = SSP_SCENARIOS.get(ssp_scenario, ssp_scenario)
    target_years_str = ', '.join(map(str, sorted(target_years)))
    
    prompt = f"""# Wine Rating Prediction Task

You are an expert wine critic and climate scientist specializing in **{region}** wines. 
We will have a multi-turn conversation to predict wine ratings for **{grape_variety}** across multiple vintage years.

## Task Overview

- **Grape Variety:** {grape_variety}
- **Target Years:** {target_years_str}
- **Climate Scenario:** {scenario_desc}
- **Region:** {region}
- **Hemisphere:** {hemisphere.capitalize()}

---

## Historical Rating Data

*Aggregated across all wineries for this grape variety*

"""
    
    if len(historical_ratings) > 0:
        prompt += "| Year | Mean Rating | Std Dev | Min | Max | Count |\n"
        prompt += "|------|-------------|---------|-----|-----|-------|\n"
        for _, row in historical_ratings.iterrows():
            std_str = f"{row['rating_std']:.2f}" if not pd.isna(row['rating_std']) else 'N/A'
            prompt += f"| {int(row['Yr'])} | {row['rating_mean']:.2f} | {std_str} | {row['rating_min']:.2f} | {row['rating_max']:.2f} | {int(row['rating_count'])} |\n"
        
        overall_mean = historical_ratings['rating_mean'].mean()
        overall_std = historical_ratings['rating_mean'].std()
        prompt += f"\n**Overall Historical Average:** `{overall_mean:.2f} ± {overall_std:.2f}`\n"
    else:
        prompt += "*No historical rating data available.*\n"
    
    # Add grape variety information
    variety_info = get_variety_info(grape_variety)
    if variety_info:
        prompt += "\n---\n\n## Grape Variety Information\n\n"
        prompt += f"### {grape_variety}\n\n"
        if variety_info.get('description'):
            prompt += f"**Description:** {variety_info['description']}\n\n"
        if variety_info.get('optimal_temp_range'):
            min_temp, max_temp = variety_info['optimal_temp_range']
            prompt += f"**Optimal Temperature Range:** {min_temp}°C - {max_temp}°C\n\n"
        if variety_info.get('wine_characteristics'):
            prompt += "**Wine Characteristics by Climate:**\n\n"
            for climate_type, chars in variety_info['wine_characteristics'].items():
                prompt += f"- **{climate_type.replace('_', ' ').title()}:**\n"
                for key, value in chars.items():
                    prompt += f"  - {key.replace('_', ' ').title()}: {value}\n"
            prompt += "\n"
    
    # Add few-shot examples if provided and technique is few-shot
    if prompt_technique == 'few-shot' and few_shot_examples and len(few_shot_examples) > 0:
        prompt += "\n---\n\n## Few-Shot Examples\n\n"
        prompt += "*These are examples from the earliest years in the dataset showing the relationship between climate conditions and actual wine ratings. Use these as reference when making predictions.*\n\n"
        
        for year in sorted(few_shot_examples.keys()):
            example = few_shot_examples[year]
            example_year = example['year']
            example_rating = example['rating']
            example_climate = example['climate']
            
            climate_summary = format_climate_summary(example_climate, example_year, hemisphere)
            
            prompt += f"### Example: Year {example_year}\n\n"
            prompt += f"**Actual Rating:** `{example_rating:.2f}`\n\n"
            prompt += f"**Climate Data:**\n\n```\n{climate_summary}\n```\n\n"
        
        prompt += "---\n\n"
    
    prompt += "\n---\n\n## Historical Climate Data\n\n"
    prompt += "*Sample years (last 5 years) - Aggregated for this grape variety*\n\n"
    # Show a few representative years
    sample_years = sorted(historical_climate.keys())[-5:]  # Last 5 years
    for year in sample_years:
        climate_summary = format_climate_summary(historical_climate[year], year, hemisphere)
        # Convert to markdown code block for better readability
        prompt += f"### Year {year}\n\n```\n{climate_summary}\n```\n\n"
    
    prompt += "---\n\n## Target Years Climate Data\n\n"
    for year in sorted(target_years):
        if year in target_climates:
            climate_summary = format_climate_summary(target_climates[year], year, hemisphere)
            prompt += f"### Year {year}\n\n```\n{climate_summary}\n```\n\n"
    
    # Add true ratings as reference (only for years that have true ratings)
    years_with_true_ratings = [y for y in target_years if y in true_ratings]
    if len(years_with_true_ratings) > 0:
        prompt += "---\n\n## Reference: Actual Ratings\n\n"
        prompt += "> **Note:** These are the actual ratings for some target years. Use them as reference to calibrate your predictions, but make predictions for **ALL** target years.\n\n"
        prompt += "| Year | Actual Rating |\n"
        prompt += "|------|---------------|\n"
        for year in sorted(years_with_true_ratings):
            prompt += f"| {year} | `{true_ratings[year]:.2f}` |\n"
        years_without_true = [y for y in target_years if y not in true_ratings]
        if len(years_without_true) > 0:
            prompt += f"\n**Years without reference data:** {', '.join(map(str, sorted(years_without_true)))}\n"
    
    prompt += f"""

---

## Task Instructions

Please analyze the historical rating patterns, historical climate conditions, and each target year's climate data. 
You can ask questions or share your analysis, and we will discuss before you provide final predictions.

### Rating Scale

- **Range:** 0.0 to 5.0 (where 5.0 is the highest quality)
- **Typical {region} ratings:** 3.0 to 4.5

### Key Considerations

1. **Historical Performance:** Consider the historical performance of this grape variety in {region}
2. **Climate Comparison:** Compare climate conditions in each target year to historical averages
3. **Growing Season:** Growing season conditions ({'April-October' if hemisphere == 'northern' else 'October-April'}) are most critical
4. **Climate Factors:** Temperature, precipitation, solar radiation, and humidity all affect wine quality
5. **Extreme Events:** Extreme weather events (very hot, very cold, excessive rain) typically reduce quality
6. **Regional Characteristics:** Consider the regional characteristics of {region} wines
7. **Climate Trends:** Consider how climate trends across years may affect ratings
"""
    
    if len(years_with_true_ratings) > 0:
        prompt += f"""8. **Calibration:** For years with reference ratings provided above, use them to calibrate your understanding of the rating scale and patterns
9. **Prediction:** For years without reference ratings, make predictions based on climate conditions and historical patterns

"""
    
    # Add meta-prompt section if enabled
    if prompt_technique == 'meta-prompt':
        meta_section = build_meta_prompt_section(grape_variety, target_years, historical_ratings, region)
        prompt += meta_section
    else:
        prompt += """---

## Next Steps

Please start by sharing your initial analysis or any questions you have about the data.

"""
    
    return prompt


def build_final_prediction_request(target_years: List[int]) -> str:
    """Build prompt to request final predictions."""
    target_years_str = ', '.join(map(str, sorted(target_years)))
    return f"""Now please provide your final predictions in the following JSON format:
{{
    "predictions": [
        {{
            "year": 2018,
            "predicted_rating": 3.85,
            "growth_suitability": 0.75,
            "confidence": 0.85,
            "reasoning": "Brief explanation for this specific year",
            "key_factors": [
                {{
                    "factor": "Temperature",
                    "impact": "positive",
                    "description": "How this factor affects the rating for this specific year"
                }},
                {{
                    "factor": "Precipitation",
                    "impact": "neutral",
                    "description": "How this factor affects the rating for this specific year"
                }}
            ]
        }},
        {{
            "year": 2030,
            "predicted_rating": 4.12,
            "growth_suitability": 0.82,
            "confidence": 0.80,
            "reasoning": "Brief explanation for this specific year",
            "key_factors": [
                {{
                    "factor": "Growing Season Length",
                    "impact": "positive",
                    "description": "How this factor affects the rating for this specific year"
                }}
            ]
        }}
    ],
    "overall_key_factors": [
        {{
            "factor": "Temperature",
            "importance": "high",
            "description": "How this factor generally affects wine ratings across all years"
        }}
    ]
}}

CRITICAL REQUIREMENTS - ALL FIELDS ARE MANDATORY:
1. **Every prediction MUST include ALL of these fields:**
   - "year": integer (the target year)
   - "predicted_rating": float between 0.0 and 5.0
   - "growth_suitability": float between 0.0 and 1.0 (REQUIRED - do not omit this field!)
   - "confidence": float between 0.0 and 1.0
   - "reasoning": string (brief explanation for that specific year)
   - "key_factors": array of objects (top 3-5 factors for that year)

2. **growth_suitability field (REQUIRED for every prediction):**
   - Must be a float between 0.0 and 1.0
   - 1.0 = Optimal conditions for this grape variety
   - 0.5 = Moderate/acceptable conditions
   - 0.0 = Poor/unsuitable conditions
   - Consider: temperature alignment with optimal range, precipitation levels, growing season length, extreme weather events, etc.
   - **DO NOT OMIT THIS FIELD - it is mandatory for every prediction!**

3. **key_factors field:**
   - Must be an array with 3-5 factors for each year
   - Each factor must have: "factor" (name), "impact" (positive/negative/neutral), "description"

4. **overall_key_factors field (REQUIRED at root level):**
   - Must be an array with 5-7 factors affecting ratings across all years
   - Each factor MUST be a dictionary object with these exact fields:
     * "factor": string (name of the factor, e.g., "Temperature", "Precipitation")
     * "importance": string (one of: "high", "medium", "low")
     * "description": string (detailed explanation of how this factor affects ratings)
   - **DO NOT use string arrays** - each factor must be a complete dictionary object
   - Example format:
     ```json
     "overall_key_factors": [
         {{"factor": "Temperature", "importance": "high", "description": "Temperature is the most critical factor..."}},
         {{"factor": "Precipitation", "importance": "medium", "description": "Precipitation patterns affect..."}}
     ]
     ```

5. **Return only valid JSON, no other text.**
6. **Include predictions for ALL target years: {target_years_str}**

Remember: The "growth_suitability" field is MANDATORY and must be included in EVERY prediction object!
"""


def build_variety_suitability_question(grape_variety: str, final_year: int, region: str) -> str:
    """
    Build a question about grape variety suitability for the final target year.
    
    Args:
        grape_variety: Current grape variety being predicted
        final_year: The final year in target_years
        region: Wine region name
    
    Returns:
        Prompt string asking about variety suitability
    """
    return f"""Based on the climate conditions for year {final_year}, please evaluate whether {grape_variety} is still suitable for growing in {region}.

Please provide your assessment in the following JSON format:
{{
    "final_year": {final_year},
    "current_variety": "{grape_variety}",
    "is_suitable": <true/false>,
    "suitability_reasoning": "<explanation of why it is or isn't suitable>",
    "recommended_varieties": [
        {{
            "variety_name": "<name of recommended variety>",
            "reasoning": "<why this variety would be suitable for the climate conditions in {final_year}>"
        }},
        ...
    ]
}}

IMPORTANT:
- If "is_suitable" is true, "recommended_varieties" can be empty or contain alternative varieties that might also work well.
- If "is_suitable" is false, "recommended_varieties" should contain at least one alternative variety that would be better suited.
- Consider the climate conditions, temperature trends, and how they align with different grape variety requirements.
- Return only valid JSON, no other text.
"""
