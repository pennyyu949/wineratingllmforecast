"""
Prompt building functions for LLM interactions.
"""
import os
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple
import json

from config import (
    DEFAULT_API_TOTAL_CONTEXT_TOKENS,
    DEFAULT_LLM_MAX_COMPLETION_TOKENS,
    DEFAULT_LLM_MODEL,
    RATING_SCALE_MAX,
    RATING_SCALE_MIN,
    SSP_SCENARIO_IDS,
    SSP_SCENARIOS,
)
from data.processors import format_climate_summary
from utils.grape_variety_info import get_variety_info
from wineclimate.prompt_bank import load_prior_knowledge

logger = logging.getLogger(__name__)


def format_ssp_context(active_ssp: str) -> str:
    """Human-readable SSP legend for Meteorologist prompts."""
    key = str(active_ssp).strip().lower()
    lines = [
        f"Active scenario for this forecast: **{key}** — {SSP_SCENARIOS.get(key, key)}",
        "SSP reference (Shared Socioeconomic Pathways × radiative forcing; future climate inputs use the matching CMIP6 ensemble):",
    ]
    for sid in SSP_SCENARIO_IDS:
        desc = SSP_SCENARIOS.get(sid, sid)
        tag = "  ← this run" if sid == key else ""
        lines.append(f"  - **{sid}**: {desc}{tag}")
    return "\n".join(lines)


def estimate_text_tokens(text: str) -> int:
    """
    Estimate token count for text. Must match conversation.estimate_tokens so prompt
    builder and truncation logic use the same budget. Uses ~2.5 chars per token
    (conservative for structured/JSON text).
    """
    if not text:
        return 0
    return int(len(text) / 2.5)


def format_climate_summary_simplified(climate: Dict, year: Optional[int] = None, 
                                      hemisphere: str = 'northern') -> str:
    """Format climate data as ultra-minimal summary (compact format, no labels)."""
    # Growing season months
    if hemisphere.lower() == 'southern':
        growing_months = [10, 11, 12, 1, 2, 3, 4]
    else:
        growing_months = [4, 5, 6, 7, 8, 9, 10]
    
    # Calculate values
    temps = [climate['temperature'].get(m, np.nan) for m in growing_months]
    avg_temp = np.nanmean(temps)
    
    from wineclimate.data.world.climate_units import monthly_precip_mm

    yr = int(year) if year is not None else 2000
    precs_mm = []
    for m in growing_months:
        p = climate["precipitation"].get(m, np.nan)
        precs_mm.append(monthly_precip_mm(p, yr, m) if not np.isnan(p) else np.nan)
    total_prec = np.nansum(precs_mm)
    
    winds = [climate['wind'].get(m, np.nan) for m in growing_months]
    avg_wind = np.nanmean(winds)
    
    rsds = [climate['rsds'].get(m, np.nan) for m in growing_months]
    avg_rsds = np.nanmean(rsds)
    
    humidity = [climate['humidity'].get(m, np.nan) for m in growing_months]
    avg_humidity = np.nanmean(humidity)
    
    return (
        f"T{avg_temp:.1f}C P{total_prec:.0f}mm W{avg_wind:.2f}m/s "
        f"S{avg_rsds:.0f}W/m2 H{avg_humidity:.6f}kg/kg"
    )


def _should_use_simplified_climate(max_prompt_tokens: Optional[int], 
                                   available_tokens: Optional[int],
                                   include_detailed_instructions: bool) -> bool:
    """Determine if simplified climate format should be used."""
    return (max_prompt_tokens and available_tokens is not None and available_tokens < 0) or \
           (not include_detailed_instructions)


def _format_climate_data(climate: Dict, year: int, hemisphere: str,
                        use_simplified: bool) -> str:
    """Format climate data using appropriate format."""
    if use_simplified:
        return format_climate_summary_simplified(climate, year, hemisphere)
    return format_climate_summary(climate, year, hemisphere)


def smart_select_historical_years(historical_ratings: pd.DataFrame, 
                                   historical_climate: Dict[int, Dict],
                                   num_years: int) -> List[int]:
    """
    Intelligently select historical years to include.
    Prioritizes years with:
    1. High variance (more informative)
    2. Recent years (more relevant)
    3. Years with both rating and climate data
    """
    if len(historical_ratings) == 0:
        return sorted(historical_climate.keys())[-num_years:] if historical_climate else []
    
    # Score years based on informativeness
    year_scores = {}
    for _, row in historical_ratings.iterrows():
        year = int(row['Yr'])
        if year not in historical_climate:
            continue
        
        # Score based on variance (higher variance = more informative)
        variance_score = row['rating_std'] if not pd.isna(row['rating_std']) else 0
        
        # Score based on recency (more recent = higher score)
        max_year = historical_ratings['Yr'].max()
        recency_score = (year - historical_ratings['Yr'].min()) / (max_year - historical_ratings['Yr'].min() + 1)
        year_scores[year] = variance_score * 0.6 + recency_score * 0.4
    
    # Sort by score and take top N
    sorted_years = sorted(year_scores.items(), key=lambda x: x[1], reverse=True)
    selected_years = [year for year, _ in sorted_years[:num_years]]
    
    # If we don't have enough scored years, fill with most recent
    if len(selected_years) < num_years:
        all_years = sorted(set(historical_ratings['Yr'].tolist()) & set(historical_climate.keys()))
        for year in reversed(all_years):
            if year not in selected_years:
                selected_years.append(year)
                if len(selected_years) >= num_years:
                    break
    
    return sorted(selected_years)


def build_meta_prompt_section(grape_variety: str, target_years: List[int],
                               historical_ratings: pd.DataFrame,
                               region: str, simplified: bool = False) -> str:
    """Build meta-prompt section that guides LLM to analyze and develop strategy."""
    target_years_str = ', '.join(map(str, sorted(target_years)))
    
    # Ultra-minimal meta-prompt
    meta_prompt = f"""
---

## Task

Predict {grape_variety} {region} {target_years_str}. Rating: 0.0-5.0, suitability: 0.0-1.0.
"""
    if not simplified and len(historical_ratings) > 0:
        overall_mean = historical_ratings['rating_mean'].mean()
        meta_prompt += f"Avg: {overall_mean:.2f}\n"
    
    meta_prompt += "---\n"
    return meta_prompt


def build_initial_prompt(grape_variety: str, target_years: List[int],
                        ssp_scenario: str, historical_ratings: pd.DataFrame,
                        historical_climate: Dict[int, Dict],
                        target_climates: Dict[int, Dict], 
                        true_ratings: Dict[int, float],
                        region: str = 'Burgundy',
                        hemisphere: str = 'northern',
                        few_shot_examples: Dict[int, Dict] = None,
                        prompt_technique: str = 'few-shot',
                        max_prompt_tokens: int = None) -> str:
    """
    Build initial LLM prompt for multi-turn conversation.
    
    Args:
        max_prompt_tokens: Maximum estimated tokens for prompt. If provided and prompt is too long,
                          will automatically reduce historical data, few-shot examples, etc.
    """
    
    scenario_desc = SSP_SCENARIOS.get(ssp_scenario, ssp_scenario)
    target_years_str = ', '.join(map(str, sorted(target_years)))
    
    num_historical_years = 5  # Default: show last 5 years
    num_historical_rating_rows = 10  # Default: show 10 most recent years in rating table
    num_few_shot_examples = 5  # Default: show 5 few-shot examples
    include_variety_info = True
    include_detailed_instructions = True
    available_tokens = None  # Initialize for use in later checks
    
    if max_prompt_tokens:
        base_prompt_estimate = 100  # Task overview and basic structure (ultra-minimal: title + separator only)
        instructions_estimate = 300  
        target_climate_estimate = len(target_years) * 100  
        
        meta_prompt_estimate = 0
        if prompt_technique == 'meta-prompt':
            meta_prompt_estimate = 200 + len(target_years) * 10  # Minimal meta-prompt
            logger.info(f"Meta-prompt technique detected. Reserving ~{meta_prompt_estimate} tokens for meta-cognitive framework.")
        
        safety_margin = int(max_prompt_tokens * 0.25)
        fixed_content_tokens = base_prompt_estimate + instructions_estimate + target_climate_estimate + meta_prompt_estimate
        available_tokens = max_prompt_tokens - fixed_content_tokens - safety_margin
        
        logger.debug(f"Token allocation: base={base_prompt_estimate}, instructions={instructions_estimate}, "
                    f"target_climate={target_climate_estimate}, meta={meta_prompt_estimate}, "
                    f"safety_margin={safety_margin}, available for variable content={available_tokens}")
        
        # If available_tokens is negative, we need to be very aggressive and simplify fixed content
        if available_tokens < 0:
            logger.warning(f"CRITICAL: Fixed content ({fixed_content_tokens} tokens) exceeds available space "
                         f"({max_prompt_tokens} tokens). Aggressively simplifying fixed content.")
            
            base_prompt_estimate = 80  # Ultra-minimal: just title and separator
            instructions_estimate = 200  # Even more minimal
            target_climate_estimate = len(target_years) * 80  # Reduced to 80 per year
            if prompt_technique == 'meta-prompt':
                meta_prompt_estimate = 50 + len(target_years) * 1  # Even more minimal
                logger.info(f"Using ultra-minimal meta-prompt for limited space. New estimate: ~{meta_prompt_estimate} tokens")
            
            fixed_content_tokens = base_prompt_estimate + instructions_estimate + target_climate_estimate + meta_prompt_estimate
            safety_margin = int(max_prompt_tokens * 0.30)  # Increase to 30% when space is tight
            available_tokens = max_prompt_tokens - fixed_content_tokens - safety_margin
            
            # Set absolute minimums for variable content
            num_historical_years = 1
            num_historical_rating_rows = 1  # Only 1 row
            num_few_shot_examples = 0
            include_variety_info = False
            include_detailed_instructions = False
            
            # Recalculate with minimum historical data estimate (more conservative)

            historical_data_estimate = 90 + 100  # Rating table + 1 year climate
            total_estimate = fixed_content_tokens + historical_data_estimate
            
            logger.info(f"After aggressive simplification: fixed={fixed_content_tokens}, historical={historical_data_estimate}, "
                       f"total={total_estimate}, limit={max_prompt_tokens}, margin={max_prompt_tokens - total_estimate}")
            
            # If still exceeds after simplification, we need to reduce target years climate data
            if total_estimate > max_prompt_tokens * 0.85:
                logger.warning(f"Still exceeds limit after simplification ({total_estimate} > {max_prompt_tokens * 0.85}). "
                             f"Will reduce target years climate data during build.")
                # Reduce target climate estimate further
                target_climate_estimate = len(target_years) * 60  # Even more aggressive (60 tokens/year)
                fixed_content_tokens = base_prompt_estimate + instructions_estimate + target_climate_estimate + meta_prompt_estimate
                safety_margin = int(max_prompt_tokens * 0.30)  # Keep 30% margin
                available_tokens = max_prompt_tokens - fixed_content_tokens - safety_margin
        # Adjust based on available tokens
        # When using meta-prompt, be more aggressive in reducing other content
        elif prompt_technique == 'meta-prompt':
            # Meta-prompt needs more space, so reduce other content more aggressively
            if available_tokens < 1500:
                # Very limited space: reduce everything significantly
                num_historical_years = 1
                num_historical_rating_rows = 1  # Only 1 row minimum
                num_few_shot_examples = 0  # Meta-prompt doesn't use few-shot, but set to 0 for clarity
                include_variety_info = False  # Skip variety info to save space
                include_detailed_instructions = False
                logger.warning(f"Meta-prompt: Prompt space is very limited ({available_tokens} tokens available). Reducing data to absolute minimum.")
            elif available_tokens < 2000:
                # Limited space: reduce significantly
                num_historical_years = 2
                num_historical_rating_rows = 5  # Limit rating table rows
                num_few_shot_examples = 0
                include_variety_info = False
                include_detailed_instructions = False
                logger.warning(f"Meta-prompt: Prompt space is limited ({available_tokens} tokens available). Reducing data significantly.")
            elif available_tokens < 4000:
                # Moderate space: reduce moderately
                num_historical_years = 3
                num_historical_rating_rows = 7  # Limit rating table rows
                include_variety_info = False  # Skip detailed variety characteristics
                logger.info(f"Meta-prompt: Prompt space is moderate ({available_tokens} tokens available). Reducing data moderately.")
            elif available_tokens < 6000:
                # Good space: slight reduction
                num_historical_years = 4
                num_historical_rating_rows = 8  # Limit rating table rows
                logger.info(f"Meta-prompt: Prompt space is good ({available_tokens} tokens available). Slightly reducing data.")
        else:
            # Few-shot prompting: standard optimization
            if available_tokens < 3000:
                # Very limited space: reduce everything
                num_historical_years = 2
                num_historical_rating_rows = 5  # Limit rating table rows
                num_few_shot_examples = 2
                include_detailed_instructions = False
                logger.warning(f"Prompt space is very limited ({available_tokens} tokens available). Reducing data to minimum.")
            elif available_tokens < 5000:
                # Limited space: reduce moderately
                num_historical_years = 3
                num_historical_rating_rows = 7  # Limit rating table rows
                num_few_shot_examples = 3
                logger.info(f"Prompt space is limited ({available_tokens} tokens available). Reducing data moderately.")
            elif available_tokens < 8000:
                # Moderate space: slight reduction
                num_historical_years = 4
                num_historical_rating_rows = 8  # Limit rating table rows
                num_few_shot_examples = 4
                logger.info(f"Prompt space is moderate ({available_tokens} tokens available). Slightly reducing data.")
    
    prompt = f"""# {grape_variety} {region} {target_years_str} {ssp_scenario}

## Historical Ratings
"""
    
    if len(historical_ratings) > 0:
        if len(historical_ratings) > num_historical_rating_rows:
            # Select most recent N years for the table
            historical_ratings_display = historical_ratings.nlargest(num_historical_rating_rows, 'Yr')
            table_note = ""  # Remove verbose note to save tokens
        else:
            historical_ratings_display = historical_ratings
            table_note = ""
        
        # Historical ratings table with key statistics
        prompt += "| Year | Mean Rating | Std Dev | Min | Max | Count |\n"
        prompt += "|------|-------------|---------|-----|-----|-------|\n"
        for _, row in historical_ratings_display.iterrows():
            std_str = f"{row['rating_std']:.2f}" if not pd.isna(row['rating_std']) else 'N/A'
            prompt += f"| {int(row['Yr'])} | {row['rating_mean']:.2f} | {std_str} | {row['rating_min']:.2f} | {row['rating_max']:.2f} | {int(row['rating_count'])} |\n"
        
        # Overall statistics computed from all historical data
        overall_mean = historical_ratings['rating_mean'].mean()
        overall_std = historical_ratings['rating_mean'].std()
        prompt += f"\n**Average:** {overall_mean:.2f} ± {overall_std:.2f} (all {len(historical_ratings)} years)"
    else:
        prompt += "*No historical rating data available.*\n"
    
    # Remove variety info section - not critical, saves tokens
    
    # Add few-shot examples if provided and technique is few-shot - ultra-simplified format
    if prompt_technique == 'few-shot' and few_shot_examples and len(few_shot_examples) > 0:
        prompt += "\n---\n## Examples\n"
        
        # Limit number of examples based on available space
        example_years = sorted(few_shot_examples.keys())[:num_few_shot_examples]
        use_simplified = _should_use_simplified_climate(max_prompt_tokens, available_tokens, include_detailed_instructions)
        for year in example_years:
            example = few_shot_examples[year]
            climate_summary = _format_climate_data(example['climate'], example['year'], hemisphere, use_simplified)
            # Ultra-simplified: remove markdown code blocks and extra formatting
            prompt += f"{year}: {example['rating']:.2f}\n{climate_summary}\n"
        
        prompt += "---\n"
    
    prompt += "\n---\n## Historical Climate\n"
    sample_years = smart_select_historical_years(historical_ratings, historical_climate, num_historical_years)
    use_simplified = _should_use_simplified_climate(max_prompt_tokens, available_tokens, include_detailed_instructions)
    for year in sample_years:
        climate_summary = _format_climate_data(historical_climate[year], year, hemisphere, use_simplified)
        # Remove markdown formatting to save tokens
        prompt += f"{year}:\n{climate_summary}\n"
    
    prompt += "---\n## Target Years Climate\n"
    use_simplified = _should_use_simplified_climate(max_prompt_tokens, available_tokens, include_detailed_instructions)
    for year in sorted(target_years):
        if year in target_climates:
            climate_summary = _format_climate_data(target_climates[year], year, hemisphere, use_simplified)
            # Remove markdown formatting to save tokens
            prompt += f"{year}:\n{climate_summary}\n"
    
    # Add true ratings as reference (only for years that have true ratings) - simplified format
    years_with_true_ratings = [y for y in target_years if y in true_ratings]
    if len(years_with_true_ratings) > 0:
        prompt += "---\n\n## Reference\n\n"
        ref_str = ", ".join([f"{y}:{true_ratings[y]:.2f}" for y in sorted(years_with_true_ratings)])
        prompt += f"{ref_str}\n"
        prompt += (
            "Only the listed years above have observed true ratings. "
            "For all other target years, true rating is unknown (do NOT invent or claim historical true values).\n"
        )
    # Build instructions section - ultra-minimal
    if include_detailed_instructions:
        instructions_section = f"""

---

## Instructions

Rating: 0.0-5.0 (2 decimals). JSON: {{"predictions": [{{"year": 2018, "predicted_rating": 3.85, "growth_suitability": 0.75, "confidence": 0.85, "reasoning": "...", "key_factors": [...]}}], "overall_key_factors": [...]}}

Required: All years ({target_years_str}). Each: year, predicted_rating, growth_suitability (REQUIRED), confidence, reasoning, key_factors (3-5). Include overall_key_factors (5-7).

Critical scoring rules:
- Do NOT treat `is_suitable=false` (or low growth_suitability) as an automatic `predicted_rating=0.00`.
- `predicted_rating` is a wine-quality score (0.0-5.0), while suitability is a separate indicator.
- For future years without true labels, never claim "historical/true rating = X" for that year.
- Avoid unrealistic cliff drops to exactly 0.00 unless climate evidence strongly supports complete failure.
- Base claims on available variables only: ratings, growing-season temperature, precipitation, rsds, huss, wind, sample counts, and supplied future climate.
- Do NOT claim measured acidity, pH, Brix/sugar, alcohol, tannin, anthocyanin, or phenolic values unless they are explicitly provided in the data.
- You may discuss acidity, sugar accumulation, phenolic ripeness, disease pressure, or style drift only as domain-prior mechanisms/risks inferred from the observed climate variables, clearly marked as inference.
- Reasoning should connect available climate evidence → viticulture/ripening mechanism → wine-quality rating or suitability impact.

Response: JSON only.
"""
    else:
        # Ultra-simplified instructions
        instructions_section = f"""

---

## Instructions

Rating: 0.0-5.0. JSON: {{"predictions": [{{"year": 2018, "predicted_rating": 3.85, "growth_suitability": 0.75, "confidence": 0.85, "reasoning": "...", "key_factors": [...]}}], "overall_key_factors": [...]}}

Required: All years ({target_years_str}). Each: year, predicted_rating, growth_suitability (REQUIRED), confidence, reasoning, key_factors. Include overall_key_factors.

Critical scoring rules:
- Do NOT set `predicted_rating` to 0.00 just because suitability is low/false.
- Keep rating and suitability as separate signals.
- Do NOT invent true/historical ratings for future target years.
- Use only provided climate/rating variables as evidence.
- Do NOT claim measured acidity, pH, sugar/Brix, alcohol, tannin, anthocyanin, or phenolic values unless provided; mention them only as inferred risks/mechanisms.
- Reasoning must link climate evidence to viticulture/ripening mechanism to rating/suitability.

Response: JSON only.
"""
    
    prompt += instructions_section
    
    # Simplify instructions if prompt is too long
    if not include_detailed_instructions:
        # Find and replace the JSON format section with a minimal version
        # Remove the detailed JSON example (saves ~300-400 tokens)
        json_example_start = prompt.find("```json")
        json_example_end = prompt.find("```", json_example_start + 7) + 3 if json_example_start != -1 else -1
        
        if json_example_start != -1 and json_example_end != -1:
            # Replace detailed JSON example with minimal one
            minimal_json = """```json
{
    "predictions": [{"year": 2018, "predicted_rating": 3.85, "growth_suitability": 0.75, "confidence": 0.85, "reasoning": "...", "key_factors": [{"factor": "Temperature", "impact": "positive", "description": "..."}]}],
    "overall_key_factors": [{"factor": "Temperature", "importance": "high", "description": "..."}]
}
```"""
            prompt = prompt[:json_example_start] + minimal_json + prompt[json_example_end:]
        
        # Remove "Key Considerations" section (saves ~200 tokens)
        key_considerations_start = prompt.find("### Key Considerations")
        if key_considerations_start != -1:
            # Find the end of Key Considerations section (before "## IMPORTANT")
            important_start = prompt.find("## IMPORTANT: Response Format Requirements", key_considerations_start)
            if important_start != -1:
                prompt = prompt[:key_considerations_start] + prompt[important_start:]
        
        # Simplify "Response Format Requirements" section (saves ~150 tokens)
        response_format_start = prompt.find("## IMPORTANT: Response Format Requirements")
        if response_format_start != -1:
            # Replace with minimal version
            minimal_format = """## Response Format

Return ONLY valid JSON. No text before/after. No markdown blocks. Start with {, end with }.
"""
            # Find where this section ends (before meta-prompt or end)
            next_section = prompt.find("---\n\n##", response_format_start + 50)
            if next_section != -1:
                prompt = prompt[:response_format_start] + minimal_format + prompt[next_section:]
            else:
                # If no next section, replace to end
                prompt = prompt[:response_format_start] + minimal_format
        
        requirements_start = prompt.find("**REQUIREMENTS:**")
        if requirements_start != -1:
            # Find end of requirements (before Key Considerations or Response Format)
            requirements_end = prompt.find("\n\n###", requirements_start)
            if requirements_end == -1:
                requirements_end = prompt.find("\n\n##", requirements_start)
            if requirements_end != -1:
                minimal_requirements = """**REQUIRED:** "predictions" array with objects: year (int), predicted_rating (0.0-5.0, 2 decimals), growth_suitability (0.0-1.0, REQUIRED), confidence (0.0-1.0), reasoning (string), key_factors (array). Include "overall_key_factors" array at root. Reasoning must use provided climate/rating evidence; do not claim measured acidity, pH, sugar/Brix, alcohol, tannin, anthocyanin, or phenolic values unless provided.
"""
                prompt = prompt[:requirements_start] + minimal_requirements + prompt[requirements_end:]
    
    # Add meta-prompt section if enabled
    if prompt_technique == 'meta-prompt':
        use_simplified_meta = _should_use_simplified_climate(max_prompt_tokens, available_tokens, include_detailed_instructions)
        prompt += build_meta_prompt_section(grape_variety, target_years, historical_ratings, region, 
                                            simplified=use_simplified_meta)
    else:
        # Remove verbose "Next Steps" section to save tokens
        pass
    
    if max_prompt_tokens:
        estimated_tokens = estimate_text_tokens(prompt)
        max_iterations = 5  # Increase iterations for more aggressive reduction
        iteration = 0
        
        # If initial estimate was negative, be more aggressive from the start
        if available_tokens is not None and available_tokens < 0 and estimated_tokens > max_prompt_tokens:
            logger.warning(f"Initial prompt ({estimated_tokens} tokens) exceeds limit ({max_prompt_tokens}) even after simplification. "
                         f"Reducing target climate data...")
            prompt_parts = prompt.split("## Target Years Climate")
            if len(prompt_parts) > 1:
                base_prompt = prompt_parts[0]
                target_section = prompt_parts[1]
                essential_years = sorted(target_years)
                if len(essential_years) > 4:
                    # Keep first 2 and last 2 years
                    keep_years = essential_years[:2] + essential_years[-2:]
                    logger.warning(f"Reducing target years from {len(target_years)} to {len(keep_years)} to fit within limit")
                else:
                    keep_years = essential_years
                
                # Rebuild target climate section with fewer years
                new_target_section = "\n\n## Target Years Climate\n\n"
                for year in keep_years:
                    if year in target_climates:
                        climate_summary = format_climate_summary_simplified(target_climates[year], year, hemisphere)
                        new_target_section += f"\n**{year}:**\n```\n{climate_summary}\n```\n"
                remaining = target_section.split("---\n\n##", 1)
                if len(remaining) > 1:
                    prompt = base_prompt + new_target_section + "---\n\n##" + remaining[1]
                else:
                    remaining2 = target_section.split("\n---\n\n## Instructions", 1)
                    prompt = base_prompt + new_target_section + (remaining2[1] if len(remaining2) > 1 else "")
                estimated_tokens = estimate_text_tokens(prompt)
        
        while estimated_tokens > max_prompt_tokens and iteration < max_iterations:
            iteration += 1
            excess_tokens = estimated_tokens - max_prompt_tokens
            excess_ratio = excess_tokens / estimated_tokens
            
            logger.warning(f"Built prompt exceeds limit: {estimated_tokens} > {max_prompt_tokens} "
                          f"(excess: {excess_tokens} tokens, {excess_ratio*100:.1f}%). "
                          f"Applying reduction (iteration {iteration})...")
            
            # Strategy: reduce in order of priority (least critical first)
            # 1. Reduce historical climate data (if possible)
            if num_historical_years > 1:
                num_historical_years = max(1, num_historical_years - 1)
                # Rebuild historical climate section
                prompt_parts = prompt.split("## Historical Climate")
                if len(prompt_parts) > 1:
                    base_prompt = prompt_parts[0]
                    remaining = prompt_parts[1].split("---\n\n## Target Years Climate", 1)
                    if len(remaining) > 1:
                        historical_section = "\n---\n\n## Historical Climate\n\n"
                        historical_section += ""
                        sample_years = smart_select_historical_years(historical_ratings, historical_climate, num_historical_years)
                        use_simplified = _should_use_simplified_climate(max_prompt_tokens, available_tokens, include_detailed_instructions)
                        for year in sample_years:
                            climate_summary = _format_climate_data(historical_climate[year], year, hemisphere, use_simplified)
                            historical_section += f"\n**{year}:**\n```\n{climate_summary}\n```\n"
                        # Remove note to save tokens (no note added)
                        prompt = base_prompt + historical_section + "---\n\n## Target Years Climate" + remaining[1]
                        estimated_tokens = estimate_text_tokens(prompt)
                        logger.info(f"After reducing historical years to {num_historical_years}: {estimated_tokens} tokens")
                        continue
            
            # 2. Reduce few-shot examples (if using few-shot)
            if prompt_technique == 'few-shot' and num_few_shot_examples > 0:
                num_few_shot_examples = max(0, num_few_shot_examples - 1)
                # Rebuild few-shot section
                prompt_parts = prompt.split("## Examples")
                if len(prompt_parts) > 1:
                    base_prompt = prompt_parts[0]
                    remaining = prompt_parts[1].split("---\n\n", 1)
                    if len(remaining) > 1:
                        few_shot_section = "\n---\n\n## Examples\n\n"
                        few_shot_section += ""
                        if few_shot_examples and num_few_shot_examples > 0:
                            example_years = sorted(few_shot_examples.keys())[:num_few_shot_examples]
                            use_simplified = _should_use_simplified_climate(max_prompt_tokens, available_tokens, include_detailed_instructions)
                            for year in example_years:
                                example = few_shot_examples[year]
                                climate_summary = _format_climate_data(example['climate'], example['year'], hemisphere, use_simplified)
                                few_shot_section += f"\n**{example['year']}:** Rating {example['rating']:.2f}\n```\n{climate_summary}\n```\n"

                        few_shot_section += "---\n\n"
                        prompt = base_prompt + few_shot_section + remaining[1]
                        estimated_tokens = estimate_text_tokens(prompt)
                        logger.info(f"After reducing few-shot examples to {num_few_shot_examples}: {estimated_tokens} tokens")
                        continue
                else:
                    pass
            
            # 3. Reduce historical rating table rows
            if num_historical_rating_rows > 3:
                num_historical_rating_rows = max(3, num_historical_rating_rows - 2)
                # Rebuild historical rating table
                prompt_parts = prompt.split("## Historical Ratings")
                if len(prompt_parts) > 1:
                    base_prompt = prompt_parts[0]
                    remaining = prompt_parts[1].split("\n---\n\n", 1)
                    if len(remaining) > 1:
                        rating_section = "\n---\n\n## Historical Ratings\n\n"
                        if len(historical_ratings) > 0:
                            if len(historical_ratings) > num_historical_rating_rows:
                                historical_ratings_display = historical_ratings.nlargest(num_historical_rating_rows, 'Yr')
                                table_note = ""  # Remove verbose note to save tokens
                            else:
                                historical_ratings_display = historical_ratings
                                table_note = ""
                            rating_section += "| Year | Mean Rating | Std Dev | Min | Max | Count |\n"
                            rating_section += "|------|-------------|---------|-----|-----|-------|\n"
                            for _, row in historical_ratings_display.iterrows():
                                std_str = f"{row['rating_std']:.2f}" if not pd.isna(row['rating_std']) else 'N/A'
                                rating_section += f"| {int(row['Yr'])} | {row['rating_mean']:.2f} | {std_str} | {row['rating_min']:.2f} | {row['rating_max']:.2f} | {int(row['rating_count'])} |\n"
                            overall_mean = historical_ratings['rating_mean'].mean()
                            overall_std = historical_ratings['rating_mean'].std()
                            rating_section += f"\n**Average:** {overall_mean:.2f} ± {overall_std:.2f} (all {len(historical_ratings)} years)"
                        else:
                            rating_section += "*No historical rating data available.*\n"
                        prompt = base_prompt + rating_section + "\n---\n\n" + remaining[1]
                        estimated_tokens = estimate_text_tokens(prompt)
                        logger.info(f"After reducing rating table rows to {num_historical_rating_rows}: {estimated_tokens} tokens")
                        continue
            
            # If we get here, we've tried all reductions but still exceed limit
            # This should not happen if token estimation is accurate, but log a warning
            if estimated_tokens > max_prompt_tokens:
                logger.error(f"CRITICAL: Prompt still exceeds limit after {iteration} reduction attempts: "
                           f"{estimated_tokens} > {max_prompt_tokens}. "
                           f"This indicates token estimation may be inaccurate. "
                           f"Prompt will be truncated in prediction.py")
            break
        
        if estimated_tokens <= max_prompt_tokens:
            logger.info(f"Prompt length verified: {estimated_tokens} tokens (within limit of {max_prompt_tokens})")
    
    return prompt


def build_prior_knowledge_section(*, compact: bool = True) -> str:
    """Domain prior from ``datasets/prompt_bank``."""
    if compact:
        return load_prior_knowledge(
            [
                "red_wine_viticulture",
                "ssp_scenarios_climate",
                "jones_2012_climate_maturity_groupings",
                "climate_change_and_wine",
            ]
        )
    return load_prior_knowledge()


def build_meteorologist_prior_section(*, max_chars: int = 800) -> str:
    """Minimal prior for Meteorologist (Jones details come from JSON block)."""
    text = load_prior_knowledge(["climate_change_and_wine", "ssp_scenarios_climate"])
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20].rstrip() + "\n\n[... prior truncated ...]"


def _rating_anchor_from_yearly(yearly: List[Dict]) -> Dict | None:
    from models.validation import rating_anchor_from_yearly

    return rating_anchor_from_yearly(yearly)


def _compact_yearly_row(row: Dict) -> Dict:
    out: Dict = {"year": row.get("year"), "n": row.get("n_samples")}
    if row.get("rating_mean") is not None:
        out["rating"] = round(float(row["rating_mean"]), 2)
    if row.get("gs_mean_temp_c") is not None:
        out["gs_temp_C"] = round(float(row["gs_mean_temp_c"]), 2)
    prec = row.get("gs_total_prec_mm")
    if prec is not None:
        out["gs_prec_mm"] = round(float(prec), 1)
    rsds = row.get("gs_mean_rsds_wm2")
    if rsds is not None:
        out["gs_rsds_Wm2"] = round(float(rsds), 1)
    huss = row.get("gs_mean_huss_kgkg")
    if huss is not None:
        out["gs_huss_kgkg"] = round(float(huss), 6)
    nv = row.get("national_vineyard_area_ha")
    if nv is not None:
        out["national_vineyard_ha"] = round(float(nv), 0)
    return out


def _compact_monthly_signals(signals: List[Dict], *, top_n: int = 4) -> List[Dict]:
    if not signals:
        return []
    scored = []
    for s in signals:
        tc = s.get("temp_corr_with_rating")
        pc = s.get("prec_corr_with_rating")
        score = 0.0
        if tc is not None and not (isinstance(tc, float) and np.isnan(tc)):
            score = max(score, abs(float(tc)))
        if pc is not None and not (isinstance(pc, float) and np.isnan(pc)):
            score = max(score, abs(float(pc)))
        scored.append((score, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    for _, s in scored[:top_n]:
        item: Dict = {"month": s.get("month")}
        if s.get("temp_corr_with_rating") is not None:
            item["temp_r"] = round(float(s["temp_corr_with_rating"]), 3)
        if s.get("prec_corr_with_rating") is not None:
            item["prec_r"] = round(float(s["prec_corr_with_rating"]), 3)
        out.append(item)
    return out


def compact_structurer_for_prompt(
    structurer_output: Dict,
    *,
    max_yearly: int = 6,
    monthly_top_n: int = 3,
) -> Dict:
    """Shrink Structurer JSON for Meteorologist (keep trends + recent/early years)."""
    region = structurer_output.get("region") or {}
    yearly = list(structurer_output.get("yearly_series") or [])
    yearly.sort(key=lambda r: int(r.get("year") or 0))
    note = None
    if len(yearly) > max_yearly:
        head_n = max(1, max_yearly // 4)
        tail_n = max_yearly - head_n
        picked = yearly[:head_n] + yearly[-tail_n:]
        note = f"{head_n} earliest + {tail_n} latest of {len(yearly)} years"
        yearly = picked
    vineyard = structurer_output.get("vineyard") or {}
    payload: Dict = {
        "country": region.get("country"),
        "province": region.get("province"),
        "variety": structurer_output.get("variety"),
        "n_samples": (structurer_output.get("meta") or {}).get("n_samples_slice"),
        "vineyard_ha": vineyard.get("area_ha"),
        "trends": structurer_output.get("trends"),
        "data_quality": (structurer_output.get("meta") or {}).get("data_quality"),
        "experiment_recommended": (structurer_output.get("meta") or {}).get(
            "experiment_recommended"
        ),
        "trend_fields": {
            "rating": "WineMag mean rating (0–100)",
            "gs_temp": "growing-season mean temperature °C",
            "gs_prec": "growing-season total precipitation mm",
            "gs_rsds": "growing-season mean rsds W/m²",
            "gs_huss": "growing-season mean huss kg/kg",
        },
        "yearly_units": {
            "gs_temp_C": "growing-season mean °C",
            "gs_prec_mm": "growing-season total mm (monthly = mm/day × days)",
            "gs_rsds_Wm2": "growing-season mean W/m²",
            "gs_huss_kgkg": "growing-season mean specific humidity (CMIP huss)",
            "national_vineyard_ha": "national vineyard surface area (ha), FAO stat year aligned to wine year",
        },
        "yearly": [_compact_yearly_row(r) for r in yearly],
        "rating_anchor": _rating_anchor_from_yearly(yearly),
        "monthly_corr_top": _compact_monthly_signals(
            structurer_output.get("monthly_signals") or [], top_n=monthly_top_n
        ),
    }
    if note:
        payload["yearly_note"] = note
    from wineclimate.terroir.geo import slice_geo_from_structurer

    geo = slice_geo_from_structurer(structurer_output)
    if geo["lat"] is not None:
        payload["lat"] = round(float(geo["lat"]), 3)
    if geo["lon"] is not None:
        payload["lon"] = round(float(geo["lon"]), 3)
    if geo["alt_m"] is not None:
        payload["alt_m"] = round(float(geo["alt_m"]), 1)
    if geo["lat"] is not None and geo["lon"] is not None:
        payload["centroid"] = [payload["lat"], payload["lon"]]
    return payload


def compact_jones_for_variety(jones_maturity: Dict | None, variety: str) -> Dict:
    if not jones_maturity:
        return {}
    cultivars = jones_maturity.get("cultivars") or []
    key = variety.strip().lower()
    matched = [c for c in cultivars if key in str(c.get("name", "")).lower()]
    if not matched:
        matched = cultivars[:2]
    slim = []
    for c in matched[:3]:
        slim.append(
            {
                "name": c.get("name"),
                "t_premium_c": [c.get("t_min_premium"), c.get("t_max_premium")],
                "class": c.get("maturity_class"),
            }
        )
    env = (jones_maturity.get("global_envelopes") or {}).get("premium_wine")
    return {"premium_wine_gs_temp_c": env, "cultivars": slim}


def _format_future_climate_compact(
    future_by_year: Dict[int, Dict],
    country: str,
    *,
    ultra: bool = False,
) -> str:
    from config import get_hemisphere_for_country

    hemisphere = get_hemisphere_for_country(country)
    lines = []
    for year in sorted(future_by_year.keys()):
        climate = future_by_year[year]
        if ultra:
            lines.append(
                f"{year}: {format_climate_summary_simplified(climate, year, hemisphere)}"
            )
        else:
            lines.append(f"{year}: {format_climate_summary(climate, year, hemisphere)}")
    return "\n".join(lines)


NO_RETRIEVAL_PROMPT = (
    "(No retrieved passages. Pathways variety, context, geosim, and envsim were omitted. "
    "Do not substitute prompt-bank or other static literature. "
    "Use History JSON and Future GS climate only.)"
)


def _bundle_has_passages(bundle: Dict | object | None) -> bool:
    if not bundle:
        return False
    passages = getattr(bundle, "passages", None)
    if passages is None and isinstance(bundle, dict):
        passages = bundle.get("passages")
    return bool(passages)


def format_retrieval_for_prompt(bundle: Dict | None) -> str:
    """Format retrieval bundle dict for Meteorologist prompt."""
    if not bundle:
        return "(No retrieved passages; use prior knowledge and structured stats only.)"
    from wineclimate.rag.retriever import format_retrieval_bundle
    from wineclimate.rag.schemas import RetrievalBundle

    if hasattr(bundle, "passages"):
        return format_retrieval_bundle(bundle)
    if isinstance(bundle, dict):
        try:
            return format_retrieval_bundle(RetrievalBundle.model_validate(bundle))
        except Exception:
            passages = bundle.get("passages") or []
            if not passages:
                return "(No retrieved passages; use prior knowledge and structured stats only.)"
    else:
        return "(No retrieved passages; use prior knowledge and structured stats only.)"
    lines = []
    notes = bundle.get("consistency_notes") or []
    if notes:
        lines.append(
            "SOURCE CONSISTENCY (larger-sample evidence prioritized when sources conflict):\n"
            + "\n".join(f"- {n}" for n in notes)
        )
    for p in passages:
        if isinstance(p, dict):
            lines.append(
                f"[id={p.get('id')} | Source: {p.get('source')} | Pathway: {p.get('pathway')} | "
                f"Relevance: {p.get('score', 0):.3f}]\n{p.get('content', '')}"
            )
    return "\n\n".join(lines) if lines else "(empty retrieval)"


def build_meteorologist_prompt(
    structurer_output: Dict,
    future_by_year: Dict[int, Dict],
    *,
    ssp: str,
    target_years: List[int],
    jones_maturity: Dict | None = None,
    rating_min: float = RATING_SCALE_MIN,
    rating_max: float = RATING_SCALE_MAX,
    compact: bool = True,
    retrieval_bundle: Dict | None = None,
    use_static_prior_fallback: bool = True,
    province_variety_alignment: str | None = None,
) -> str:
    """Prompt for Meteorologist in Wine (validate slice, 0–100 rating, proof required)."""
    region = structurer_output.get("region", {})
    country = region.get("country", "")
    province = region.get("province", "")
    variety = structurer_output.get("variety", "")
    ssp_context = format_ssp_context(ssp)
    years_str = ", ".join(map(str, sorted(target_years)))

    has_rag = _bundle_has_passages(retrieval_bundle)
    omit_static_prior = not has_rag and not use_static_prior_fallback
    if compact:
        struct_payload = compact_structurer_for_prompt(structurer_output)
        struct_json = json.dumps(struct_payload, ensure_ascii=False, separators=(",", ":"))
        future_txt = _format_future_climate_compact(future_by_year, country, ultra=True)
        jones_txt = json.dumps(
            compact_jones_for_variety(jones_maturity, variety),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        prior = (
            "(See RETRIEVED KNOWLEDGE below.)"
            if has_rag
            else (
                build_meteorologist_prior_section()
                if use_static_prior_fallback
                else "(No static prior.)"
            )
        )
        retrieval_txt = (
            NO_RETRIEVAL_PROMPT
            if omit_static_prior
            else format_retrieval_for_prompt(retrieval_bundle)
        )
    else:
        struct_json = json.dumps(structurer_output, indent=2, ensure_ascii=False)[:12000]
        future_txt = _format_future_climate_compact(future_by_year, country, ultra=False)
        jones_txt = ""
        if jones_maturity:
            jones_txt = json.dumps(jones_maturity.get("cultivars", [])[:20], indent=2)[:4000]
        prior = (
            "(No static prior.)"
            if omit_static_prior
            else build_prior_knowledge_section(compact=True)
        )
        retrieval_txt = (
            NO_RETRIEVAL_PROMPT
            if omit_static_prior
            else format_retrieval_for_prompt(retrieval_bundle)
        )

    if province_variety_alignment is None and country and province and variety:
        from wineclimate.experiment.variety_recommendations import (
            build_province_variety_alignment_prompt_section,
        )

        province_variety_alignment = build_province_variety_alignment_prompt_section(
            country, province, variety
        )
    province_block = (
        f"\n{province_variety_alignment}\n" if province_variety_alignment else ""
    )

    est = (
        estimate_text_tokens(struct_json)
        + estimate_text_tokens(future_txt)
        + estimate_text_tokens(prior)
        + estimate_text_tokens(retrieval_txt)
        + estimate_text_tokens(province_block)
    )
    try:
        from models.client import get_model_config, llm_api_context_limit

        _cfg = get_model_config(os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL))
        api_context = llm_api_context_limit(_cfg) or DEFAULT_API_TOTAL_CONTEXT_TOKENS
        max_completion = int(_cfg.get("max_tokens", DEFAULT_LLM_MAX_COMPLETION_TOKENS))
    except (ValueError, ImportError):
        api_context = DEFAULT_API_TOTAL_CONTEXT_TOKENS
        max_completion = DEFAULT_LLM_MAX_COMPLETION_TOKENS
    logger.info(
        "Meteorologist prompt (compact=%s): ~%s tokens in data blocks (struct+fut+prior); "
        "api_context=%s max_completion=%s",
        compact,
        est,
        api_context,
        max_completion,
    )

    return f"""Task: **{variety}**, **{country} — {province}**, forecast years **{years_str}**.
Ratings **{rating_min}–{rating_max}** (match historical `rating`).

{ssp_context}

Prior:
{prior}

RETRIEVED KNOWLEDGE — each passage is formatted as
[Source: author et al. year - publication, Relevance: score] content.
Weight evidence by Relevance; prefer peer-reviewed journals and larger-N sources when reasoning conflicts.
When SOURCE CONSISTENCY notes appear, follow the higher-N evidence; do not cite suppressed conflicting passages.
{retrieval_txt}

History JSON:
{struct_json}

Future GS climate (T°C, P_mm, W_m/s, rsds_W/m², huss_kg/kg):
{future_txt}

Jones:
{jones_txt}
{province_block}
Requirements:
- Ground scientific claims in RETRIEVED KNOWLEDGE or History JSON (use evidence type retrieval with ref=id, or yearly_stat).
- Do not invent literature; if uncertain, lower confidence and state extrapolation.
- Do not claim measured acidity, pH, Brix/sugar, alcohol, tannin, anthocyanin, or phenolic values unless provided in History JSON or Future GS climate. Discuss them only as domain-prior mechanisms/risks inferred from available climate variables.
- Each prediction year MUST include non-empty public `reasoning` (2–4 sentences) and `key_factors` (2–4 objects). This is an auditable explanation, not hidden chain-of-thought. Never use placeholder text like "Projected rating for YEAR under SSP climate trajectory."
- Structure each year's `reasoning` as: (1) evidence sentence citing that year's Future GS climate values and relevant historical rating/trend context; (2) mechanism sentence connecting those values to vine physiology, ripening window, water/disease risk, or variety traits; (3) impact sentence mapping the mechanism to `predicted_rating` and `growth_suitability`; (4) uncertainty sentence when extrapolating or using chemistry/style/disease as inferred risk/proxy.
- When possible, also include optional `reasoning_trace` inside each prediction with string fields: `evidence`, `mechanism`, `impact`, `uncertainty`. Keep it concise and consistent with `reasoning`.
- If discussing acidity, sugar, phenolics, tannin, alcohol, disease pressure, or style drift, label it as inference/risk/proxy from the provided climate variables rather than an observed measurement.
- Proof claims must have non-empty `statement` text and cite at least one retrieval passage id or yearly/future climate statistic.
- **Rating anchor:** History JSON includes `rating_anchor` (recent_mean, recent_last_year, recent_last_rating). For **2017–2020** and **2030**, keep `predicted_rating` consistent with the recent historical trajectory unless that year's Future GS climate clearly diverges from recent History JSON — cite both in `reasoning`. Avoid optimistic jumps >5 points above `rating_anchor.recent_mean` without explicit climate justification.
- Return JSON only with predictions (all years), proof (>=2 claims), variety_recommendations_2080 (exactly 1 red-wine variety; follow PROVINCIAL 2080 VARIETY ALIGNMENT above; never recommend white/non-red grapes such as Chardonnay, Riesling, Chenin Blanc, Sauvignon Blanc, or Viognier; suitability_score 0.0–1.0; non-empty rationale citing 2080 climate), overall_key_factors (5–7; include at least one `importance`: "high"; each `description` must be one sentence citing climate mechanism or risk — never repeat the `factor` name alone).

Example top-level shape (abbreviated):
{{"predictions": [{{"year": 2030, "predicted_rating": 88.5, "growth_suitability": 0.76, "confidence": 0.7, "reasoning": "...", "reasoning_trace": {{"evidence": "...", "mechanism": "...", "impact": "...", "uncertainty": "..."}}, "key_factors": [...]}}], "proof": {{"claims": [...]}}, "variety_recommendations_2080": [{{"variety": "Syrah", "suitability_score": 0.74, "rationale": "..."}}], "overall_key_factors": [...]}}
"""


def build_final_prediction_request(
    target_years: List[int],
    *,
    rating_min: float = 0.0,
    rating_max: float = 5.0,
    require_proof: bool = False,
) -> str:
    """Build prompt to request final predictions - ultra-minimal version."""
    target_years_str = ", ".join(map(str, sorted(target_years)))
    example_rating = 88.5 if rating_max > 10 else 3.85
    proof_line = (
        ', "proof": {"claims": [{"statement": "...", "evidence": [{"type": "yearly_stat", "field": "trends.rating", "value": "grow"}]}]}'
        if require_proof
        else ""
    )
    return f"""Provide predictions for {target_years_str} in JSON format:

{{"predictions": [{{"year": 2030, "predicted_rating": {example_rating}, "growth_suitability": 0.75, "confidence": 0.85, "reasoning": "...", "key_factors": [{{"factor": "Temperature", "impact": "positive", "description": "..."}}]}}], "overall_key_factors": [{{"factor": "Temperature", "importance": "high", "description": "..."}}]{proof_line}}}

Required: All years. Each prediction: year, predicted_rating ({rating_min}-{rating_max}), growth_suitability (0.0-1.0, REQUIRED), confidence (0.0-1.0), non-empty reasoning (cite that year's climate numbers), key_factors as objects (not strings). Include overall_key_factors (5-7).

Reasoning must use provided climate/rating evidence; no placeholder sentences. Do not claim measured acidity, pH, sugar/Brix, alcohol, tannin, anthocyanin, or phenolic values unless provided; discuss them only as inferred mechanisms/risks.

Return JSON only. Start with {{, end with }}.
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

CRITICAL: Your response MUST be in the exact JSON format specified below. Do not include any explanatory text, comments, or markdown formatting outside the JSON structure.

Your judgement must be in the format and criteria specified below:

REQUIRED JSON FORMAT:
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

CRITICAL - Response Format Requirements:
- You MUST return ONLY valid JSON
- Do NOT include any text before or after the JSON
- Do NOT wrap the JSON in markdown code blocks (```json or ```)
- Do NOT include explanatory text, comments, or additional descriptions
- Start your response directly with {{ and end with }}
- The entire response must be parseable as valid JSON

START YOUR RESPONSE WITH THE OPENING BRACE {{ AND PROVIDE ONLY THE JSON OBJECT:
"""
