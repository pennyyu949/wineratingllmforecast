"""
Prediction response processing: validation, error handling, and variety suitability queries.
"""
import json
import re
import logging
from typing import Dict, List, Optional

from utils.llm_backoff import chat_completions_create
from .json_parser import extract_json_from_text, parse_json_with_fallback
from .validation import validate_predictions, validate_and_convert_overall_key_factors
from .prompts import build_variety_suitability_question

logger = logging.getLogger(__name__)


def ask_variety_suitability(client, messages: List[Dict], model_name: str, temperature: float,
                           max_tokens: int, grape_variety: str, region: str, 
                           final_year: int, turn: int) -> Optional[Dict]:
    """
    Ask LLM about variety suitability for the final year.
    
    Args:
        client: OpenAI client
        messages: Conversation messages
        model_name: Model name
        temperature: Temperature setting
        max_tokens: Max tokens setting
        grape_variety: Grape variety name
        region: Region name
        final_year: Final target year
        turn: Current turn number
    
    Returns:
        Variety suitability dictionary, or None if failed
    """
    logger.info(f"Asking about variety suitability for final year {final_year}...")
    suitability_question = build_variety_suitability_question(
        grape_variety=grape_variety,
        final_year=final_year,
        region=region
    )
    messages.append({"role": "user", "content": suitability_question})
    
    try:
        suitability_response = chat_completions_create(
            client,
            model=model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=10,
            base_delay_sec=5.0,
        )
        suitability_text = suitability_response.choices[0].message.content.strip()
        
        # Log full response for debugging
        logger.info(f"Variety suitability response (turn {turn + 1}):")
        logger.info(f"{'='*80}")
        logger.info(suitability_text)
        logger.info(f"{'='*80}")
        
        # Try to extract JSON from response
        suitability_json = None
        if "```json" in suitability_text:
            suitability_text = suitability_text.split("```json")[1].split("```")[0].strip()
        elif "```" in suitability_text:
            suitability_text = suitability_text.split("```")[1].split("```")[0].strip()
        
        try:
            suitability_json = json.loads(suitability_text)
        except json.JSONDecodeError:
            # Try to find JSON object
            json_match = re.search(r'\{[^{}]*"is_suitable"[^{}]*\}', suitability_text, re.DOTALL)
            if json_match:
                try:
                    suitability_json = json.loads(json_match.group())
                except:
                    pass
        
        if suitability_json:
            logger.info(f"Received variety suitability assessment for {final_year}")
            return suitability_json
        else:
            logger.warning(f"Could not parse variety suitability response for {final_year}")
            return None
    except Exception as e:
        logger.warning(f"Error asking variety suitability question: {e}")
        return None


def process_turn_response(
    assistant_message: str,
    result: Optional[Dict],
    expected_years: List[int],
    messages: List[Dict],
    *,
    rating_min: float = 0.0,
    rating_max: float = 5.0,
) -> Optional[Dict]:
    """
    Process response from a conversation turn.
    
    Args:
        assistant_message: Assistant's message content
        result: Parsed result from previous attempt
        expected_years: List of expected years
        messages: Conversation messages list
    
    Returns:
        Validated result dictionary, or None if invalid
    """
    # Try to extract JSON from response
    if result is None:
        # Check if response contains JSON predictions
        if "predictions" in assistant_message.lower() or "predicted_rating" in assistant_message.lower():
            json_text = extract_json_from_text(assistant_message)
            if json_text:
                result = parse_json_with_fallback(json_text)
    
    # If we got valid predictions, validate them
    if result and 'predictions' in result and isinstance(result['predictions'], list):
        all_valid, invalid_predictions = validate_predictions(
            result, expected_years, rating_min=rating_min, rating_max=rating_max
        )
        
        if all_valid:
            # Validate overall_key_factors
            factors_valid, factors_errors = validate_and_convert_overall_key_factors(result)
            if not factors_valid:
                invalid_predictions.extend(factors_errors)
                all_valid = False
        
        if all_valid:
            return result
        else:
            # Ask LLM to fix invalid predictions
            error_details = "; ".join(invalid_predictions)
            growth_suitability_missing = any("growth_suitability" in err.lower() for err in invalid_predictions)
            
            if growth_suitability_missing:
                messages.append({
                    "role": "user",
                    "content": f"CRITICAL ERROR: Some predictions are missing the REQUIRED 'growth_suitability' field. Issues found: {error_details}. \n\nYou MUST include 'growth_suitability' (a float between 0.0 and 1.0) in EVERY prediction. This field indicates how suitable the climate conditions are for the grape variety:\n- 1.0 = Optimal conditions\n- 0.5 = Moderate/acceptable conditions\n- 0.0 = Poor/unsuitable conditions\n\nPlease ensure ALL predictions have ALL required fields:\n1. 'predicted_rating': float between {rating_min} and {rating_max}\n2. 'growth_suitability': float between 0.0 and 1.0 (REQUIRED - do not omit!)\n3. 'reasoning': string explanation\n4. 'key_factors': array of objects with factor/impact/description (not plain strings)\n5. 'confidence': float between 0.0 and 1.0\n\nAlso include 'overall_key_factors' at the root level. Provide the complete predictions again in valid JSON format."
                })
            else:
                overall_factors_issue = any("overall_key_factors" in err.lower() for err in invalid_predictions)
                if overall_factors_issue:
                    messages.append({
                        "role": "user",
                        "content": f"CRITICAL: The 'overall_key_factors' field has format issues: {error_details}. \n\nYou MUST provide 'overall_key_factors' as an array of DICTIONARY objects, not strings. Each dictionary must have:\n- 'factor': string (factor name)\n- 'importance': string ('high', 'medium', or 'low')\n- 'description': string (detailed explanation)\n\nExample:\n\"overall_key_factors\": [\n  {{\"factor\": \"Temperature\", \"importance\": \"high\", \"description\": \"Temperature is critical...\"}},\n  {{\"factor\": \"Precipitation\", \"importance\": \"medium\", \"description\": \"Precipitation affects...\"}}\n]\n\nPlease ensure ALL predictions have ALL required fields and fix the overall_key_factors format. Provide the complete predictions again in valid JSON format."
                    })
                else:
                    messages.append({
                        "role": "user",
                        "content": f"Some predictions have issues: {error_details}. Please ensure all predictions have: 1) a 'predicted_rating' field with a value between {rating_min} and {rating_max}, 2) a 'growth_suitability' field with a value between 0.0 and 1.0 (REQUIRED), 3) a 'reasoning' field with a brief explanation for each year, 4) a 'key_factors' field with top 3-5 factor objects (not strings). Also include an 'overall_key_factors' field at the root level as an array of dictionary objects (each with 'factor', 'importance', 'description' fields). Provide the complete predictions again in JSON format."
                    })
            return None
    else:
        # No valid predictions found - ask for all years
        if result and 'predictions' in result and isinstance(result['predictions'], list):
            predicted_years = [p.get('year') for p in result['predictions']]
            missing_years = set(expected_years) - set(predicted_years)
            if missing_years:
                missing_years_str = ', '.join(map(str, sorted(missing_years)))
                messages.append({
                    "role": "user",
                    "content": f"CRITICAL: Please provide predictions for the missing years: {missing_years_str}. \n\nYour response MUST be valid JSON only - start with {{ and end with }}. Do NOT include any text, markdown code blocks, or comments outside the JSON structure. Return the complete predictions in the exact JSON format specified earlier."
                })
                return None
        
        # No predictions found at all - ask for all years
        messages.append({
            "role": "user",
            "content": f"CRITICAL: No valid predictions were found in your response. Please provide predictions for ALL target years: {', '.join(map(str, sorted(expected_years)))}. \n\nYour response MUST be valid JSON only - start with {{ and end with }}. Do NOT include any text, markdown code blocks, or comments outside the JSON structure. Return the complete predictions in the exact JSON format specified earlier."
        })
        return None
