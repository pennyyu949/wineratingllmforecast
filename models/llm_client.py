"""
LLM client for making predictions via API.
"""
import json
import re
import logging
import time
import os
from typing import Dict, List, Optional

from config import LLM_MODELS, DEFAULT_LLM_MODEL
from .prompts import build_final_prediction_request, build_variety_suitability_question

logger = logging.getLogger(__name__)

# Import OpenAI client and exceptions for better error handling
try:
    from openai import OpenAI, APIConnectionError, APITimeoutError, APIError, RateLimitError
    OPENAI_AVAILABLE = True
    OPENAI_EXCEPTIONS_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OPENAI_EXCEPTIONS_AVAILABLE = False
    OpenAI = None
    APIConnectionError = Exception
    APITimeoutError = Exception
    APIError = Exception
    RateLimitError = Exception
    logger.warning("OpenAI package not found. Please install it with: pip install openai")


def get_openai_client(base_url: Optional[str] = None, api_key: Optional[str] = None):
    """
    Get OpenAI-compatible API client.
    
    This function creates a client that works with OpenAI-compatible APIs,
    including OpenAI, DeepSeek, and other compatible services.
    
    Args:
        base_url: Base URL for the API. If None, uses environment variable OPENAI_BASE_URL
                  or default OpenAI endpoint.
        api_key: API key. If None, uses environment variable OPENAI_API_KEY.
    
    Returns:
        OpenAI client instance
    
    Raises:
        ImportError: If openai package is not installed
        ValueError: If API key is not provided and not in environment
    """
    if not OPENAI_AVAILABLE:
        raise ImportError(
            "OpenAI package is not installed. Please install it with: pip install openai"
        )
    
    # Get API key from parameter or environment
    if api_key is None:
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError(
                "API key not provided. Please set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
    
    # Get base URL from parameter or environment
    if base_url is None:
        base_url = os.getenv('OPENAI_BASE_URL')
        # If no base_url is set, use default OpenAI endpoint
        if not base_url:
            base_url = "https://api.openai.com/v1"
    
    # Create client
    client = OpenAI(
        api_key=api_key,
        base_url=base_url
    )
    
    logger.info(f"Initialized OpenAI-compatible client with base_url: {base_url}")
    
    return client


def extract_json_from_text(text: str) -> Optional[str]:
    """
    Extract JSON from text with multiple fallback strategies.
    
    Args:
        text: Text that may contain JSON
    
    Returns:
        Extracted JSON string, or None if not found
    """
    # Strategy 1: Look for ```json code blocks
    if "```json" in text:
        parts = text.split("```json")
        if len(parts) > 1:
            json_part = parts[1].split("```")[0].strip()
            if json_part:
                return json_part
    
    # Strategy 2: Look for ``` code blocks
    if "```" in text:
        parts = text.split("```")
        for i, part in enumerate(parts):
            if "{" in part and "predictions" in part:
                json_part = part.strip()
                if json_part:
                    return json_part
    
    # Strategy 3: Find JSON object using regex (more robust)
    # Match from first { to last } that contains "predictions"
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*"predictions"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    match = re.search(json_pattern, text, re.DOTALL)
    if match:
        return match.group()
    
    # Strategy 4: Find the largest JSON object starting with {
    brace_count = 0
    start_idx = text.find('{')
    if start_idx != -1:
        for i in range(start_idx, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    json_part = text[start_idx:i+1]
                    if "predictions" in json_part:
                        return json_part
    
    return None


def parse_json_with_fallback(json_text: str) -> Optional[Dict]:
    """
    Parse JSON with multiple fallback strategies for common errors.
    
    Args:
        json_text: JSON string to parse
    
    Returns:
        Parsed dictionary, or None if all strategies fail
    """
    # Strategy 1: Direct parse
    try:
        return json.loads(json_text)
    except json.JSONDecodeError as e:
        logger.debug(f"Direct JSON parse failed: {e}")
    
    # Strategy 2: Try to fix common issues
    try:
        # Remove trailing commas before }
        fixed_text = re.sub(r',\s*}', '}', json_text)
        fixed_text = re.sub(r',\s*]', ']', fixed_text)
        return json.loads(fixed_text)
    except json.JSONDecodeError as e:
        logger.debug(f"Fixed trailing comma parse failed: {e}")
    
    # Strategy 3: Try to extract just the predictions array
    try:
        predictions_match = re.search(r'"predictions"\s*:\s*\[(.*?)\]', json_text, re.DOTALL)
        if predictions_match:
            # Try to parse just the predictions part
            predictions_text = '{"predictions": [' + predictions_match.group(1) + ']}'
            return json.loads(predictions_text)
    except (json.JSONDecodeError, AttributeError) as e:
        logger.debug(f"Extract predictions parse failed: {e}")
    
    # Strategy 4: Try to find and parse individual prediction objects
    try:
        # Find all prediction objects
        pred_pattern = r'\{\s*"year"\s*:\s*\d+[^}]*\}'
        matches = re.findall(pred_pattern, json_text, re.DOTALL)
        if matches:
            predictions = []
            for match in matches:
                try:
                    pred = json.loads(match)
                    predictions.append(pred)
                except:
                    pass
            if predictions:
                return {"predictions": predictions}
    except Exception as e:
        logger.debug(f"Individual prediction parse failed: {e}")
    
    return None


def get_model_config(model_key: str = None) -> Dict:
    """
    Get model configuration by key.
    
    Args:
        model_key: Model key from LLM_MODELS. If None, uses DEFAULT_LLM_MODEL.
    
    Returns:
        Dictionary with model configuration
    """
    if model_key is None:
        model_key = DEFAULT_LLM_MODEL
    
    if model_key not in LLM_MODELS:
        logger.warning(f"Model '{model_key}' not found in config, using default '{DEFAULT_LLM_MODEL}'")
        model_key = DEFAULT_LLM_MODEL
    
    return LLM_MODELS[model_key]


def call_llm_for_prediction(client, initial_prompt: str, expected_years: List[int], 
                            max_turns: int = 5, max_retries: int = 3,
                            model_key: str = None, grape_variety: str = None,
                            region: str = None) -> Optional[Dict]:
    """
    Call LLM API with multi-turn conversation to get rating predictions for multiple years.
    
    Args:
        client: OpenAI client
        initial_prompt: Initial prompt with data
        expected_years: List of years that should be predicted
        max_turns: Maximum number of conversation turns
        max_retries: Maximum retries for final prediction validation
        model_key: Model key from LLM_MODELS config. If None, uses DEFAULT_LLM_MODEL.
        grape_variety: Grape variety name (for variety suitability question)
        region: Region name (for variety suitability question)
    
    Returns:
        Dictionary with predictions and optionally variety suitability assessment, or None if failed
    """
    # Get model configuration
    model_config = get_model_config(model_key)
    model_name = model_config['model_name']
    temperature = model_config['temperature']
    max_tokens = model_config['max_tokens']
    
    logger.info(f"Using LLM model: {model_name} (key: {model_key or DEFAULT_LLM_MODEL})")
    
    messages = [
        {"role": "system", "content": "You are an expert wine critic and climate scientist. You engage in thoughtful analysis and provide detailed predictions."},
        {"role": "user", "content": initial_prompt}
    ]
    
    logger.info("Starting multi-turn conversation with LLM...")
    
    # Multi-turn conversation
    for turn in range(max_turns):
        try:
            logger.debug(f"Turn {turn + 1}/{max_turns}: Sending message to LLM...")
            
            # Add retry logic for connection errors
            max_connection_retries = 3
            connection_retry_delay = 2  # seconds
            
            for conn_retry in range(max_connection_retries):
                try:
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=120.0  # 120 seconds timeout
                    )
                    break  # Success, exit retry loop
                except (APIConnectionError, APITimeoutError) as conn_error:
                    if conn_retry < max_connection_retries - 1:
                        wait_time = connection_retry_delay * (conn_retry + 1)
                        logger.warning(
                            f"Connection error in turn {turn + 1}, retry {conn_retry + 1}/{max_connection_retries}: {conn_error}. "
                            f"Retrying in {wait_time} seconds..."
                        )
                        time.sleep(wait_time)
                    else:
                        logger.error(
                            f"Connection error in turn {turn + 1} after {max_connection_retries} retries: {conn_error}"
                        )
                        raise
                except RateLimitError as rate_error:
                    wait_time = 60  # Wait 60 seconds for rate limit
                    logger.warning(
                        f"Rate limit error in turn {turn + 1}: {rate_error}. Waiting {wait_time} seconds..."
                    )
                    if conn_retry < max_connection_retries - 1:
                        time.sleep(wait_time)
                    else:
                        raise
                except APIError as api_error:
                    logger.error(f"API error in turn {turn + 1}: {api_error}")
                    raise
            
            assistant_message = response.choices[0].message.content.strip()
            messages.append({"role": "assistant", "content": assistant_message})
            
            # Log full response for debugging
            logger.info(f"Turn {turn + 1} - Full LLM Response:")
            logger.info(f"{'='*80}")
            logger.info(assistant_message)
            logger.info(f"{'='*80}")
            
            # Try to extract JSON from response
            result = None
            
            # Check if response contains JSON predictions
            if "predictions" in assistant_message.lower() or "predicted_rating" in assistant_message.lower():
                # Extract JSON using improved function
                json_text = extract_json_from_text(assistant_message)
                if json_text:
                    result = parse_json_with_fallback(json_text)
                    if result is None:
                        logger.debug(f"Failed to parse JSON from response (length: {len(json_text)})")
            
            # If we got valid predictions, validate them
            if result and 'predictions' in result and isinstance(result['predictions'], list):
                predicted_years = [p.get('year') for p in result['predictions']]
                missing_years = set(expected_years) - set(predicted_years)
                
                if not missing_years:
                    # Validate all ratings are valid and have reasoning
                    all_valid = True
                    invalid_predictions = []
                    for pred in result['predictions']:
                        year = pred.get('year', 'unknown')
                        if 'predicted_rating' not in pred:
                            logger.warning(f"Missing 'predicted_rating' field for year {year}")
                            invalid_predictions.append(f"year {year}: missing predicted_rating field")
                            all_valid = False
                        else:
                            try:
                                rating = float(pred['predicted_rating'])
                                if not (0.0 <= rating <= 5.0):
                                    logger.warning(f"Invalid rating {rating} for year {year} (must be between 0.0 and 5.0)")
                                    invalid_predictions.append(f"year {year}: rating {rating} out of range")
                                    all_valid = False
                            except (ValueError, TypeError) as e:
                                logger.warning(f"Invalid rating value for year {year}: {pred.get('predicted_rating')} ({e})")
                                invalid_predictions.append(f"year {year}: invalid rating value")
                                all_valid = False
                        
                        # Check if reasoning exists and is not empty
                        if 'reasoning' not in pred or not pred.get('reasoning', '').strip():
                            logger.warning(f"Missing or empty 'reasoning' field for year {year}")
                            invalid_predictions.append(f"year {year}: missing or empty reasoning field")
                            all_valid = False
                        
                        # Check if growth_suitability exists and is valid
                        if 'growth_suitability' not in pred:
                            logger.warning(f"Missing 'growth_suitability' field for year {year}")
                            invalid_predictions.append(f"year {year}: missing growth_suitability field")
                            all_valid = False
                        else:
                            try:
                                suitability = float(pred['growth_suitability'])
                                if not (0.0 <= suitability <= 1.0):
                                    logger.warning(f"Invalid growth_suitability {suitability} for year {year} (must be between 0.0 and 1.0)")
                                    invalid_predictions.append(f"year {year}: growth_suitability {suitability} out of range")
                                    all_valid = False
                            except (ValueError, TypeError) as e:
                                logger.warning(f"Invalid growth_suitability value for year {year}: {pred.get('growth_suitability')} ({e})")
                                invalid_predictions.append(f"year {year}: invalid growth_suitability value")
                                all_valid = False
                        
                        # Check if key_factors exists (optional but recommended)
                        if 'key_factors' not in pred:
                            logger.debug(f"Missing 'key_factors' field for year {year} (optional but recommended)")
                        elif not isinstance(pred['key_factors'], list):
                            logger.warning(f"Invalid 'key_factors' format for year {year} (should be a list)")
                            invalid_predictions.append(f"year {year}: invalid key_factors format")
                            all_valid = False
                    
                    # Check overall_key_factors format
                    if 'overall_key_factors' in result:
                        overall_factors = result['overall_key_factors']
                        if isinstance(overall_factors, list) and len(overall_factors) > 0:
                            # Check if factors are dictionaries with required fields
                            for i, factor in enumerate(overall_factors):
                                if not isinstance(factor, dict):
                                    logger.warning(f"overall_key_factors[{i}] is not a dictionary (got {type(factor).__name__})")
                                    invalid_predictions.append(f"overall_key_factors[{i}]: must be a dictionary with 'factor', 'importance', and 'description' fields")
                                    all_valid = False
                                elif not all(key in factor for key in ['factor', 'importance', 'description']):
                                    missing_keys = [key for key in ['factor', 'importance', 'description'] if key not in factor]
                                    logger.warning(f"overall_key_factors[{i}] missing required keys: {missing_keys}")
                                    invalid_predictions.append(f"overall_key_factors[{i}]: missing keys {missing_keys}")
                                    all_valid = False
                    
                    if all_valid:
                        logger.info(f"Successfully obtained predictions after {turn + 1} turns")
                        # Ask about variety suitability for the final year
                        if grape_variety and region:
                            final_year = max(expected_years)
                            logger.info(f"Asking about variety suitability for final year {final_year}...")
                            suitability_question = build_variety_suitability_question(
                                grape_variety=grape_variety,
                                final_year=final_year,
                                region=region
                            )
                            messages.append({"role": "user", "content": suitability_question})
                            
                            try:
                                suitability_response = client.chat.completions.create(
                                    model=model_name,
                                    messages=messages,
                                    temperature=temperature,
                                    max_tokens=max_tokens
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
                                    result['variety_suitability'] = suitability_json
                                    logger.info(f"Received variety suitability assessment for {final_year}")
                                else:
                                    logger.warning(f"Could not parse variety suitability response for {final_year}")
                            except Exception as e:
                                logger.warning(f"Error asking variety suitability question: {e}")
                        
                        return result
                    else:
                        # Ask LLM to fix invalid ratings with specific details
                        error_details = "; ".join(invalid_predictions)
                        # Check if growth_suitability is specifically missing
                        growth_suitability_missing = any("growth_suitability" in err.lower() for err in invalid_predictions)
                        if growth_suitability_missing:
                            messages.append({
                                "role": "user",
                                "content": f"CRITICAL ERROR: Some predictions are missing the REQUIRED 'growth_suitability' field. Issues found: {error_details}. \n\nYou MUST include 'growth_suitability' (a float between 0.0 and 1.0) in EVERY prediction. This field indicates how suitable the climate conditions are for the grape variety:\n- 1.0 = Optimal conditions\n- 0.5 = Moderate/acceptable conditions\n- 0.0 = Poor/unsuitable conditions\n\nPlease ensure ALL predictions have ALL required fields:\n1. 'predicted_rating': float between 0.0 and 5.0\n2. 'growth_suitability': float between 0.0 and 1.0 (REQUIRED - do not omit!)\n3. 'reasoning': string explanation\n4. 'key_factors': array with 3-5 factors\n5. 'confidence': float between 0.0 and 1.0\n\nAlso include 'overall_key_factors' at the root level. Provide the complete predictions again in valid JSON format."
                            })
                        else:
                            # Check if overall_key_factors format issue is mentioned
                            overall_factors_issue = any("overall_key_factors" in err.lower() for err in invalid_predictions)
                            if overall_factors_issue:
                                messages.append({
                                    "role": "user",
                                    "content": f"CRITICAL: The 'overall_key_factors' field has format issues: {error_details}. \n\nYou MUST provide 'overall_key_factors' as an array of DICTIONARY objects, not strings. Each dictionary must have:\n- 'factor': string (factor name)\n- 'importance': string ('high', 'medium', or 'low')\n- 'description': string (detailed explanation)\n\nExample:\n\"overall_key_factors\": [\n  {{\"factor\": \"Temperature\", \"importance\": \"high\", \"description\": \"Temperature is critical...\"}},\n  {{\"factor\": \"Precipitation\", \"importance\": \"medium\", \"description\": \"Precipitation affects...\"}}\n]\n\nPlease ensure ALL predictions have ALL required fields and fix the overall_key_factors format. Provide the complete predictions again in valid JSON format."
                                })
                            else:
                                messages.append({
                                    "role": "user",
                                    "content": f"Some predictions have issues: {error_details}. Please ensure all predictions have: 1) a 'predicted_rating' field with a value between 0.0 and 5.0, 2) a 'growth_suitability' field with a value between 0.0 and 1.0 (REQUIRED), 3) a 'reasoning' field with a brief explanation for each year, 4) a 'key_factors' field with top 3-5 factors for each year. Also include an 'overall_key_factors' field at the root level as an array of dictionary objects (each with 'factor', 'importance', 'description' fields). Provide the complete predictions again in JSON format."
                                })
                        continue
                else:
                    # Ask for missing years
                    missing_years_str = ', '.join(map(str, sorted(missing_years)))
                    messages.append({
                        "role": "user",
                        "content": f"Please provide predictions for the missing years: {missing_years_str}. Return the complete predictions in JSON format."
                    })
                    continue
            
            # If this is not the last turn, continue conversation
            if turn < max_turns - 1:
                # If we haven't gotten predictions yet, ask for them
                if turn == max_turns - 2:
                    # Last chance: explicitly request predictions
                    final_request = build_final_prediction_request(expected_years)
                    messages.append({"role": "user", "content": final_request})
                else:
                    # Encourage LLM to provide predictions
                    messages.append({
                        "role": "user",
                        "content": "Please provide your predictions in the JSON format specified. If you have any questions or need clarification, please ask now."
                    })
            else:
                # Last turn: explicitly request predictions
                final_request = build_final_prediction_request(expected_years)
                messages.append({"role": "user", "content": final_request})
                
        except (APIConnectionError, APITimeoutError) as conn_error:
            logger.error(f"Connection error in turn {turn + 1}: {conn_error}")
            logger.error(f"Error type: {type(conn_error).__name__}")
            logger.error(f"Error details: {str(conn_error)}")
            if turn < max_turns - 1:
                # Wait before retrying
                wait_time = 5
                logger.info(f"Waiting {wait_time} seconds before retrying turn {turn + 1}...")
                time.sleep(wait_time)
                messages.append({
                    "role": "user",
                    "content": "There was a connection error. Please provide your predictions in JSON format."
                })
                continue
            else:
                logger.error("Max turns reached, cannot retry connection error")
                break
        except RateLimitError as rate_error:
            logger.error(f"Rate limit error in turn {turn + 1}: {rate_error}")
            wait_time = 60
            logger.info(f"Waiting {wait_time} seconds for rate limit to reset...")
            if turn < max_turns - 1:
                time.sleep(wait_time)
                continue
            else:
                break
        except APIError as api_error:
            logger.error(f"API error in turn {turn + 1}: {api_error}")
            logger.error(f"Error type: {type(api_error).__name__}")
            logger.error(f"Error details: {str(api_error)}")
            if turn < max_turns - 1:
                messages.append({
                    "role": "user",
                    "content": "There was an API error. Please provide your predictions in JSON format."
                })
                continue
            else:
                break
        except Exception as e:
            logger.error(f"Unexpected error in turn {turn + 1}: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Error details: {str(e)}")
            if turn < max_turns - 1:
                messages.append({
                    "role": "user",
                    "content": "There was an error. Please provide your predictions in JSON format."
                })
                continue
            else:
                break
    
    # Final attempt: try to get predictions with retries
    logger.info("Attempting final prediction extraction...")
    for attempt in range(max_retries):
        try:
            # Add explicit request
            final_request = build_final_prediction_request(expected_years)
            messages.append({"role": "user", "content": final_request})
            
            # Add retry logic for connection errors in final attempt
            max_connection_retries = 3
            connection_retry_delay = 2
            
            for conn_retry in range(max_connection_retries):
                try:
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=120.0  # 120 seconds timeout
                    )
                    break  # Success, exit retry loop
                except (APIConnectionError, APITimeoutError) as conn_error:
                    if conn_retry < max_connection_retries - 1:
                        wait_time = connection_retry_delay * (conn_retry + 1)
                        logger.warning(
                            f"Connection error in final attempt {attempt + 1}, retry {conn_retry + 1}/{max_connection_retries}: {conn_error}. "
                            f"Retrying in {wait_time} seconds..."
                        )
                        time.sleep(wait_time)
                    else:
                        logger.error(
                            f"Connection error in final attempt {attempt + 1} after {max_connection_retries} retries: {conn_error}"
                        )
                        raise
                except RateLimitError as rate_error:
                    wait_time = 60
                    logger.warning(
                        f"Rate limit error in final attempt {attempt + 1}: {rate_error}. Waiting {wait_time} seconds..."
                    )
                    if conn_retry < max_connection_retries - 1:
                        time.sleep(wait_time)
                    else:
                        raise
                except APIError as api_error:
                    logger.error(f"API error in final attempt {attempt + 1}: {api_error}")
                    raise
            
            result_text = response.choices[0].message.content.strip()
            
            # Log full response for debugging
            logger.info(f"Final attempt {attempt + 1}/{max_retries} - Full LLM Response:")
            logger.info(f"{'='*80}")
            logger.info(result_text)
            logger.info(f"{'='*80}")
            
            # Extract and parse JSON with fallback strategies
            json_text = extract_json_from_text(result_text)
            if json_text:
                result = parse_json_with_fallback(json_text)
                if result is None:
                    # Log the error for debugging (show error location if possible)
                    error_msg = f"Final attempt {attempt + 1}/{max_retries}: Failed to parse JSON"
                    logger.warning(f"{error_msg} (length: {len(json_text)})")
                    # Try to show where the error might be
                    if len(json_text) > 1000:
                        logger.debug(f"JSON preview (first 500): {json_text[:500]}...")
                        logger.debug(f"JSON preview (last 500): ...{json_text[-500:]}")
                    raise json.JSONDecodeError(error_msg, json_text, 0)
            else:
                logger.warning(f"Final attempt {attempt + 1}/{max_retries}: No JSON found in response")
                logger.warning(f"Full response text (length: {len(result_text)}):")
                logger.warning(result_text)
                raise ValueError("No JSON found in response")
            
            if 'predictions' in result and isinstance(result['predictions'], list):
                predicted_years = [p.get('year') for p in result['predictions']]
                missing_years = set(expected_years) - set(predicted_years)
                if not missing_years:
                    all_valid = True
                    for pred in result['predictions']:
                        year = pred.get('year', 'unknown')
                        if 'predicted_rating' not in pred:
                            logger.warning(f"Final attempt: Missing 'predicted_rating' field for year {year}")
                            all_valid = False
                            break
                        try:
                            rating = float(pred['predicted_rating'])
                            if not (0.0 <= rating <= 5.0):
                                logger.warning(f"Final attempt: Invalid rating {rating} for year {year}")
                                all_valid = False
                                break
                        except (ValueError, TypeError) as e:
                            logger.warning(f"Final attempt: Invalid rating value for year {year}: {e}")
                            all_valid = False
                            break
                        
                        # Check growth_suitability
                        if 'growth_suitability' not in pred:
                            logger.warning(f"Final attempt: Missing 'growth_suitability' field for year {year}")
                            all_valid = False
                            break
                        try:
                            suitability = float(pred['growth_suitability'])
                            if not (0.0 <= suitability <= 1.0):
                                logger.warning(f"Final attempt: Invalid growth_suitability {suitability} for year {year}")
                                all_valid = False
                                break
                        except (ValueError, TypeError) as e:
                            logger.warning(f"Final attempt: Invalid growth_suitability value for year {year}: {e}")
                            all_valid = False
                            break
                    
                    # Check overall_key_factors format in final attempt
                    if all_valid and 'overall_key_factors' in result:
                        overall_factors = result['overall_key_factors']
                        if isinstance(overall_factors, list) and len(overall_factors) > 0:
                            for i, factor in enumerate(overall_factors):
                                if not isinstance(factor, dict):
                                    logger.warning(f"Final attempt: overall_key_factors[{i}] is not a dictionary (got {type(factor).__name__})")
                                    all_valid = False
                                    break
                                elif not all(key in factor for key in ['factor', 'importance', 'description']):
                                    missing_keys = [key for key in ['factor', 'importance', 'description'] if key not in factor]
                                    logger.warning(f"Final attempt: overall_key_factors[{i}] missing required keys: {missing_keys}")
                                    all_valid = False
                                    break
                    
                    if all_valid:
                        # Ask about variety suitability for the final year
                        if grape_variety and region:
                            final_year = max(expected_years)
                            logger.info(f"Final attempt: Asking about variety suitability for final year {final_year}...")
                            suitability_question = build_variety_suitability_question(
                                grape_variety=grape_variety,
                                final_year=final_year,
                                region=region
                            )
                            messages.append({"role": "user", "content": suitability_question})
                            
                            try:
                                suitability_response = client.chat.completions.create(
                                    model=model_name,
                                    messages=messages,
                                    temperature=temperature,
                                    max_tokens=max_tokens
                                )
                                suitability_text = suitability_response.choices[0].message.content.strip()
                                
                                # Log full response for debugging
                                logger.info(f"Final attempt: Variety suitability response:")
                                logger.info(f"{'='*80}")
                                logger.info(suitability_text)
                                logger.info(f"{'='*80}")
                                
                                # Try to extract JSON
                                if "```json" in suitability_text:
                                    suitability_text = suitability_text.split("```json")[1].split("```")[0].strip()
                                elif "```" in suitability_text:
                                    suitability_text = suitability_text.split("```")[1].split("```")[0].strip()
                                
                                try:
                                    suitability_json = json.loads(suitability_text)
                                    result['variety_suitability'] = suitability_json
                                    logger.info(f"Final attempt: Received variety suitability assessment for {final_year}")
                                except json.JSONDecodeError:
                                    logger.warning(f"Final attempt: Could not parse variety suitability response")
                            except Exception as e:
                                logger.warning(f"Final attempt: Error asking variety suitability question: {e}")
                        
                        return result
            
        except (APIConnectionError, APITimeoutError) as conn_error:
            logger.error(f"Final attempt {attempt + 1}/{max_retries} connection error: {conn_error}")
            logger.error(f"Error type: {type(conn_error).__name__}")
            logger.error(f"Error details: {str(conn_error)}")
            if attempt < max_retries - 1:
                wait_time = 5 * (attempt + 1)  # Exponential backoff
                logger.info(f"Waiting {wait_time} seconds before retrying...")
                time.sleep(wait_time)
                continue
        except RateLimitError as rate_error:
            logger.error(f"Final attempt {attempt + 1}/{max_retries} rate limit error: {rate_error}")
            wait_time = 60
            if attempt < max_retries - 1:
                logger.info(f"Waiting {wait_time} seconds for rate limit to reset...")
                time.sleep(wait_time)
                continue
        except APIError as api_error:
            logger.error(f"Final attempt {attempt + 1}/{max_retries} API error: {api_error}")
            logger.error(f"Error type: {type(api_error).__name__}")
            logger.error(f"Error details: {str(api_error)}")
            if attempt < max_retries - 1:
                continue
        except Exception as e:
            logger.error(f"Final attempt {attempt + 1}/{max_retries} unexpected error: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Error details: {str(e)}")
            if attempt < max_retries - 1:
                continue
    
    logger.error("Failed to get valid prediction from LLM after all turns and retries")
    return None
