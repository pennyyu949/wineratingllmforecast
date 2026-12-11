"""
Main prediction logic for LLM-based wine rating predictions.
"""
import json
import re
import logging
import time
from typing import Dict, List, Optional

from config import DEFAULT_LLM_MODEL
from utils.llm_backoff import chat_completions_create
from .client import (
    get_model_config,
    llm_max_input_tokens,
    llm_safe_completion_tokens,
    APIConnectionError,
    APITimeoutError,
    APIError,
    RateLimitError,
)
from .json_parser import extract_json_from_text, parse_json_with_fallback
from .validation import validate_predictions, validate_and_convert_overall_key_factors
from .prompts import build_final_prediction_request, build_variety_suitability_question
from .conversation import (
    estimate_messages_tokens, 
    check_and_summarize_if_needed, 
    handle_api_response
)
from .prediction_handler import process_turn_response, ask_variety_suitability

logger = logging.getLogger(__name__)


def call_llm_for_prediction(
    client,
    initial_prompt: str,
    expected_years: List[int],
    max_turns: int = 5,
    max_retries: int = 3,
    model_key: str = None,
    grape_variety: str = None,
    region: str = None,
    *,
    rating_min: float = 0.0,
    rating_max: float = 5.0,
    require_proof: bool = False,
) -> Optional[Dict]:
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
    max_context_tokens = llm_max_input_tokens(model_config)

    def _final_request() -> str:
        return build_final_prediction_request(
            expected_years,
            rating_min=rating_min,
            rating_max=rating_max,
            require_proof=require_proof,
        )

    messages = [
        {"role": "system", "content": "You are an expert wine critic and climate scientist. You engage in thoughtful analysis and provide detailed predictions."},
        {"role": "user", "content": initial_prompt}
    ]
    
    logger.debug(
        "Input token budget: %s (completion max_tokens=%s, model=%s)",
        max_context_tokens,
        max_tokens,
        model_name,
    )
    initial_estimated = estimate_messages_tokens(messages)
    
    # Iteratively truncate until we're within limits
    max_iterations = 5
    iteration = 0
    while initial_estimated > max_context_tokens and iteration < max_iterations:
        iteration += 1
        logger.warning(f"Initial prompt exceeds token limit: {initial_estimated} > {max_context_tokens}. "
                      f"Truncating initial prompt (iteration {iteration})...")
        
        # Calculate available tokens for the user message
        system_tokens = estimate_messages_tokens(messages[:1])  # System message only
        available_tokens = max_context_tokens - system_tokens - 20  # Reserve 20 tokens for safety
        
        # Convert tokens to characters (match conversation.estimate_tokens: 2.5 chars per token)
        max_chars = max(400, int(available_tokens * 2.5))
        
        if len(messages[-1]['content']) > max_chars:
            # Keep beginning and end, truncate middle
            keep_start = int(max_chars * 0.4)
            keep_end = int(max_chars * 0.3)
            if len(messages[-1]['content']) > keep_start + keep_end:
                messages[-1]['content'] = (
                    messages[-1]['content'][:keep_start] + 
                    "\n\n[... content truncated due to token limit ...]\n\n" + 
                    messages[-1]['content'][-keep_end:]
                )
            else:
                messages[-1]['content'] = messages[-1]['content'][:max_chars] + "\n\n[Prompt truncated - provide predictions based on available info]"
            initial_estimated = estimate_messages_tokens(messages)
        else:
            # Already short enough, but still over limit - this shouldn't happen
            logger.error(f"Prompt content is {len(messages[-1]['content'])} chars but still exceeds limit. "
                        f"This indicates token estimation may be inaccurate.")
            break
    
    # Final check: if still exceeds, apply more aggressive truncation
    if initial_estimated > max_context_tokens:
        logger.error(f"CRITICAL: Initial prompt still exceeds limit after {iteration} truncations: "
                    f"{initial_estimated} > {max_context_tokens}. Applying emergency truncation...")
        # Emergency truncation: keep only essential parts (instructions and target years)
        system_tokens = estimate_messages_tokens(messages[:1])
        emergency_available = max_context_tokens - system_tokens - 30  # Extra safety margin
        emergency_max_chars = max(200, int(emergency_available * 2.0))  # Use 2.0 chars/token (very conservative)
        
        content = messages[-1]['content']
        if len(content) > emergency_max_chars:
            # Try to keep instructions section (usually at the end)
            keep_end = int(emergency_max_chars * 0.5)  # Keep 50% at end (instructions)
            keep_start = int(emergency_max_chars * 0.3)  # Keep 30% at start (task info)
            if len(content) > keep_start + keep_end:
                messages[-1]['content'] = (
                    content[:keep_start] + 
                    "\n\n[... severely truncated - essential info only ...]\n\n" + 
                    content[-keep_end:]
                )
            else:
                messages[-1]['content'] = content[:emergency_max_chars] + "\n\n[Severely truncated - minimal info]"
            initial_estimated = estimate_messages_tokens(messages)
            logger.warning(f"Emergency truncation applied. Final estimated tokens: {initial_estimated}")
    
    # Multi-turn conversation
    for turn in range(max_turns):
        try:
            logger.debug(f"Turn {turn + 1}/{max_turns}: Sending message to LLM...")
            
            if turn == 0:
                if estimate_messages_tokens(messages) > max_context_tokens:
                    logger.warning(f"First turn: messages still exceed limit. Applying additional compression...")
                    messages = check_and_summarize_if_needed(
                        client,
                        messages,
                        model_name,
                        temperature,
                        max_tokens,
                        max_context_tokens=max_context_tokens,
                    )
            else:
                messages = check_and_summarize_if_needed(
                    client,
                    messages,
                    model_name,
                    temperature,
                    max_tokens,
                    max_context_tokens=max_context_tokens,
                )
            
            estimated_tokens = estimate_messages_tokens(messages)
            
            max_safe_prompt_tokens = max_context_tokens

            if estimated_tokens > max_safe_prompt_tokens:
                logger.warning(f"Messages ({estimated_tokens} tokens) exceed safe limit ({max_safe_prompt_tokens} tokens). Truncating last message...")
                # Only truncate the last message to preserve context
                if len(messages) > 0:
                    last_msg = messages[-1]
                    if 'content' in last_msg:
                        available_tokens = max_safe_prompt_tokens - estimate_messages_tokens(messages[:-1]) - 20  # Reserve 20 tokens for safety
                        max_chars = max(300, int(available_tokens * 3)) 
                        if len(last_msg['content']) > max_chars:
                            if len(last_msg['content']) > max_chars * 1.5:
                                keep_end = int(max_chars * 0.3)
                                last_msg['content'] = last_msg['content'][:max_chars - keep_end] + "\n\n[... content truncated ...]\n\n" + last_msg['content'][-keep_end:]
                            else:
                                last_msg['content'] = last_msg['content'][:max_chars] + "... [truncated due to token limit]"
                            estimated_tokens = estimate_messages_tokens(messages)
                            
                            # Only apply emergency compression if still significantly exceeds (more than 5%)
                            if estimated_tokens > max_safe_prompt_tokens * 1.05:
                                logger.warning(f"Still exceeds limit after truncation ({estimated_tokens} > {max_safe_prompt_tokens}). Applying emergency compression...")
                                # Keep system message and last user message only
                                if len(messages) > 1:
                                    system_msg = messages[0] if messages[0].get('role') == 'system' else None
                                    last_user_msg = messages[-1]
                                    emergency_messages = [system_msg] if system_msg else []
                                    system_tokens = estimate_messages_tokens([system_msg]) if system_msg else 0
                                    emergency_available = max_safe_prompt_tokens - system_tokens - 30
                                    emergency_max_chars = max(200, int(emergency_available * 2.5))  # Use 2.5 chars/token to preserve more content
                                    if 'content' in last_user_msg and len(last_user_msg['content']) > emergency_max_chars:
                                        # Preserve end of message if possible
                                        keep_end = int(emergency_max_chars * 0.2)
                                        last_user_msg['content'] = last_user_msg['content'][:emergency_max_chars - keep_end] + "\n[... truncated ...]\n" + last_user_msg['content'][-keep_end:]
                                    emergency_messages.append(last_user_msg)
                                    messages = emergency_messages
                                    estimated_tokens = estimate_messages_tokens(messages)
                            
                            if estimated_tokens > max_safe_prompt_tokens:
                                logger.warning(f"Final tokens ({estimated_tokens}) still exceed limit ({max_safe_prompt_tokens})")
            
            completion_cap = llm_safe_completion_tokens(
                model_config, estimate_messages_tokens(messages)
            )
            response = chat_completions_create(
                client,
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=completion_cap,
                timeout=120.0,
                max_retries=10,
                base_delay_sec=5.0,
            )

            assistant_message = handle_api_response(response, turn, max_turns, messages)
            if assistant_message is None:
                if turn < max_turns - 1:
                    continue
                else:
                    break
            
            messages.append({"role": "assistant", "content": assistant_message})
            
            result = None
            if "predictions" in assistant_message.lower() or "predicted_rating" in assistant_message.lower():
                json_text = extract_json_from_text(assistant_message)
                if json_text:
                    result = parse_json_with_fallback(json_text)
            
            validated_result = process_turn_response(
                assistant_message,
                result,
                expected_years,
                messages,
                rating_min=rating_min,
                rating_max=rating_max,
            )
            
            if validated_result is not None:
                if grape_variety and region:
                    final_year = max(expected_years)
                    suitability = ask_variety_suitability(
                        client, messages, model_name, temperature, max_tokens,
                        grape_variety, region, final_year, turn
                    )
                    if suitability:
                        validated_result['variety_suitability'] = suitability
                
                return validated_result
            
            if turn < max_turns - 1:
                if turn == max_turns - 2:
                    messages.append({"role": "user", "content": _final_request()})
                else:
                    messages.append({
                        "role": "user",
                        "content": "CRITICAL: Please provide your predictions in the JSON format specified. Your response MUST be valid JSON only - start with { and end with }. Do NOT include any explanatory text, markdown code blocks, or comments. If you have any questions or need clarification, please ask now."
                    })
            else:
                messages.append({"role": "user", "content": _final_request()})
                
        except (APIConnectionError, APITimeoutError) as conn_error:
            logger.error(f"Connection error in turn {turn + 1}: {conn_error}")
            if turn < max_turns - 1:
                logger.info(f"Waiting 5 seconds before retrying turn {turn + 1}...")
                time.sleep(5)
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
            if turn < max_turns - 1:
                logger.info(f"Waiting 60 seconds for rate limit to reset...")
                time.sleep(60)
                continue
            else:
                break
        except APIError as api_error:
            logger.error(f"API error in turn {turn + 1}: {api_error}")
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
            if turn < max_turns - 1:
                messages.append({
                    "role": "user",
                    "content": "There was an error. Please provide your predictions in JSON format."
                })
                continue
            else:
                break
    
    for attempt in range(max_retries):
        try:
            messages.append({"role": "user", "content": _final_request()})

            messages = check_and_summarize_if_needed(
                client,
                messages,
                model_name,
                temperature,
                max_tokens,
                max_context_tokens=max_context_tokens,
            )
            
            estimated_tokens = estimate_messages_tokens(messages)
            max_safe_prompt_tokens = max_context_tokens

            if estimated_tokens > max_safe_prompt_tokens:
                logger.warning(f"Messages ({estimated_tokens} tokens) exceed safe limit ({max_safe_prompt_tokens} tokens). Truncating last message...")
                # Only truncate the last message to preserve context
                if len(messages) > 0:
                    last_msg = messages[-1]
                    if 'content' in last_msg:
                        available_tokens = max_safe_prompt_tokens - estimate_messages_tokens(messages[:-1]) - 20  # Reserve 20 tokens for safety
                        max_chars = max(300, int(available_tokens * 3))  
                        if len(last_msg['content']) > max_chars:
                            if len(last_msg['content']) > max_chars * 1.5:
                                keep_end = int(max_chars * 0.3)
                                last_msg['content'] = last_msg['content'][:max_chars - keep_end] + "\n\n[... content truncated ...]\n\n" + last_msg['content'][-keep_end:]
                            else:
                                last_msg['content'] = last_msg['content'][:max_chars] + "... [truncated due to token limit]"
                            estimated_tokens = estimate_messages_tokens(messages)
                            
                            # Only apply emergency compression if still significantly exceeds (more than 5%)
                            if estimated_tokens > max_safe_prompt_tokens * 1.05:
                                logger.warning(f"Still exceeds limit after truncation ({estimated_tokens} > {max_safe_prompt_tokens}). Applying emergency compression...")
                                # Keep system message and last user message only
                                if len(messages) > 1:
                                    system_msg = messages[0] if messages[0].get('role') == 'system' else None
                                    last_user_msg = messages[-1]
                                    emergency_messages = [system_msg] if system_msg else []
                                    system_tokens = estimate_messages_tokens([system_msg]) if system_msg else 0
                                    emergency_available = max_safe_prompt_tokens - system_tokens - 30
                                    emergency_max_chars = max(200, int(emergency_available * 2.5))  # Use 2.5 chars/token to preserve more content
                                    if 'content' in last_user_msg and len(last_user_msg['content']) > emergency_max_chars:
                                        # Preserve end of message if possible
                                        keep_end = int(emergency_max_chars * 0.2)
                                        last_user_msg['content'] = last_user_msg['content'][:emergency_max_chars - keep_end] + "\n[... truncated ...]\n" + last_user_msg['content'][-keep_end:]
                                    emergency_messages.append(last_user_msg)
                                    messages = emergency_messages
                                    estimated_tokens = estimate_messages_tokens(messages)
                            
                            if estimated_tokens > max_safe_prompt_tokens:
                                logger.warning(f"Final tokens ({estimated_tokens}) still exceed limit ({max_safe_prompt_tokens})")
            
            for conn_retry in range(3):
                try:
                    completion_cap = llm_safe_completion_tokens(
                        model_config, estimate_messages_tokens(messages)
                    )
                    response = chat_completions_create(
                        client,
                        model=model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=completion_cap,
                        timeout=120.0,
                        max_retries=10,
                        base_delay_sec=5.0,
                    )
                    break  
                except (APIConnectionError, APITimeoutError) as conn_error:
                    if conn_retry < 2:
                        wait_time = 2 * (conn_retry + 1)
                        logger.warning(f"Connection error in final attempt {attempt + 1}, retry {conn_retry + 1}/3: {conn_error}. Retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                    else:
                        logger.error(f"Connection error in final attempt {attempt + 1} after 3 retries: {conn_error}")
                        raise
                except RateLimitError as rate_error:
                    logger.warning(f"Rate limit error in final attempt {attempt + 1}: {rate_error}. Waiting 60 seconds...")
                    if conn_retry < 2:
                        time.sleep(60)
                    else:
                        raise
                except APIError as api_error:
                    logger.error(f"API error in final attempt {attempt + 1}: {api_error}")
                    raise
            
            # Check if response is valid
            if not response or not response.choices or len(response.choices) == 0:
                logger.error(f"Final attempt {attempt + 1}/{max_retries}: Empty or invalid response from API")
                if attempt < max_retries - 1:
                    messages.append({
                        "role": "user",
                        "content": "ERROR: The system received an empty response. Please provide your predictions in the exact JSON format specified. Start your response directly with { and provide only valid JSON."
                    })
                    continue
                raise ValueError("Empty or invalid response from API")
            
            result_text = response.choices[0].message.content
            if result_text is None:
                logger.error(f"Final attempt {attempt + 1}/{max_retries}: Response content is None")
                if attempt < max_retries - 1:
                    messages.append({
                        "role": "user",
                        "content": "ERROR: The system received an empty response. Please provide your predictions in the exact JSON format specified. Start your response directly with { and provide only valid JSON."
                    })
                    continue
                raise ValueError("Response content is None")
            
            result_text = result_text.strip()
            
            # Check if response is empty
            if not result_text or len(result_text) == 0:
                logger.error(f"Final attempt {attempt + 1}/{max_retries}: Response is empty (length: 0)")
                if attempt < max_retries - 1:
                    messages.append({
                        "role": "user",
                        "content": "CRITICAL ERROR: Your response was empty. The system requires a valid JSON response with predictions. Please provide your predictions in the exact JSON format specified earlier. Start your response directly with { and provide only valid JSON - no empty responses."
                    })
                    continue
                raise ValueError("Response is empty")
            
            json_text = extract_json_from_text(result_text)
            if json_text:
                result = parse_json_with_fallback(json_text)
                if result is None:
                    logger.warning(f"Final attempt {attempt + 1}/{max_retries}: Failed to parse JSON (length: {len(json_text)})")
                    raise json.JSONDecodeError(f"Failed to parse JSON", json_text, 0)
            else:
                logger.warning(f"Final attempt {attempt + 1}/{max_retries}: No JSON found in response")
                
                if result_text:
                    for match in re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', result_text, re.DOTALL):
                        if "predictions" in match.lower() or "predicted_rating" in match.lower():
                            try:
                                candidate_result = json.loads(match)
                                if 'predictions' in candidate_result:
                                    result = candidate_result
                                    json_text = match
                                    break
                            except:
                                continue
                
                if not json_text or not result:
                    if attempt < max_retries - 1:
                        messages.append({
                            "role": "user",
                            "content": "CRITICAL ERROR: Your response was not valid JSON. Return ONLY valid JSON starting with { and ending with }. No text, no markdown blocks."
                        })
                        continue
                    raise ValueError("No JSON found in response")
            
            if 'predictions' in result and isinstance(result['predictions'], list):
                all_valid, invalid_predictions = validate_predictions(
                    result, expected_years, rating_min=rating_min, rating_max=rating_max
                )
                
                if all_valid:
                    factors_valid, factors_errors = validate_and_convert_overall_key_factors(result)
                    if not factors_valid:
                        invalid_predictions.extend(factors_errors)
                        all_valid = False
                
                if all_valid:
                    if grape_variety and region:
                        messages.append({"role": "user", "content": build_variety_suitability_question(
                            grape_variety=grape_variety,
                            final_year=max(expected_years),
                            region=region
                        )})
                        try:
                            suitability_text = chat_completions_create(
                                client,
                                model=model_name,
                                messages=messages,
                                temperature=temperature,
                                max_tokens=max_tokens,
                                max_retries=10,
                                base_delay_sec=5.0,
                            ).choices[0].message.content.strip()
                            if "```json" in suitability_text:
                                suitability_text = suitability_text.split("```json")[1].split("```")[0].strip()
                            elif "```" in suitability_text:
                                suitability_text = suitability_text.split("```")[1].split("```")[0].strip()
                            result['variety_suitability'] = json.loads(suitability_text)
                        except (json.JSONDecodeError, Exception) as e:
                            logger.warning(f"Error getting variety suitability: {e}")
                    
                    return result
            
        except (APIConnectionError, APITimeoutError) as conn_error:
            logger.error(f"Final attempt {attempt + 1}/{max_retries} connection error: {conn_error}")
            if attempt < max_retries - 1:
                wait_time = 5 * (attempt + 1)
                logger.info(f"Waiting {wait_time} seconds before retrying...")
                time.sleep(wait_time)
                continue
        except RateLimitError as rate_error:
            logger.error(f"Final attempt {attempt + 1}/{max_retries} rate limit error: {rate_error}")
            if attempt < max_retries - 1:
                logger.info(f"Waiting 60 seconds for rate limit to reset...")
                time.sleep(60)
                continue
        except APIError as api_error:
            logger.error(f"Final attempt {attempt + 1}/{max_retries} API error: {api_error}")
            if attempt < max_retries - 1:
                continue
        except Exception as e:
            logger.error(f"Final attempt {attempt + 1}/{max_retries} unexpected error: {e}")
            if attempt < max_retries - 1:
                continue
    
    logger.error("Failed to get valid prediction from LLM after all turns and retries")
    return None
