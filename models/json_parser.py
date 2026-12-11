"""
JSON extraction and parsing utilities for LLM responses.
"""
import json
import re
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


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
