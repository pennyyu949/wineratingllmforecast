"""
OpenAI-compatible client initialization and model configuration.
"""
import os
import logging
from typing import Dict, Optional

from config import LLM_MODELS, DEFAULT_LLM_MODEL

try:
    from wineclimate.env import load_dotenv_if_present

    load_dotenv_if_present()
except ImportError:
    pass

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


def llm_max_input_tokens(model_config: Dict) -> int:
    """
    Max estimated tokens for chat *input* (system + user messages).

    Legacy: ``max_tokens * input_context_ratio`` (treated max_tokens as total budget).
    Modern: ``max_prompt_tokens`` or ``context_window_tokens - max_tokens - margin``.
    """
    if "max_prompt_tokens" in model_config:
        return int(model_config["max_prompt_tokens"])
    completion = int(model_config.get("max_tokens", 3000))
    window = model_config.get("context_window_tokens")
    if window:
        margin = int(model_config.get("context_safety_margin", 2000))
        return max(int(window) - completion - margin, int(completion * 0.55))
    ratio = float(model_config.get("input_context_ratio", 0.55))
    return int(completion * ratio)


def llm_api_context_limit(model_config: Dict) -> int | None:
    """Hard total context for the API gateway (prompt + completion). Env ``LLM_API_CONTEXT_TOKENS`` overrides."""
    env = os.environ.get("LLM_API_CONTEXT_TOKENS", "").strip()
    if env.isdigit():
        return int(env)
    if model_config.get("api_total_context_tokens") is not None:
        return int(model_config["api_total_context_tokens"])
    return int(model_config["context_window_tokens"]) if model_config.get("context_window_tokens") else None


def llm_safe_completion_tokens(model_config: Dict, prompt_tokens: int) -> int:
    """Cap completion ``max_tokens`` so prompt + completion fits the gateway context."""
    configured = int(model_config.get("max_tokens", 3000))
    total = llm_api_context_limit(model_config)
    if not total:
        return configured
    margin = int(model_config.get("context_safety_margin", 128))
    room = int(total) - int(prompt_tokens) - margin
    if room < 128:
        logger.warning(
            "Prompt uses %s/%s context tokens (margin %s); capping completion to 128",
            prompt_tokens,
            total,
            margin,
        )
        room = 128
    return max(128, min(configured, room))
