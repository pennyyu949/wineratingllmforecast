"""
Retries for OpenAI-compatible chat.completions on 429 / engine overload (e.g. Moonshot Kimi).
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _should_retry_http(exc: BaseException) -> bool:
    """True for rate limits and Moonshot-style overload."""
    try:
        from openai import APIStatusError, RateLimitError

        if isinstance(exc, RateLimitError):
            return True
        if isinstance(exc, APIStatusError):
            code = getattr(exc, "status_code", None)
            if code == 429:
                return True
    except ImportError:
        pass

    msg = str(exc).lower()
    if "429" in msg or "too many requests" in msg:
        return True
    if "overloaded" in msg or "engine_overloaded" in msg or "try again later" in msg:
        return True
    if "rate limit" in msg:
        return True
    return False


def _should_retry_transport(exc: BaseException) -> bool:
    """True for transient network / TLS issues (Moonshot often surfaces as 'Connection error')."""
    try:
        from openai import APIConnectionError, APITimeoutError

        if isinstance(exc, (APIConnectionError, APITimeoutError)):
            return True
    except ImportError:
        pass
    msg = str(exc).lower()
    if "connection error" in msg or "connection reset" in msg:
        return True
    if "remote end closed" in msg or "broken pipe" in msg:
        return True
    if "timeout" in msg or "timed out" in msg:
        return True
    if "ssl" in msg and ("error" in msg or "eof" in msg):
        return True
    if "eof occurred in violation of protocol" in msg:
        return True
    return False


def should_retry_llm_request(exc: BaseException) -> bool:
    return _should_retry_http(exc) or _should_retry_transport(exc)


def chat_completions_create(
    client: Any,
    *,
    max_retries: int = 12,
    base_delay_sec: float = 5.0,
    max_delay_sec: float = 180.0,
    **kwargs: Any,
) -> Any:
    """
    Call client.chat.completions.create(**kwargs) with exponential backoff on:
    429 / overload, connection errors, and timeouts.

    Moonshot often returns 429 with engine_overloaded_error; short SDK retries are not enough.
    """
    last: Optional[BaseException] = None
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            last = e
            if not should_retry_llm_request(e) or attempt >= max_retries - 1:
                raise
            delay = min(base_delay_sec * (2**attempt) + random.uniform(0, 3.0), max_delay_sec)
            logger.warning(
                "LLM HTTP retryable error (attempt %d/%d): %s — sleeping %.1fs",
                attempt + 1,
                max_retries,
                e,
                delay,
            )
            time.sleep(delay)
    assert last is not None
    raise last
