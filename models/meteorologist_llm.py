"""
Single-shot LLM call for Meteorologist (avoids multi-turn context blow-up on small gateways).
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from utils.llm_backoff import chat_completions_create

from .client import get_model_config, llm_api_context_limit, llm_safe_completion_tokens
from .conversation import estimate_messages_tokens
from .json_parser import extract_json_from_text, parse_json_with_fallback
from .validation import (
    missing_reasoning_years,
    missing_variety_recommendation_2080,
    normalize_meteorologist_result,
    validate_meteorologist_result,
)

logger = logging.getLogger(__name__)

_METEOROLOGIST_SYSTEM = (
    "Wine/climate analyst. Reply with a single valid JSON object only (no markdown). "
    "Include predictions[] with a distinct non-empty reasoning string for EVERY forecast year "
    "(climate evidence → vine/ripening mechanism → rating/suitability impact). "
    "Also include proof.claims[], variety_recommendations_2080 (one red-wine variety item only; "
    "never recommend white/non-red grapes such as Chardonnay, Riesling, Chenin Blanc, or Sauvignon Blanc), "
    "overall_key_factors[]. predicted_rating is WineMag 0-100. "
    "Never use placeholder reasoning such as 'Projected rating for YEAR under SSP climate trajectory.'"
)

_REASONING_RETRY_SUFFIX = (
    "\n\nCRITICAL — per-year reasoning required: Your previous JSON omitted valid reasoning for "
    "forecast year(s) {years}. For EACH listed year, set reasoning to 2–4 sentences that cite that "
    "year's Future GS climate values (T, P, huss, rsds where relevant), a Pinot/viticulture mechanism, "
    "and the rating/suitability implication. Do not use placeholder text. key_factors (2–4 objects) "
    "per year are strongly recommended."
)

_VARIETY_REC_RETRY_SUFFIX = (
    "\n\nCRITICAL — variety_recommendations_2080 required: Include exactly one object (best "
    "alternative red variety for year 2080 in this province, not the current variety unless no "
    "alternative exists; never use white/non-red grapes such as Chardonnay, Riesling, Chenin Blanc, "
    "or Sauvignon Blanc). Example:\n"
    '"variety_recommendations_2080": [{{"variety": "Syrah", "suitability_score": 0.72, '
    '"rationale": "2–3 sentences citing 2080 climate vs variety traits."}}]'
)

# First-attempt caps; on truncation we use full llm_safe_completion_tokens instead.
_METEOROLOGIST_COMPLETION_CAPS = (16_384, 16_384, 16_384, 16_384)


def _shrink_prompt_to_context(prompt: str, context_limit: int) -> str:
    reserve = 128
    target_completion = 2048
    budget = max(400, context_limit - reserve - target_completion)
    max_chars = int(budget * 2.4)
    if len(prompt) <= max_chars:
        return prompt

    # Prefer trimming RAG block; keep History JSON + Future climate + Jones tail.
    if "RETRIEVED KNOWLEDGE" in prompt and "History JSON:" in prompt:
        head, rest = prompt.split("RETRIEVED KNOWLEDGE", 1)
        rag_block, tail = rest.split("History JSON:", 1)
        tail_budget = len(tail) + len("History JSON:")
        rag_budget = max(200, max_chars - len(head) - tail_budget - 40)
        if len(rag_block) > rag_budget:
            rag_block = rag_block[: max(rag_budget - 30, 100)].rstrip() + "\n...[RAG truncated]...\n\n"
        shrunk = f"{head}RETRIEVED KNOWLEDGE{rag_block}History JSON:{tail}"
        if len(shrunk) <= max_chars:
            logger.warning(
                "Shrinking Meteorologist prompt (RAG only) %s→%s chars",
                len(prompt),
                len(shrunk),
            )
            return shrunk

    logger.warning(
        "Shrinking Meteorologist prompt %s→%s chars (context_limit=%s)",
        len(prompt),
        max_chars,
        context_limit,
    )
    return prompt[: max_chars - 24].rstrip() + "\n...[prompt truncated]"


def _content_from_message(msg: Any) -> str:
    if msg is None:
        return ""
    content = getattr(msg, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and block.get("text"):
                    parts.append(str(block["text"]))
            else:
                t = getattr(block, "text", None)
                if t:
                    parts.append(str(t))
        if parts:
            return "\n".join(parts).strip()
    for attr in ("reasoning_content", "reasoning", "output_text", "text"):
        val = getattr(msg, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if hasattr(msg, "model_dump"):
        try:
            md = msg.model_dump()
            if isinstance(md, dict):
                for key in ("content", "reasoning_content", "text", "output_text"):
                    val = md.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        except Exception:
            pass
    return ""


def _extract_assistant_text(choice: Any, response: Any = None) -> str:
    if choice is None:
        return ""
    legacy = getattr(choice, "text", None)
    if isinstance(legacy, str) and legacy.strip():
        return legacy.strip()
    text = _content_from_message(getattr(choice, "message", None))
    if text:
        return text
    if response is not None and hasattr(response, "model_dump"):
        try:
            blob = json.dumps(response.model_dump(), ensure_ascii=False)
            if "predictions" in blob:
                extracted = extract_json_from_text(blob)
                if extracted:
                    return extracted
        except Exception:
            pass
    return ""


def _debug_choice_message(choice: Any) -> str:
    try:
        msg = getattr(choice, "message", None)
        if msg is not None and hasattr(msg, "model_dump"):
            return json.dumps(msg.model_dump(), ensure_ascii=False)[:800]
    except Exception as exc:
        return f"<dump failed: {exc}>"
    return repr(getattr(choice, "message", None))[:800]


def _stream_completion_text(client: Any, base_kwargs: Dict[str, Any]) -> str:
    """Some proxies only populate assistant text when streaming."""
    parts: list[str] = []
    stream = chat_completions_create(
        client,
        max_retries=12,
        base_delay_sec=5.0,
        **{**base_kwargs, "stream": True},
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta and getattr(delta, "content", None):
            parts.append(delta.content)
    return "".join(parts).strip()


def _chat_create(client: Any, base_kwargs: Dict[str, Any], *, use_json_object: bool) -> Any:
    kwargs = dict(base_kwargs)
    if use_json_object:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        return chat_completions_create(
            client,
            max_retries=12,
            base_delay_sec=5.0,
            **kwargs,
        )
    except TypeError:
        kwargs.pop("response_format", None)
        return chat_completions_create(
            client,
            max_retries=12,
            base_delay_sec=5.0,
            **kwargs,
        )


def _fetch_completion_text(
    client: Any,
    base_kwargs: Dict[str, Any],
    *,
    use_json_object: bool,
) -> tuple[str, Any | None, int]:
    """Returns (text, response_or_none, completion_tokens)."""
    response = _chat_create(client, base_kwargs, use_json_object=use_json_object)
    usage = getattr(response, "usage", None)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    if not response.choices:
        return "", response, completion_tokens
    choice = response.choices[0]
    text = _extract_assistant_text(choice, response)
    if text:
        return text, response, completion_tokens

    finish = getattr(choice, "finish_reason", None)
    cap = int(base_kwargs.get("max_tokens") or 0)
    if completion_tokens > 0 or finish == "length":
        logger.info(
            "Non-stream content empty (finish=%s, completion_tokens=%s); trying stream=True",
            finish,
            completion_tokens,
        )
        try:
            streamed = _stream_completion_text(client, base_kwargs)
            if streamed:
                return streamed, response, completion_tokens
        except Exception as exc:
            logger.warning("Streaming completion failed: %s", exc)

    return "", response, completion_tokens


def _parse_meteorologist_json(text: str) -> Optional[Dict]:
    if not text or not text.strip():
        return None
    blob = extract_json_from_text(text.strip())
    if not blob:
        return None
    return parse_json_with_fallback(blob)


def call_meteorologist_llm(
    client,
    prompt: str,
    expected_years: List[int],
    *,
    model_key: str | None = None,
    rating_min: float = 0.0,
    rating_max: float = 100.0,
    max_attempts: int = 4,
    country: str | None = None,
    province: str | None = None,
    variety: str | None = None,
) -> Optional[Dict]:
    """One-shot JSON prediction with proxy-safe completion limits."""
    model_config = get_model_config(model_key)
    model_name = model_config["model_name"]
    temperature = model_config["temperature"]

    from config import DEFAULT_API_TOTAL_CONTEXT_TOKENS

    context_limit = llm_api_context_limit(model_config) or DEFAULT_API_TOTAL_CONTEXT_TOKENS
    prompt = _shrink_prompt_to_context(prompt, context_limit)

    last_pt: int | None = None
    last_truncated = False
    use_json_object = False
    attempts = max(max_attempts, len(_METEOROLOGIST_COMPLETION_CAPS))
    reasoning_retry_suffix = ""
    variety_retry_suffix = ""

    for attempt in range(attempts):
        user_content = prompt + reasoning_retry_suffix + variety_retry_suffix
        messages = [
            {"role": "system", "content": _METEOROLOGIST_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        est_prompt = estimate_messages_tokens(messages)
        pt_for_cap = last_pt if last_pt is not None else est_prompt
        safe_cap = llm_safe_completion_tokens(model_config, pt_for_cap)
        if last_truncated:
            cap_target = safe_cap
        else:
            cap_target = _METEOROLOGIST_COMPLETION_CAPS[
                min(attempt, len(_METEOROLOGIST_COMPLETION_CAPS) - 1)
            ]
        completion_cap = min(
            cap_target,
            safe_cap,
            max(256, context_limit - pt_for_cap - 64),
        )
        logger.info(
            "Meteorologist LLM attempt %d/%d: est_prompt≈%s completion_cap=%s json_object=%s model=%s",
            attempt + 1,
            attempts,
            est_prompt,
            completion_cap,
            use_json_object,
            model_name,
        )

        base_kwargs = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": completion_cap,
            "timeout": 180.0,
        }
        try:
            text, response, completion_tokens = _fetch_completion_text(
                client, base_kwargs, use_json_object=use_json_object
            )
        except Exception as exc:
            if use_json_object and (
                "response_format" in str(exc).lower() or "json_object" in str(exc).lower()
            ):
                logger.warning("json_object not supported, retrying without it")
                use_json_object = False
                continue
            raise

        usage = getattr(response, "usage", None) if response else None
        if usage and getattr(usage, "prompt_tokens", None) is not None:
            last_pt = int(usage.prompt_tokens)
        logger.info(
            "API usage: prompt_tokens=%s completion_tokens=%s finish_cap=%s streamed_len=%s",
            getattr(usage, "prompt_tokens", None) if usage else last_pt,
            completion_tokens,
            completion_cap,
            len(text),
        )

        if not text:
            choice = response.choices[0] if response and response.choices else None
            finish = getattr(choice, "finish_reason", None) if choice else None
            logger.warning(
                "Empty assistant text (finish_reason=%s, completion_tokens=%s). message≈%s",
                finish,
                completion_tokens,
                _debug_choice_message(choice) if choice else "n/a",
            )
            use_json_object = False
            continue

        raw = _parse_meteorologist_json(text)
        if not raw:
            finish = None
            if response and response.choices:
                finish = getattr(response.choices[0], "finish_reason", None)
            last_truncated = finish == "length"
            logger.warning(
                "Could not parse JSON (len=%s, finish=%s). Snippet: %s",
                len(text),
                finish,
                text[:400],
            )
            use_json_object = False
            continue
        last_truncated = False

        raw = normalize_meteorologist_result(
            raw,
            expected_years,
            retrieval_ids=None,
            country=country,
            province=province,
            variety=variety,
            allow_catalog_fallback=False,
        )
        if not raw.get("predictions"):
            use_json_object = False
            continue

        missing_yrs = missing_reasoning_years(raw, expected_years)
        if missing_yrs:
            logger.warning(
                "Meteorologist missing per-year reasoning for %s (attempt %d/%d)",
                missing_yrs,
                attempt + 1,
                attempts,
            )
            reasoning_retry_suffix = _REASONING_RETRY_SUFFIX.format(
                years=", ".join(map(str, missing_yrs))
            )
            use_json_object = False
            continue

        if missing_variety_recommendation_2080(raw):
            logger.warning(
                "Meteorologist missing variety_recommendations_2080 (attempt %d/%d)",
                attempt + 1,
                attempts,
            )
            variety_retry_suffix = _VARIETY_REC_RETRY_SUFFIX
            use_json_object = False
            continue

        ok, errs = validate_meteorologist_result(raw, expected_years, retrieval_ids=None)
        if not ok:
            logger.warning("Meteorologist validation: %s", errs)
        return raw

    return None
