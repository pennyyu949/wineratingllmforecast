"""
LLM-assisted WGS84 coordinates for wine estates (batch geo cache refresh).

Uses OpenAI-compatible client from models.client. Output is validated against
approximate country bounding boxes when country is known.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Loose WGS84 boxes (lat_min, lat_max, lon_min, lon_max) for sanity checks
COUNTRY_BBOX: Dict[str, Tuple[float, float, float, float]] = {
    "France": (41.0, 51.5, -5.5, 10.0),
    "Spain": (35.5, 44.5, -10.0, 5.0),
    "United States": (24.0, 50.0, -125.0, -65.0),
    "Italy": (35.5, 47.5, 6.5, 19.0),
    "Australia": (-44.0, -10.0, 112.0, 154.0),
    "Germany": (47.0, 55.5, 5.5, 15.5),
    "South Africa": (-35.5, -22.0, 16.0, 33.0),
    "Chile": (-56.0, -17.0, -76.0, -66.0),
    # WineMag dashboard countries (lat_min, lat_max, lon_min, lon_max)
    "Argentina": (-55.5, -21.5, -73.5, -53.5),
    "Austria": (46.3, 49.1, 9.4, 17.2),
    "Portugal": (36.8, 42.2, -9.6, -6.0),
    "New Zealand": (-47.5, -34.0, 166.0, 179.0),
    "Greece": (34.5, 41.8, 19.0, 29.5),
    "Hungary": (45.7, 48.6, 16.0, 22.9),
    "Romania": (43.6, 48.3, 20.2, 29.7),
    "Israel": (29.4, 33.4, 34.2, 35.9),
    "Lebanon": (33.0, 34.7, 35.1, 36.7),
    "Turkey": (36.0, 42.2, 26.0, 45.0),
    "Georgia": (41.0, 43.6, 40.0, 46.8),
    "Moldova": (45.4, 48.5, 26.6, 30.2),
    "Brazil": (-33.8, 5.3, -73.9, -34.8),
    "Canada": (41.6, 52.0, -141.0, -52.6),
    "Mexico": (14.5, 32.7, -118.4, -86.7),
    "Peru": (-18.5, -0.0, -81.4, -68.7),
    "Uruguay": (-35.0, -30.1, -58.5, -53.1),
    "England": (49.8, 55.9, -6.0, 2.0),
    "United Kingdom": (49.8, 55.9, -6.0, 2.0),
}


def _parse_lat_lon_regex(text: str) -> Optional[Dict[str, Any]]:
    """Last resort: pull lat/lon from messy or partial JSON-like text."""
    if not text or not text.strip():
        return None
    pairs = [
        (r'"lat"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', r'"lon"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'),
        (
            r'"latitude"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)',
            r'"longitude"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)',
        ),
    ]
    for la_pat, lo_pat in pairs:
        m_la = re.search(la_pat, text, re.I)
        m_lo = re.search(lo_pat, text, re.I)
        if m_la and m_lo:
            try:
                return {"lat": float(m_la.group(1)), "lon": float(m_lo.group(1))}
            except ValueError:
                continue
    return None


def _parse_lat_lon_any(text: str) -> Optional[Dict[str, Any]]:
    o = _parse_lat_lon_json(text)
    if o and "lat" in o and "lon" in o:
        return o
    return _parse_lat_lon_regex(text)


def _parse_lat_lon_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    t = text.strip()
    if "```" in t:
        for block in re.findall(r"```(?:json)?\s*([\s\S]*?)```", t, re.IGNORECASE):
            block = block.strip()
            if block.startswith("{"):
                try:
                    return json.loads(block)
                except json.JSONDecodeError:
                    continue
    start = t.find("{")
    end = t.rfind("}") + 1
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(t[start:end])
    except json.JSONDecodeError:
        return None


def _extract_assistant_text(choice: Any) -> Tuple[str, str]:
    """
    Normalize assistant message content (str or list of parts) for newer OpenAI models.
    Returns (text, debug_suffix for logs when empty).
    """
    msg = choice.message
    refusal = getattr(msg, "refusal", None)
    if refusal:
        return "", f"refusal={refusal!r}"
    c = getattr(msg, "content", None)
    if c is None:
        return "", "content=None"
    if isinstance(c, str):
        return c.strip(), ""
    if isinstance(c, list):
        chunks: List[str] = []
        for p in c:
            if isinstance(p, dict):
                if p.get("type") in ("text", "output_text") and isinstance(p.get("text"), str):
                    chunks.append(p["text"])
            else:
                t = getattr(p, "text", None)
                if isinstance(t, str):
                    chunks.append(t)
        return "".join(chunks).strip(), "content=list"
    return str(c).strip(), "content=non-str"


def _country_bbox_key(country: str) -> Optional[str]:
    c = (country or "").strip()
    if not c:
        return None
    for k in COUNTRY_BBOX:
        if k.lower() == c.lower():
            return k
    return None


def _in_bbox(lat: float, lon: float, country: str) -> bool:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return False
    key = _country_bbox_key(country)
    if key is None:
        return True
    la0, la1, lo0, lo1 = COUNTRY_BBOX[key]
    return la0 <= lat <= la1 and lo0 <= lon <= lo1


def _geo_llm_completion(
    *,
    model_key: str,
    client: Optional[Any],
    base_messages: List[Dict[str, str]],
    strict_messages: List[Dict[str, str]],
    user_content_for_retry: str,
    system_content_for_retry: str,
    country: str,
    strict_country: bool,
    log_label: str,
) -> Optional[Tuple[float, float]]:
    """Shared chat-completion loop for climate winery rows and WineMag samples."""
    from models.client import get_openai_client, get_model_config
    from utils.llm_backoff import chat_completions_create

    cfg = get_model_config(model_key)
    if client is None:
        client = get_openai_client()

    model_name = cfg["model_name"]
    mn_low = model_name.lower()
    prefer_json_object = mn_low.startswith("gpt-") and "deepseek" not in mn_low
    geo_cap = min(4096, max(768, int(cfg.get("max_tokens", 2048))))

    def _call_geo(
        messages: List[Dict[str, str]],
        *,
        json_object: bool = False,
    ) -> tuple[Optional[Dict[str, Any]], str, Optional[str]]:
        extra: Dict[str, Any] = {}
        if json_object and prefer_json_object:
            extra["response_format"] = {"type": "json_object"}
        try:
            r = chat_completions_create(
                client,
                max_retries=16,
                base_delay_sec=7.0,
                max_delay_sec=320.0,
                model=model_name,
                messages=messages,
                temperature=cfg["temperature"],
                max_tokens=geo_cap,
                timeout=180.0,
                **extra,
            )
        except Exception as e:
            if extra:
                logger.warning("Geo LLM: response_format rejected, retrying without: %s", e)
                try:
                    r = chat_completions_create(
                        client,
                        max_retries=16,
                        base_delay_sec=7.0,
                        max_delay_sec=320.0,
                        model=model_name,
                        messages=messages,
                        temperature=cfg["temperature"],
                        max_tokens=geo_cap,
                        timeout=180.0,
                    )
                except Exception as e2:
                    logger.warning("LLM call failed: %s", e2)
                    return None, "", None
            else:
                logger.warning("LLM call failed: %s", e)
                return None, "", None
        ch = r.choices[0]
        text, _dbg = _extract_assistant_text(ch)
        fr = getattr(ch, "finish_reason", None)
        return _parse_lat_lon_any(text), text, fr

    attempt_plan: List[tuple[List[Dict[str, str]], bool]] = [
        (base_messages, prefer_json_object),
        (base_messages, False),
        (strict_messages, prefer_json_object),
    ]
    obj: Optional[Dict[str, Any]] = None
    raw = ""
    finish_reason: Optional[str] = None
    n_att = len(attempt_plan)
    for attempt, (msgs, use_jo) in enumerate(attempt_plan):
        obj, raw, finish_reason = _call_geo(msgs, json_object=use_jo)
        if obj and "lat" in obj and "lon" in obj:
            break
        if attempt < n_att - 1:
            logger.warning(
                "LLM geo: empty or unparseable (attempt %d/%d) label=%r country=%r "
                "finish_reason=%r snippet=%r",
                attempt + 1,
                n_att,
                log_label,
                country,
                finish_reason,
                (raw[:200] + "…") if len(raw) > 200 else raw,
            )
            time.sleep(min(16.0, 2.0 * (2**attempt)))

    if not obj or "lat" not in obj or "lon" not in obj:
        snippet = (raw[:400] + "…") if len(raw) > 400 else raw
        logger.warning(
            "LLM geo: missing/invalid JSON (label=%r country=%r finish_reason=%r). Snippet: %r",
            log_label,
            country,
            finish_reason,
            snippet,
        )
        return None
    try:
        lat = float(obj["lat"])
        lon = float(obj["lon"])
    except (TypeError, ValueError):
        logger.warning("LLM geo: lat/lon not numeric in JSON: %s", obj)
        return None

    if strict_country and country and not _in_bbox(lat, lon, country):
        retry_user = (
            user_content_for_retry
            + f"\n\nPrevious answer lat={lat}, lon={lon} was outside plausible bounds for {country!r}. "
            "Return corrected JSON only."
        )
        retry_msgs: List[Dict[str, str]] = [
            {"role": "system", "content": system_content_for_retry},
            {"role": "user", "content": retry_user},
        ]
        obj2, _raw2, _fr2 = _call_geo(retry_msgs, json_object=prefer_json_object)
        if not obj2 or "lat" not in obj2 or "lon" not in obj2:
            time.sleep(2.0)
            obj2, _raw2, _fr2 = _call_geo(retry_msgs, json_object=False)
        if obj2 and "lat" in obj2 and "lon" in obj2:
            try:
                lat2 = float(obj2["lat"])
                lon2 = float(obj2["lon"])
            except (TypeError, ValueError):
                return None
            if _in_bbox(lat2, lon2, country):
                return lat2, lon2
        return None

    if not _in_bbox(lat, lon, country or ""):
        logger.warning(
            "LLM geo: point outside allowed WGS84/country box (lat=%s lon=%s country=%r)",
            lat,
            lon,
            country,
        )
        return None
    return lat, lon


def llm_resolve_winery_coordinates(
    winery: str,
    sub_region: str,
    country: str,
    macro_region: str,
    model_key: str,
    strict_country: bool = True,
    client: Optional[Any] = None,
    wine_name_hints: str = "",
) -> Optional[Tuple[float, float]]:
    """
    Geocode a climate-project winery row (macro region + sub_region + optional cuvée hints).

    For WineMag 130k rows use ``utils.winemag_geo_llm.llm_resolve_winemag_sample_coordinates``.
    """
    hints = (wine_name_hints or "").strip()
    payload: Dict[str, Any] = {
        "data_source": "regional climate CSV (winery aggregate)",
        "winery": winery,
        "sub_region_or_appellation": sub_region,
        "country": country,
        "macro_wine_region": macro_region,
    }
    if hints:
        payload["sample_wine_labels"] = hints
    system = (
        "You are a geographic assistant for wine regions. "
        "Reply with ONE JSON object only, no markdown. Keys: lat (number), lon (number), "
        "using WGS84 decimal degrees. Place the point at the named wine estate / château "
        "if you know it; otherwise at the centroid of the sub_region within the macro region. "
        "If sub_region is broad or lists several towns, infer the most likely location from the "
        "winery/estate name and give a distinct point per estate (avoid collapsing many estates to one coordinate). "
        "If sample_wine_labels is present, use it: cuvée or range names often mention wards, valleys, or towns "
        "(e.g. Franschhoek, Durbanville, Constantia) — weigh those for a more specific coordinate. "
        "Do not use climate-grid centroids; use real-world map knowledge."
    )
    user = (
        "Give the best approximate latitude and longitude for this producer.\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    base_messages: List[Dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    strict_system = (
        'Output exactly one JSON object and nothing else. Keys must be "lat" and "lon" '
        "(numbers), WGS84 decimal degrees."
    )
    strict_user = (
        "Wine producer — respond with JSON only.\n"
        + json.dumps(payload, ensure_ascii=False)
        + '\nExample: {"lat": -34.9, "lon": 138.6}'
    )
    strict_messages: List[Dict[str, str]] = [
        {"role": "system", "content": strict_system},
        {"role": "user", "content": strict_user},
    ]
    return _geo_llm_completion(
        model_key=model_key,
        client=client,
        base_messages=base_messages,
        strict_messages=strict_messages,
        user_content_for_retry=user,
        system_content_for_retry=system,
        country=country,
        strict_country=strict_country,
        log_label=winery,
    )
