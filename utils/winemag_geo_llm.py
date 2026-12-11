"""
LLM geocoding prompts tailored to WineMag 130k review rows.

WineMag uses ``country`` / ``province`` / ``region_1`` / ``region_2`` / ``title`` / ``winery`` /
``variety`` / ``designation`` — not the climate-project ``macro_region`` + grid CSV layout.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from utils.winery_geo_llm import _geo_llm_completion

_YEAR_IN_TITLE_RE = re.compile(r"\b((?:19|20)\d{2})\b")


def _clean_field(val: object) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    return "" if not s or s.lower() == "nan" else s


def build_winemag_geo_payload(
    *,
    title: str,
    winery: str,
    country: str,
    province: str = "",
    region_1: str = "",
    region_2: str = "",
    variety: str = "",
    designation: str = "",
) -> Dict[str, Any]:
    """Structured context for one WineMag CSV row."""
    payload: Dict[str, Any] = {
        "data_source": "WineMag 130k (single wine review row)",
        "title": _clean_field(title),
        "winery": _clean_field(winery),
        "country": _clean_field(country),
    }
    prov = _clean_field(province)
    r1 = _clean_field(region_1)
    r2 = _clean_field(region_2)
    var = _clean_field(variety)
    des = _clean_field(designation)
    if prov:
        payload["province"] = prov
    if r1:
        payload["region_1"] = r1
    if r2:
        payload["region_2"] = r2
    if var:
        payload["variety"] = var
    if des:
        payload["designation"] = des
    m = _YEAR_IN_TITLE_RE.search(payload["title"])
    if m:
        payload["vintage_year_from_title"] = int(m.group(1))
    return payload


def build_winemag_geo_messages(payload: Dict[str, Any]) -> tuple[List[Dict[str, str]], List[Dict[str, str]], str, str]:
    """
    Return (base_messages, strict_messages, user_text, system_text) for chat completion.
    """
    system = (
        "Geocode one WineMag row to WGS84. Reply with a single JSON object only: "
        '{"lat": number, "lon": number} (decimal degrees, no markdown).\n'
        "Fields (specific → broad): region_1 — primary map point (AVA/ward); region_2; province; "
        "country; winery; title (often winery + vintage + cuvée + region in parentheses); "
        "designation; variety — context only, not global grape regions.\n"
        "Prefer the estate if known, else a point in region_1 within country. "
        "Wide province + specific region_1 → anchor on region_1. "
        "Use title parentheses as hints; distinct wineries → distinct coordinates. "
        "Coordinates must lie inside the stated country."
    )
    user = (
        "Locate this WineMag review row on the map.\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    base_messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    strict_system = (
        'WineMag row — output exactly one JSON object with numeric "lat" and "lon" (WGS84). No other text.'
    )
    strict_user = (
        json.dumps(payload, ensure_ascii=False)
        + '\nExample: {"lat": -33.08, "lon": -68.83}'
    )
    strict_messages = [
        {"role": "system", "content": strict_system},
        {"role": "user", "content": strict_user},
    ]
    return base_messages, strict_messages, user, system


def llm_resolve_winemag_sample_coordinates(
    *,
    title: str,
    winery: str,
    country: str,
    province: str = "",
    region_1: str = "",
    region_2: str = "",
    variety: str = "",
    designation: str = "",
    model_key: str,
    strict_country: bool = True,
    client: Optional[Any] = None,
) -> Optional[Tuple[float, float]]:
    """
    Geocode one WineMag sample using a schema-aware prompt.
    ``country`` should already be normalised for bbox checks (e.g. US → United States).
    """
    winery_s = _clean_field(winery)
    if not winery_s:
        return None
    payload = build_winemag_geo_payload(
        title=title,
        winery=winery_s,
        country=country,
        province=province,
        region_1=region_1,
        region_2=region_2,
        variety=variety,
        designation=designation,
    )
    base_messages, strict_messages, user, system = build_winemag_geo_messages(payload)
    return _geo_llm_completion(
        model_key=model_key,
        client=client,
        base_messages=base_messages,
        strict_messages=strict_messages,
        user_content_for_retry=user,
        system_content_for_retry=system,
        country=_clean_field(country),
        strict_country=strict_country,
        log_label=winery_s,
    )
