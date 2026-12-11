"""SSP scenario text for RAG retrieval and literature ingest queries."""
from __future__ import annotations

from typing import Any

from config import SSP_SCENARIO_IDS, SSP_SCENARIOS

from wineclimate.ssp_labels import SSP_SCENARIO_DISPLAY, ssp_display_name

_SSP_SEARCH_TERMS: dict[str, str] = {
    "ssp126": "SSP1-2.6 SSP1 2.6 low emissions mitigation CMIP6 RCP2.6",
    "ssp245": "SSP2-4.5 SSP2 4.5 intermediate emissions CMIP6 RCP4.5",
    "ssp585": "SSP5-8.5 SSP5 8.5 high emissions fossil intensive CMIP6 RCP8.5",
}


def ssp_scenario_label(ssp: str) -> str:
    key = str(ssp).strip().lower()
    return SSP_SCENARIOS.get(key, key)


def ssp_search_terms(ssp: str) -> str:
    key = str(ssp).strip().lower()
    return _SSP_SEARCH_TERMS.get(key, key)


def ssp_literature_query_suffix(ssp: str) -> str:
    """Extra Scholar/RAG keywords for the active SSP and siblings."""
    key = str(ssp).strip().lower()
    parts = [
        "shared socioeconomic pathways SSP CMIP6 climate projection",
        ssp_search_terms(key),
    ]
    for sid in SSP_SCENARIO_IDS:
        if sid != key:
            parts.append(ssp_search_terms(sid))
    return " ".join(parts)


def ssp_rag_query(
    structurer: dict[str, Any] | None = None,
    *,
    ssp: str,
) -> str:
    """Query biased toward ``ssp_scenarios_climate`` prompt-bank chunks + scenario literature."""
    region = (structurer or {}).get("region") or {}
    variety = str((structurer or {}).get("variety") or "")
    country = str(region.get("country") or "")
    province = str(region.get("province") or "")
    return (
        f"SSP climate scenario {ssp} {ssp_scenario_label(ssp)} {ssp_search_terms(ssp)} "
        f"growing season temperature precipitation radiation humidity wine viticulture "
        f"{variety} {country} {province} CMIP6 future weather extremes drought heat"
    )
