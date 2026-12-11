"""SSP scenario display labels (no heavy dependencies)."""
from __future__ import annotations

SSP_SCENARIO_DISPLAY: dict[str, str] = {
    "ssp126": "SSP1-2.6",
    "ssp245": "SSP2-4.5",
    "ssp585": "SSP5-8.5",
}


def ssp_display_name(ssp: str) -> str:
    """Formal CMIP6-style label (e.g. ``ssp126`` → ``SSP1-2.6``)."""
    key = str(ssp or "").strip().lower()
    return SSP_SCENARIO_DISPLAY.get(key, key)
