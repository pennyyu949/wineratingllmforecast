"""Hemisphere inference for growing-season month windows."""
from __future__ import annotations

SOUTHERN_COUNTRIES = frozenset(
    {
        "Argentina",
        "Australia",
        "Chile",
        "New Zealand",
        "South Africa",
        "Uruguay",
        "Brazil",
    }
)

GROWING_MONTHS_NORTHERN = (4, 5, 6, 7, 8, 9, 10)
GROWING_MONTHS_SOUTHERN = (10, 11, 12, 1, 2, 3, 4)


def hemisphere_for_country(country: str) -> str:
    c = str(country or "").strip()
    if c in SOUTHERN_COUNTRIES:
        return "southern"
    return "northern"


def growing_months_for_country(country: str) -> tuple[int, ...]:
    if hemisphere_for_country(country) == "southern":
        return GROWING_MONTHS_SOUTHERN
    return GROWING_MONTHS_NORTHERN
