"""Filter and rank literature for future wine-climate forecasting (horizon ≥ 2020)."""
from __future__ import annotations

import re

# Publication / topic signals for forward-looking studies
_FUTURE_TOPIC = re.compile(
    r"\b("
    r"forecast|forecasts|forecasting|projection|projections|projected|predict(?:ed|ion|ing)?|"
    r"scenario|scenarios|ssp\d?[- ]?\d|rcp\d|cmip|"
    r"climate change impact|impacts of climate change|under climate change|"
    r"future climate|mid[- ]century|end of century|"
    r"adaptation (?:pathway|strategy|option)|"
    r"wine suitability|growing season.*(?:change|shift)"
    r")\b",
    re.I,
)

# Calendar years cited as study horizons (2020–2099)
_HORIZON_YEAR = re.compile(r"\b(20[2-9]\d)\b")

# Mostly historical vintage analysis without forward horizon
_HISTORICAL_ONLY = re.compile(
    r"\b(historical vintage|past vintage|vintage quality ranking|"
    r"196\d|197\d|198\d|199\d|200\d–20\d\d)\b",
    re.I,
)

MIN_FORECAST_HORIZON_YEAR = 2020


def horizon_years_in_text(text: str) -> list[int]:
    if not text:
        return []
    return [int(m.group(1)) for m in _HORIZON_YEAR.finditer(text)]


def has_forecast_horizon_from_2020(title: str, abstract: str, *, venue: str = "") -> bool:
    """
    True when title/abstract suggests predictions or scenarios for 2020+.

    Accepts explicit years (2030, 2080, …) or forward-looking topic terms (SSP, projection, …).
    """
    blob = f"{title} {abstract} {venue}".strip()
    if not blob:
        return False
    years = horizon_years_in_text(blob)
    if any(y >= MIN_FORECAST_HORIZON_YEAR for y in years):
        return True
    if _FUTURE_TOPIC.search(blob):
        # Require at least weak forward signal; drop pure historical ranking papers
        if _HISTORICAL_ONLY.search(blob) and not years:
            return False
        return True
    return False


def future_forecast_score(title: str, abstract: str, *, venue: str = "") -> float:
    """0–1 score for re-ranking RAG literature chunks (higher = more future-focused)."""
    blob = f"{title} {abstract} {venue}".strip()
    if not blob:
        return 0.0
    score = 0.0
    years = horizon_years_in_text(blob)
    if any(y >= 2080 for y in years):
        score += 0.35
    elif any(y >= 2050 for y in years):
        score += 0.28
    elif any(y >= MIN_FORECAST_HORIZON_YEAR for y in years):
        score += 0.22
    if _FUTURE_TOPIC.search(blob):
        score += 0.35
    if _HISTORICAL_ONLY.search(blob) and score < 0.4:
        score *= 0.5
    return min(1.0, score)
