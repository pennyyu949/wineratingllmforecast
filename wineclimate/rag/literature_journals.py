"""Candidate journals for RAG literature Scholar search and retrieval boosting."""
from __future__ import annotations

import re

# Wine / viticulture / climate-relevant journals (Food Chemistry is one of several).
# Names are matched case-insensitively as substrings of Scholar ``venue`` fields.
CANDIDATE_JOURNALS: tuple[str, ...] = (
    "Food Chemistry",
    "Journal of Wine Economics",
    "American Journal of Enology and Viticulture",
    "Australian Journal of Grape and Wine Research",
    "Agricultural and Forest Meteorology",
    "Climatic Change",
    # Nature / Springer Nature portfolio
    "Nature",
    "Nature Climate Change",
    "Nature Food",
    "Nature Communications",
    "Scientific Reports",
    "npj Climate and Atmospheric Science",
)

# Optional aliases (substring match on normalized venue)
_JOURNAL_ALIASES: dict[str, tuple[str, ...]] = {
    "food chemistry": ("food chem",),
    "journal of wine economics": ("j wine econ", "wine economics"),
    "american journal of enology and viticulture": ("am j enol vitic", "ajev"),
    "australian journal of grape and wine research": ("aust j grape wine", "ajgwr"),
    "agricultural and forest meteorology": ("agric for meteorol",),
    "climatic change": ("clim change",),
    "nature climate change": ("nat. clim. chang", "nat clim chang"),
    "nature food": (),
    "nature communications": ("nat. commun", "nat commun"),
    "scientific reports": ("sci rep",),
    "npj climate and atmospheric science": (
        "npj clim atm sci",
        "npj climate atmospheric science",
    ),
}

# Bare "Nature" must not match unrelated venue strings containing the word nature.
_NATURE_EXACT_VENUES = frozenset({"nature", "nature (london)"})


def normalize_venue(venue: str) -> str:
    return re.sub(r"\s+", " ", str(venue or "").strip().lower())


def matches_candidate_journal(venue: str, *, journals: tuple[str, ...] | None = None) -> bool:
    """True when publication venue matches a candidate journal name."""
    cand = journals or CANDIDATE_JOURNALS
    norm = normalize_venue(venue)
    if not norm:
        return False
    for name in cand:
        key = normalize_venue(name)
        if not key:
            continue
        if key == "nature":
            if norm in _NATURE_EXACT_VENUES or norm.startswith("nature,"):
                return True
            continue
        if key in norm:
            return True
        for alias in _JOURNAL_ALIASES.get(key, ()):
            if alias in norm:
                return True
    return False


def scholar_query_for_journal(base_query: str, journal: str) -> str:
    """Scholar query biased toward a specific journal (quoted name)."""
    j = journal.strip()
    return f'{base_query.strip()} "{j}"'


def scholar_search_queries(
    base_query: str,
    *,
    candidate_journals: tuple[str, ...] | None = None,
    include_journal_passes: bool = True,
) -> list[str]:
    """
    Query list for Scholar: general search plus one pass per candidate journal.

    The base query always runs first; journal passes surface papers from
    Food Chemistry and other ``CANDIDATE_JOURNALS``.
    """
    queries = [base_query.strip()]
    if not include_journal_passes:
        return queries
    for journal in candidate_journals or CANDIDATE_JOURNALS:
        q = scholar_query_for_journal(base_query, journal)
        if q not in queries:
            queries.append(q)
    return queries


def candidate_journal_boost(venue: str, *, journals: tuple[str, ...] | None = None) -> float:
    """Score multiplier for RAG ranking when chunk is from a candidate journal."""
    return 1.25 if matches_candidate_journal(venue, journals=journals) else 1.0
