"""Fetch publication metadata from Google Scholar (via scholarly)."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from wineclimate.rag.literature_filters import (
    MIN_FORECAST_HORIZON_YEAR,
    has_forecast_horizon_from_2020,
)
from wineclimate.rag.literature_journals import (
    CANDIDATE_JOURNALS,
    matches_candidate_journal,
    scholar_search_queries,
)

logger = logging.getLogger(__name__)

_WINE_RELATED = re.compile(
    r"\b(wine|grape|vineyard|viticulture|vintage|oenolog|enolog|"
    r"cabernet|merlot|pinot|syrah|tempranillo|ripening|terroir)\b",
    re.I,
)

@dataclass
class ScholarHit:
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str = ""
    abstract: str = ""
    citation_count: int = 0
    scholar_url: str = ""
    pub_url: str = ""
    eprint_url: str = ""

    @property
    def is_candidate_journal(self) -> bool:
        return matches_candidate_journal(self.venue)

    def passes_quality(
        self,
        *,
        min_citations: int,
        year_min: int | None,
        year_max: int | None,
        require_wine_keyword: bool,
        require_abstract: bool,
        require_future_forecast: bool = False,
    ) -> bool:
        if require_abstract and len(self.abstract.strip()) < 80:
            return False
        if self.citation_count < min_citations:
            return False
        if year_min is not None and self.year is not None and self.year < year_min:
            return False
        if year_max is not None and self.year is not None and self.year > year_max:
            return False
        blob = f"{self.title} {self.abstract} {self.venue}"
        if require_wine_keyword and not _WINE_RELATED.search(blob):
            return False
        if require_future_forecast and not has_forecast_horizon_from_2020(
            self.title, self.abstract, venue=self.venue
        ):
            return False
        return True


def _parse_year(pub: dict[str, Any]) -> int | None:
    bib = pub.get("bib") or {}
    y = bib.get("pub_year") or bib.get("year")
    if y is None:
        return None
    try:
        return int(str(y)[:4])
    except (TypeError, ValueError):
        return None


def _parse_authors(bib: dict[str, Any]) -> list[str]:
    auth = bib.get("author")
    if isinstance(auth, list):
        return [str(a).strip() for a in auth if str(a).strip()]
    if isinstance(auth, str) and auth.strip():
        return [a.strip() for a in auth.split(" and ") if a.strip()]
    return []


def _fill_abstract(hit: ScholarHit, pub: dict[str, Any], *, sleep_s: float) -> None:
    from wineclimate.rag.abstract_enrichment import enrich_abstract

    bib = pub.get("bib") or {}
    hit.abstract = str(bib.get("abstract") or "").strip()
    hit.abstract = enrich_abstract(
        title=hit.title,
        authors=hit.authors,
        year=hit.year,
        scholar_abstract=hit.abstract,
        scholar_url=hit.scholar_url,
        pub=pub,
        sleep_s=sleep_s,
    )


def _dedupe_key(hit: ScholarHit) -> str:
    return re.sub(r"\W+", "", hit.title.lower())[:80]


def _search_one_query(
    query: str,
    *,
    scholarly: Any,
    max_results: int,
    min_citations: int,
    year_min: int | None,
    year_max: int | None,
    require_wine_keyword: bool,
    require_abstract: bool,
    require_future_forecast: bool,
    sleep_s: float,
    fetch_abstracts: bool,
    relax_citations_for_journal: bool,
) -> list[ScholarHit]:
    search = scholarly.search_pubs(query)
    hits: list[ScholarHit] = []
    scanned = 0
    max_scan = max(max_results * 4, max_results + 10)

    while len(hits) < max_results and scanned < max_scan:
        try:
            pub = next(search)
        except StopIteration:
            break
        except Exception as exc:
            logger.warning("Scholar search interrupted: %s", exc)
            break
        scanned += 1
        bib = pub.get("bib") or {}
        title = str(bib.get("title") or "").strip()
        if not title:
            time.sleep(sleep_s)
            continue
        hit = ScholarHit(
            title=title,
            authors=_parse_authors(bib),
            year=_parse_year(pub),
            venue=str(bib.get("venue") or bib.get("journal") or "").strip(),
            abstract=str(bib.get("abstract") or "").strip(),
            citation_count=int(pub.get("num_citations") or 0),
            scholar_url=str(pub.get("pub_url") or ""),
            pub_url=str(pub.get("pub_url") or ""),
            eprint_url=str(pub.get("eprint_url") or ""),
        )
        if fetch_abstracts:
            _fill_abstract(hit, pub, sleep_s=sleep_s)
        min_cites = min_citations
        if relax_citations_for_journal and hit.is_candidate_journal:
            min_cites = max(3, min_citations // 2)
        if hit.passes_quality(
            min_citations=min_cites,
            year_min=year_min,
            year_max=year_max,
            require_wine_keyword=require_wine_keyword,
            require_abstract=require_abstract,
            require_future_forecast=require_future_forecast,
        ):
            hits.append(hit)
            journal_note = f" [{hit.venue}]" if hit.is_candidate_journal else ""
            logger.info(
                "  + [%s] %s (%s cites)%s",
                hit.year or "?",
                hit.title[:70],
                hit.citation_count,
                journal_note,
            )
        time.sleep(sleep_s)
    return hits


def search_google_scholar(
    query: str,
    *,
    max_results: int = 20,
    min_citations: int = 10,
    year_min: int | None = 1995,
    year_max: int | None = None,
    require_wine_keyword: bool = True,
    require_abstract: bool = True,
    require_future_forecast: bool = True,
    candidate_journals: tuple[str, ...] | None = None,
    include_journal_searches: bool = True,
    sleep_s: float = 2.0,
    fetch_abstracts: bool = True,
) -> list[ScholarHit]:
    """
    Search Google Scholar and return filtered hits.

    When ``include_journal_searches`` is True (default), also runs supplementary
    queries for each entry in ``candidate_journals`` (default: ``CANDIDATE_JOURNALS``).

    Requires: pip install scholarly
    Note: Scholar may rate-limit; increase --sleep if blocked.
    """
    try:
        from scholarly import scholarly
    except ImportError as exc:
        raise ImportError(
            "Google Scholar ingest requires scholarly: pip install scholarly"
        ) from exc

    journals = candidate_journals if candidate_journals is not None else CANDIDATE_JOURNALS
    queries = scholar_search_queries(
        query,
        candidate_journals=journals,
        include_journal_passes=include_journal_searches and bool(journals),
    )
    logger.info(
        "Scholar search: %s queries, max=%s min_citations=%s journals=%s",
        len(queries),
        max_results,
        min_citations,
        list(journals),
    )

    merged: list[ScholarHit] = []
    seen: set[str] = set()
    per_query_cap = max(3, max_results // max(len(queries), 1))

    for q in queries:
        if len(merged) >= max_results:
            break
        logger.info("  query: %r", q)
        batch = _search_one_query(
            q,
            scholarly=scholarly,
            max_results=per_query_cap,
            min_citations=min_citations,
            year_min=year_min,
            year_max=year_max,
            require_wine_keyword=require_wine_keyword,
            require_abstract=require_abstract,
            require_future_forecast=require_future_forecast,
            sleep_s=sleep_s,
            fetch_abstracts=fetch_abstracts,
            relax_citations_for_journal=q != query.strip(),
        )
        for hit in batch:
            key = _dedupe_key(hit)
            if key in seen:
                continue
            seen.add(key)
            merged.append(hit)
            if len(merged) >= max_results:
                break

    merged.sort(
        key=lambda h: (h.is_candidate_journal, h.citation_count),
        reverse=True,
    )
    return merged[:max_results]
