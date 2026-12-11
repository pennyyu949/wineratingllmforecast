"""Fetch full abstracts when Google Scholar returns truncated snippets."""
from __future__ import annotations

import html as html_module
import logging
import re
import time
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

_CROSSREF_UA = "wineclimate-rag/1.0 (https://github.com/wineclimate; mailto:local@localhost)"
_MIN_FULL_ABSTRACT = 280
_DOI_RE = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.I)


def strip_markup(text: str) -> str:
    """Remove JATS/HTML tags, decode entities, and normalize whitespace."""
    if not text:
        return ""
    out = html_module.unescape(str(text))
    if "&lt;" in out or "&gt;" in out:
        out = html_module.unescape(out)
    if "<" in out:
        try:
            wrapped = f"<root>{out}</root>"
            root = ET.fromstring(wrapped)
            out = "".join(root.itertext())
        except ET.ParseError:
            out = re.sub(r"<[^>]+>", " ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def abstract_looks_truncated(text: str, *, min_length: int = _MIN_FULL_ABSTRACT) -> bool:
    """Heuristic: Scholar snippets often break mid-sentence or merge two fragments."""
    t = strip_markup(text)
    if len(t) < 120:
        return True
    if re.search(r"\s{2,}", t):
        return True
    ends_ok = bool(re.search(r"[.!?)\]]\s*$", t))
    if len(t) >= min_length:
        return not ends_ok
    if not ends_ok:
        return True
    return False


def extract_doi(text: str | None) -> str | None:
    if not text:
        return None
    m = _DOI_RE.search(str(text))
    return m.group(1).rstrip(".,)") if m else None


def fetch_crossref_by_doi(doi: str, *, timeout: float = 25.0) -> str:
    doi = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    try:
        with httpx.Client(timeout=timeout, headers={"User-Agent": _CROSSREF_UA}) as client:
            r = client.get(f"https://api.crossref.org/works/{quote(doi, safe='')}")
            r.raise_for_status()
            item = r.json().get("message") or {}
    except Exception as exc:
        logger.debug("Crossref DOI %s failed: %s", doi, exc)
        return ""
    return strip_markup(str(item.get("abstract") or ""))


def _pick_longer(current: str, candidate: str) -> str:
    c = strip_markup(candidate)
    cur = strip_markup(current)
    if len(c) > len(cur) + 40:
        return c
    return cur


def fetch_crossref_abstract(
    *,
    title: str,
    year: int | None = None,
    first_author: str | None = None,
    doi: str | None = None,
    scholar_url: str | None = None,
    timeout: float = 25.0,
) -> str:
    """Crossref works API — often has full JATS abstract."""
    resolved_doi = doi or extract_doi(scholar_url)
    if resolved_doi:
        by_doi = fetch_crossref_by_doi(resolved_doi, timeout=timeout)
        if len(by_doi) >= 120:
            return by_doi

    params: dict[str, Any] = {"query.bibliographic": title, "rows": 5}
    if first_author:
        params["query.author"] = first_author.split()[-1]
    if year:
        params["filter"] = f"from-pub-date:{year},until-pub-date:{year}"
    try:
        with httpx.Client(timeout=timeout, headers={"User-Agent": _CROSSREF_UA}) as client:
            r = client.get("https://api.crossref.org/works", params=params)
            r.raise_for_status()
            items = r.json().get("message", {}).get("items") or []
    except Exception as exc:
        logger.debug("Crossref failed for %r: %s", title[:50], exc)
        return ""

    title_norm = re.sub(r"\W+", "", title.lower())[:50]
    best = ""
    for item in items:
        cr_title = str(item.get("title") or [""])[0] if isinstance(item.get("title"), list) else item.get("title", "")
        cr_norm = re.sub(r"\W+", "", str(cr_title).lower())[:50]
        if title_norm[:30] not in cr_norm and cr_norm[:30] not in title_norm:
            continue
        abstract = strip_markup(str(item.get("abstract") or ""))
        if len(abstract) > len(best):
            best = abstract
    if len(best) >= 120:
        return best

    # Retry without year filter (Crossref pub dates can differ from print year)
    if year:
        params.pop("filter", None)
        try:
            with httpx.Client(timeout=timeout, headers={"User-Agent": _CROSSREF_UA}) as client:
                r = client.get("https://api.crossref.org/works", params=params)
                r.raise_for_status()
                items = r.json().get("message", {}).get("items") or []
        except Exception:
            return best
        for item in items:
            cr_title = str(item.get("title") or [""])[0] if isinstance(item.get("title"), list) else item.get("title", "")
            cr_norm = re.sub(r"\W+", "", str(cr_title).lower())[:50]
            if title_norm[:30] not in cr_norm and cr_norm[:30] not in title_norm:
                continue
            abstract = strip_markup(str(item.get("abstract") or ""))
            if len(abstract) > len(best):
                best = abstract
    return best if len(best) >= 120 else ""


def _reconstruct_openalex_abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    max_pos = max((pos for positions in inverted.values() for pos in positions), default=-1)
    if max_pos < 0:
        return ""
    words = [""] * (max_pos + 1)
    for word, positions in inverted.items():
        for pos in positions:
            words[pos] = word
    return strip_markup(" ".join(words))


def fetch_openalex_abstract(
    *,
    doi: str | None = None,
    title: str | None = None,
    timeout: float = 25.0,
) -> str:
    """OpenAlex often has abstracts missing from Crossref (inverted-index format)."""
    urls: list[str] = []
    if doi:
        d = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
        urls.append(f"https://api.openalex.org/works/https://doi.org/{quote(d, safe='')}")
    if title:
        urls.append(
            "https://api.openalex.org/works"
            f"?filter=title.search:{quote(title[:120])}&per-page=3"
        )
    try:
        with httpx.Client(timeout=timeout, headers={"User-Agent": _CROSSREF_UA}) as client:
            for url in urls:
                r = client.get(url)
                r.raise_for_status()
                payload = r.json()
                if "results" in payload:
                    for work in payload.get("results") or []:
                        text = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
                        if len(text) >= 120:
                            return text
                else:
                    text = _reconstruct_openalex_abstract(payload.get("abstract_inverted_index"))
                    if len(text) >= 120:
                        return text
    except Exception as exc:
        logger.debug("OpenAlex failed: %s", exc)
    return ""


def fetch_semantic_scholar_by_doi(doi: str, *, timeout: float = 25.0) -> str:
    d = doi.strip().removeprefix("https://doi.org/")
    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{quote(d, safe='')}"
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(url, params={"fields": "abstract"})
            if r.status_code == 429:
                time.sleep(3.0)
                r = client.get(url, params={"fields": "abstract"})
            r.raise_for_status()
            return strip_markup(str(r.json().get("abstract") or ""))
    except Exception as exc:
        logger.debug("Semantic Scholar DOI %s failed: %s", doi, exc)
        return ""


def fetch_semantic_scholar_abstract(
    *,
    title: str,
    year: int | None = None,
    timeout: float = 25.0,
) -> str:
    """Semantic Scholar graph API (no key required for light use)."""
    q = title
    if year:
        q = f"{title} {year}"
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {"query": q, "limit": 3, "fields": "title,abstract,year"}
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(url, params=params)
            if r.status_code == 429:
                time.sleep(2.0)
                r = client.get(url, params=params)
            r.raise_for_status()
            data = r.json().get("data") or []
    except Exception as exc:
        logger.debug("Semantic Scholar failed for %r: %s", title[:50], exc)
        return ""

    title_norm = re.sub(r"\W+", "", title.lower())
    for paper in data:
        pt = str(paper.get("title") or "")
        pt_norm = re.sub(r"\W+", "", pt.lower())
        if title_norm[:35] not in pt_norm and pt_norm[:35] not in title_norm:
            continue
        abstract = strip_markup(str(paper.get("abstract") or ""))
        if len(abstract) >= 120:
            return abstract
    return ""


def fetch_scholarly_fill_abstract(pub: dict[str, Any], *, sleep_s: float = 2.0) -> str:
    try:
        from scholarly import scholarly

        time.sleep(sleep_s)
        filled = scholarly.fill(pub)
        return strip_markup(str((filled.get("bib") or {}).get("abstract") or ""))
    except Exception as exc:
        logger.debug("scholarly.fill abstract failed: %s", exc)
        return ""


def enrich_abstract(
    *,
    title: str,
    authors: list[str] | None = None,
    year: int | None = None,
    scholar_abstract: str = "",
    scholar_url: str | None = None,
    doi: str | None = None,
    pub: dict[str, Any] | None = None,
    sleep_s: float = 2.0,
) -> str:
    """
    Return the longest reasonable abstract from Scholar + Crossref + Semantic Scholar.
    """
    best = strip_markup(scholar_abstract)
    first_author = (authors or [None])[0]
    if first_author:
        first_author = str(first_author).split(",")[0].strip()

    if pub is not None:
        best = _pick_longer(best, fetch_scholarly_fill_abstract(pub, sleep_s=sleep_s))

    resolved_doi = doi or extract_doi(scholar_url)

    if abstract_looks_truncated(best) or len(best) < _MIN_FULL_ABSTRACT:
        cr = fetch_crossref_abstract(
            title=title,
            year=year,
            first_author=first_author,
            doi=doi,
            scholar_url=scholar_url,
        )
        best = _pick_longer(best, cr)
        if resolved_doi:
            best = _pick_longer(best, fetch_semantic_scholar_by_doi(resolved_doi))
        if abstract_looks_truncated(best) or len(best) < _MIN_FULL_ABSTRACT:
            oa = fetch_openalex_abstract(doi=resolved_doi, title=title)
            best = _pick_longer(best, oa)
        if abstract_looks_truncated(best) or len(best) < _MIN_FULL_ABSTRACT:
            ss = fetch_semantic_scholar_abstract(title=title, year=year)
            best = _pick_longer(best, ss)

    return best
