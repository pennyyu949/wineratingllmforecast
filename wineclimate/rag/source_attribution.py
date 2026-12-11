"""Parse metadata and format [Source: author et al. year - publication, Relevance: score]."""
from __future__ import annotations

import re
from typing import Any

from wineclimate.rag.schemas import KnowledgePassage

_META_LINE = re.compile(r"^\s*-\s*\*\*(Authors|Year|Venue|Title)\*\*:\s*(.+)$", re.I | re.M)
_ABSTRACT_START = re.compile(r"^##\s+Abstract\s*$", re.I | re.M)


def _strip_md_heading(text: str) -> str:
    return re.sub(r"^#+\s*", "", text.strip()).strip()


def parse_literature_metadata(content: str) -> dict[str, str]:
    """Extract Authors / Year / Venue / Title from Scholar-ingest markdown."""
    meta: dict[str, str] = {}
    for line in content.splitlines():
        m = _META_LINE.match(line.strip())
        if m:
            meta[m.group(1).lower()] = m.group(2).strip()
    if "title" not in meta:
        for line in content.splitlines():
            if line.startswith("# "):
                meta["title"] = _strip_md_heading(line)
                break
    return meta


def format_authors_et_al(authors_raw: str) -> str:
    """First author surname + 'et al.' when multiple authors."""
    raw = (authors_raw or "").strip()
    if not raw or raw.lower() in ("unknown", "n/d"):
        return "Anonymous"
    parts = [p.strip() for p in re.split(r",|;", raw) if p.strip()]
    if not parts:
        return "Anonymous"
    first = parts[0]
    surname = first.split()[-1] if first.split() else first
    if len(parts) > 1:
        return f"{surname} et al."
    return surname


def passage_body_for_prompt(content: str) -> str:
    """Drop metadata header; keep abstract / substantive text."""
    text = content or ""
    m = _ABSTRACT_START.search(text)
    if m:
        body = text[m.end() :].strip()
    else:
        lines: list[str] = []
        in_meta = False
        for line in text.splitlines():
            if line.strip().lower() == "## metadata":
                in_meta = True
                continue
            if in_meta and line.startswith("## "):
                in_meta = False
            if not in_meta and not line.startswith("# "):
                lines.append(line)
        body = "\n".join(lines).strip()
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip() or text.strip()


def build_source_attribution(p: KnowledgePassage) -> str:
    """
    One-line source string for prompt prefix.

    Literature: ``Author et al. YYYY - Venue``
    Other: human-readable provenance label.
    """
    src = str(p.source or "")
    content = p.content or ""

    if src.startswith("literature:") or (
        p.pathway == "geosim" and "**Authors**:" in content
    ):
        meta = parse_literature_metadata(content)
        author = format_authors_et_al(meta.get("authors", ""))
        year = meta.get("year", "n/d")
        pub = meta.get("venue") or meta.get("title") or "publication n/d"
        if pub.lower() in ("n/d", ""):
            pub = "scholarly publication"
        return f"{author} {year} - {pub}"

    if src.startswith("slice:"):
        parts = src.replace("slice:", "").split(":")
        label = " / ".join(parts) if parts else "validate slice"
        n = p.evidence_n or ""
        n_bit = f", N={n} WineMag reviews" if n else ""
        return f"WineMag empirical calibration — {label}{n_bit}"

    if "jones" in src.lower():
        return "Jones 2012 — Climate maturity groupings database"

    if p.pathway == "variety":
        return f"Expert cultivar prior — {src}"

    if p.pathway == "context":
        return f"Regional climate & terroir prior — {src}"

    if p.pathway == "envsim":
        return f"EnvSim calibration slice — {src}"

    return src or "retrieved knowledge"


def format_attributed_passage(p: KnowledgePassage) -> str:
    """``[Source: author et al. year - publication, Relevance: score]`` then body (proof uses passage id)."""
    relevance = p.composite_score if p.composite_score is not None else p.score
    source = p.source_citation or build_source_attribution(p)
    body = passage_body_for_prompt(p.content)
    header = f"[Source: {source}, Relevance: {relevance:.3f}]"
    if not body:
        return f"{header}\n(passage_id: {p.id})" if p.id else header
    return f"{header}\n(passage_id: {p.id})\n{body}" if p.id else f"{header}\n{body}"


def format_attributed_passages_block(passages: list[KnowledgePassage]) -> str:
    return "\n\n".join(format_attributed_passage(p) for p in passages)
