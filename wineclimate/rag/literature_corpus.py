"""External literature corpus (vintage + regional papers) for RAG."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from utils.winemag_geo_centroids import province_centroid
from wineclimate.paths import project_root

_MANIFEST_NAME = "manifest.yaml"
_CHUNK_MAX = 900


def rag_corpus_dir() -> Path:
    return project_root() / "datasets" / "rag_corpus"


def manifest_path() -> Path:
    return rag_corpus_dir() / _MANIFEST_NAME


def _slugify(text: str, *, max_len: int = 48) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (s[:max_len] or "doc").strip("_")


def make_literature_id(
    *,
    category: str,
    title: str,
    year: int | None,
    authors: list[str] | None = None,
) -> str:
    """Stable id for manifest + RAG (prefix lit: added at index time)."""
    author_bit = _slugify((authors or ["anon"])[0].split()[-1], max_len=20)
    year_bit = str(year) if year else "nd"
    title_bit = _slugify(title, max_len=32)
    return f"{_slugify(category, max_len=12)}:{author_bit}{year_bit}:{title_bit}"


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    p = path or manifest_path()
    if not p.is_file():
        return {"version": 1, "entries": []}
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML required: pip install pyyaml") from exc
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return {"version": 1, "entries": []}
    data.setdefault("version", 1)
    data.setdefault("entries", [])
    return data


def save_manifest(data: dict[str, Any], path: Path | None = None) -> Path:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML required: pip install pyyaml") from exc
    p = path or manifest_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8",
    )
    return p


def entry_coordinates(entry: dict[str, Any]) -> tuple[float, float] | None:
    """WGS84 (lat, lon) for a literature study site (manifest or province centroid)."""
    lat = entry.get("lat")
    lon = entry.get("lon")
    if lat is not None and lon is not None:
        try:
            return float(lat), float(lon)
        except (TypeError, ValueError):
            pass
    countries = entry.get("countries") or []
    provinces = entry.get("provinces") or []
    if not countries:
        return None
    country = str(countries[0]).strip()
    province = str(provinces[0]).strip() if provinces else ""
    hit = province_centroid(country, province)
    return hit if hit else None


def entry_file_path(entry: dict[str, Any], *, base: Path | None = None) -> Path:
    root = base or rag_corpus_dir()
    rel = str(entry.get("file") or "").strip()
    if not rel:
        cat = str(entry.get("category") or "general")
        rel = f"{cat}/{entry.get('id', 'doc')}.md"
    return root / rel


def build_markdown_document(
    *,
    title: str,
    authors: list[str],
    year: int | None,
    venue: str,
    citation_count: int | None,
    abstract: str,
    scholar_url: str,
    query: str,
    category: str,
    countries: list[str] | None = None,
    provinces: list[str] | None = None,
    extra_tags: list[str] | None = None,
) -> str:
    meta = [
        f"# {title.strip()}",
        "",
        "## Metadata",
        f"- **Category**: {category}",
        f"- **Authors**: {', '.join(authors) if authors else 'unknown'}",
        f"- **Year**: {year or 'n/d'}",
        f"- **Venue**: {venue or 'n/d'}",
        f"- **Citations (Scholar)**: {citation_count if citation_count is not None else 'n/d'}",
        f"- **Source**: Google Scholar ingest",
        f"- **Search query**: {query}",
    ]
    if scholar_url:
        meta.append(f"- **Scholar URL**: {scholar_url}")
    if countries:
        meta.append(f"- **Countries**: {', '.join(countries)}")
    if provinces:
        meta.append(f"- **Provinces/regions**: {', '.join(provinces)}")
    coord = entry_coordinates(
        {"countries": countries, "provinces": provinces, "lat": None, "lon": None}
    )
    if coord:
        meta.append(f"- **Study coordinates**: {coord[0]:.4f}, {coord[1]:.4f}")
    if extra_tags:
        meta.append(f"- **Tags**: {', '.join(extra_tags)}")
    meta.extend(["", "## Abstract", "", abstract.strip() or "(no abstract available)", ""])
    return "\n".join(meta)


def _split_text(text: str, source: str, tags: list[str]) -> list[dict[str, Any]]:
    from wineclimate.rag.chunking import _split_markdown

    chunks = _split_markdown(text, source, "geosim")
    for c in chunks:
        c["tags"] = list(tags)
    return chunks


def chunk_literature_entries(
    entries: list[dict[str, Any]] | None = None,
    *,
    base: Path | None = None,
    hist_df: Any | None = None,
    ssp: str = "ssp126",
) -> list[dict[str, Any]]:
    """Load manifest entries and chunk on-disk markdown files."""
    from wineclimate.rag.slice_index import province_env_vector

    root = base or rag_corpus_dir()
    manifest = load_manifest(root / _MANIFEST_NAME) if entries is None else {"entries": entries}
    if hist_df is None:
        try:
            from wineclimate.data.world.loaders import load_historical_climate

            hist_df = load_historical_climate(ssp)
        except Exception:
            hist_df = None
    out: list[dict[str, Any]] = []
    for entry in manifest.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("ingest_status") == "skipped":
            continue
        path = entry_file_path(entry, base=root)
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        tags = list(entry.get("tags") or [])
        tags.append(str(entry.get("category") or "literature"))
        coord = entry_coordinates(entry)
        env_vec = None
        if hist_df is not None:
            countries = entry.get("countries") or []
            if countries:
                provs = entry.get("provinces") or []
                env_vec = province_env_vector(
                    str(countries[0]),
                    str(provs[0]) if provs else "",
                    hist_df,
                )
        for c in _split_text(text, str(entry.get("id", path.stem)), tags):
            c["source"] = f"literature:{entry.get('id', path.stem)}"
            c["literature_id"] = entry.get("id")
            c["countries"] = entry.get("countries") or []
            c["provinces"] = entry.get("provinces") or []
            if coord:
                c["lat"], c["lon"] = coord
            if env_vec is not None:
                c["feature_vector"] = env_vec.tolist()
            cites = entry.get("citation_count")
            if cites is not None:
                try:
                    c["evidence_n"] = int(cites)
                except (TypeError, ValueError):
                    pass
            out.append(c)
    return out


def merge_manifest_entries(
    new_entries: list[dict[str, Any]],
    *,
    path: Path | None = None,
) -> tuple[int, int]:
    """Append entries; skip duplicate ids. Returns (added, skipped)."""
    data = load_manifest(path)
    existing = {str(e.get("id")) for e in data.get("entries") or [] if isinstance(e, dict)}
    added = skipped = 0
    for entry in new_entries:
        eid = str(entry.get("id") or "")
        if not eid or eid in existing:
            skipped += 1
            continue
        data["entries"].append(entry)
        existing.add(eid)
        added += 1
    save_manifest(data, path)
    return added, skipped


def replace_abstract_section(md_text: str, new_abstract: str) -> str:
    """Replace body under ``## Abstract`` until the next ``##`` heading or EOF."""
    body = new_abstract.strip() or "(no abstract available)"
    pattern = re.compile(r"(## Abstract\s*\n)(.*?)(?=\n## |\Z)", re.DOTALL | re.IGNORECASE)
    if pattern.search(md_text):
        return pattern.sub(rf"\1\n{body}\n\n", md_text, count=1)
    if "## Metadata" in md_text:
        return md_text.rstrip() + f"\n\n## Abstract\n\n{body}\n"
    return md_text + f"\n\n## Abstract\n\n{body}\n"


def refresh_entry_abstract(
    entry: dict[str, Any],
    new_abstract: str,
    *,
    base: Path | None = None,
) -> bool:
    from wineclimate.rag.abstract_enrichment import strip_markup

    path = entry_file_path(entry, base=base)
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8")
    path.write_text(replace_abstract_section(text, strip_markup(new_abstract)), encoding="utf-8")
    return True


def manifest_fingerprint(path: Path | None = None) -> str:
    p = path or manifest_path()
    if not p.is_file():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
