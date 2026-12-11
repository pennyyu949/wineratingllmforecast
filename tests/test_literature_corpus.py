"""Literature corpus manifest and chunking."""
from __future__ import annotations

from pathlib import Path

from wineclimate.rag.abstract_enrichment import abstract_looks_truncated, extract_doi, strip_markup
from wineclimate.rag.literature_corpus import (
    build_markdown_document,
    chunk_literature_entries,
    entry_coordinates,
    make_literature_id,
    merge_manifest_entries,
    replace_abstract_section,
)


def test_extract_doi_from_springer_url():
    url = "https://link.springer.com/article/10.1007/s10584-005-4704-2"
    assert extract_doi(url) == "10.1007/s10584-005-4704-2"


def test_strip_markup_jats():
    raw = "<jats:p>Wine quality and <jats:italic>climate</jats:italic> interact.</jats:p>"
    assert strip_markup(raw) == "Wine quality and climate interact."


def test_abstract_truncated_heuristic():
    broken = "top-ranked Burgundy wines   The importance of this research"
    assert abstract_looks_truncated(broken)
    complete = "x" * 300 + " wine regions. (JEL Q54)"
    assert not abstract_looks_truncated(complete)


def test_replace_abstract_section():
    md = "# Title\n\n## Abstract\n\nold text\n\n## Metadata\n\nx"
    out = replace_abstract_section(md, "Full abstract ends here.")
    assert "Full abstract ends here." in out
    assert "old text" not in out
    assert "## Metadata" in out


def test_make_literature_id_stable():
    a = make_literature_id(category="vintage", title="Wine Quality", year=2020, authors=["Smith, J."])
    b = make_literature_id(category="vintage", title="Wine Quality", year=2020, authors=["Smith, J."])
    assert a == b
    assert a.startswith("vintage:")


def test_merge_and_chunk(tmp_path: Path):
    root = tmp_path / "rag_corpus"
    root.mkdir()
    lit_id = make_literature_id(category="vintage", title="Test Paper", year=2019, authors=["Doe"])
    rel = f"vintage/{lit_id.replace(':', '_')}.md"
    md = build_markdown_document(
        title="Test Paper",
        authors=["Doe"],
        year=2019,
        venue="Test Journal",
        citation_count=50,
        abstract="Wine quality depends on climate and vintage effects in vineyards.",
        scholar_url="http://example.com",
        query="wine vintage",
        category="vintage",
    )
    (root / rel).parent.mkdir(parents=True)
    (root / rel).write_text(md, encoding="utf-8")
    entry = {
        "id": lit_id,
        "title": "Test Paper",
        "category": "vintage",
        "file": rel,
        "ingest_status": "indexed",
        "tags": ["vintage"],
        "countries": ["France"],
        "provinces": ["Burgundy"],
    }
    added, skipped = merge_manifest_entries([entry], path=root / "manifest.yaml")
    assert added == 1
    assert skipped == 0
    chunks = chunk_literature_entries([entry], base=root)
    assert chunks
    assert chunks[0]["pathway"] == "geosim"
    assert chunks[0]["source"].startswith("literature:")
    assert entry_coordinates(entry) is not None
    assert "lat" in chunks[0] and "lon" in chunks[0]
