"""Load prior-knowledge markdown from ``datasets/prompt_bank``."""
from __future__ import annotations

from pathlib import Path

from wineclimate.paths import project_root

_SECTION_FILES: dict[str, str] = {
    "red_wine_viticulture": "red_wine_viticulture.md",
    "climate_change_and_wine": "climate_change_and_wine.md",
    "ssp_scenarios_climate": "ssp_scenarios_climate.md",
    "climate_suitability_and_terroir": "climate_suitability_and_terroir.md",
    "jones_2012_climate_maturity_groupings": "jones_2012_climate_maturity_groupings.md",
    "prior_knowledge_full": "prior_knowledge_full.md",
}


def prompt_bank_dir() -> Path:
    return project_root() / "datasets" / "prompt_bank"


def list_prompt_sections() -> list[str]:
    return sorted(_SECTION_FILES.keys())


def load_prompt_section(section: str) -> str:
    """Load one markdown section by key (see ``list_prompt_sections()``)."""
    name = _SECTION_FILES.get(section)
    if not name:
        raise KeyError(f"Unknown section {section!r}. Choose from: {list_prompt_sections()}")
    path = prompt_bank_dir() / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8")


def load_prior_knowledge(sections: list[str] | None = None) -> str:
    """
    Load prior-knowledge text for LLM prompts.

    Parameters
    ----------
    sections
        Subset of section keys. ``None`` loads ``prior_knowledge_full.md`` if present,
        otherwise concatenates all topical files in a stable order.
    """
    if sections:
        parts = [load_prompt_section(s) for s in sections]
        return "\n\n---\n\n".join(parts)

    full = prompt_bank_dir() / "prior_knowledge_full.md"
    if full.is_file():
        return full.read_text(encoding="utf-8")

    order = [
        "red_wine_viticulture",
        "ssp_scenarios_climate",
        "climate_suitability_and_terroir",
        "climate_change_and_wine",
        "jones_2012_climate_maturity_groupings",
    ]
    return load_prior_knowledge(order)


def load_jones_maturity_json() -> dict:
    """Load machine-readable Jones (2012) maturity groupings."""
    import json

    path = prompt_bank_dir() / "jones_2012_climate_maturity_groupings.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))
