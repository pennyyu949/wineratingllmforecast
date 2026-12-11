"""Chunk prompt_bank and Jones JSON for RAG indexing."""
from __future__ import annotations

import json
import re
from typing import Any

from wineclimate.prompt_bank import list_prompt_sections, load_prompt_section
from wineclimate.prompt_bank import load_jones_maturity_json

PathwayTag = str
_CHUNK_MAX = 900


def _split_markdown(text: str, source_file: str, pathway: PathwayTag) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    parts = re.split(r"\n(?=#{1,3}\s)", text)
    buf = ""
    idx = 0
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(buf) + len(part) + 2 <= _CHUNK_MAX:
            buf = f"{buf}\n\n{part}".strip() if buf else part
        else:
            if buf:
                chunks.append(_chunk_dict(buf, source_file, pathway, idx))
                idx += 1
            if len(part) > _CHUNK_MAX:
                for i in range(0, len(part), _CHUNK_MAX):
                    sub = part[i : i + _CHUNK_MAX]
                    chunks.append(_chunk_dict(sub, source_file, pathway, idx))
                    idx += 1
                buf = ""
            else:
                buf = part
    if buf:
        chunks.append(_chunk_dict(buf, source_file, pathway, idx))
    return chunks


def _chunk_dict(text: str, source_file: str, pathway: PathwayTag, idx: int) -> dict[str, Any]:
    return {
        "text": text.strip(),
        "pathway": pathway,
        "source": source_file,
        "tags": [],
    }


def _pathway_for_section(section: str) -> PathwayTag:
    if section in ("jones_2012_climate_maturity_groupings",):
        return "variety"
    if section in ("ssp_scenarios_climate",):
        return "context"
    if section in ("climate_change_and_wine", "climate_suitability_and_terroir"):
        return "context"
    if section in ("red_wine_viticulture",):
        return "variety"
    return "context"


def chunk_prompt_bank() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for section in list_prompt_sections():
        try:
            text = load_prompt_section(section)
        except FileNotFoundError:
            continue
        pathway = _pathway_for_section(section)
        fname = f"{section}.md"
        for c in _split_markdown(text, fname, pathway):
            tags = [section]
            if section == "ssp_scenarios_climate":
                tags.extend(["ssp", "climate_scenario", "ssp126", "ssp245", "ssp585"])
            c["tags"] = tags
            out.append(c)
    return out


def chunk_jones_json() -> list[dict[str, Any]]:
    try:
        data = load_jones_maturity_json()
    except FileNotFoundError:
        return []
    out: list[dict[str, Any]] = []
    for i, cult in enumerate(data.get("cultivars") or []):
        name = cult.get("name", f"cultivar_{i}")
        text = json.dumps(cult, ensure_ascii=False, indent=0)
        if len(text) > _CHUNK_MAX:
            text = text[:_CHUNK_MAX] + "..."
        out.append(
            {
                "text": f"Jones (2012) cultivar: {name}\n{text}",
                "pathway": "variety",
                "source": "jones_2012_climate_maturity_groupings.json",
                "tags": ["jones", name.lower()],
            }
        )
    env = data.get("global_envelopes") or {}
    if env:
        out.append(
            {
                "text": f"Jones global envelopes:\n{json.dumps(env, ensure_ascii=False)}",
                "pathway": "variety",
                "source": "jones_2012_climate_maturity_groupings.json",
                "tags": ["jones", "global"],
            }
        )
    return out


def build_prompt_bank_chunks() -> list[dict[str, Any]]:
    return chunk_prompt_bank() + chunk_jones_json()
