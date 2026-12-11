"""Detect RAG passages asserting that warming harms wine/grape quality (ablation filter)."""
from __future__ import annotations

import re

from wineclimate.rag.schemas import KnowledgePassage

_WINE_CONTEXT = re.compile(
    r"\b("
    r"wine|grape|viticulture|vineyard|vintage|enolog|oenolog|"
    r"quality|rating|suitability|terroir|cultivar|variety"
    r")\b",
    re.I,
)

_WARMING = re.compile(
    r"\b("
    r"warming|warmer|temperature increase|rising temperature|higher temperature|"
    r"elevated temperature|heat stress|excessive heat|too hot|overheating|"
    r"global warming|climate change.*temperature|temperature.*climate change|"
    r"growing season.*(?:warmer|hotter|warms?)"
    r")\b",
    re.I,
)

_HARM = re.compile(
    r"\b("
    r"harmful|detrimental|adverse|negative impact|threat|threaten|"
    r"decline|decrease|reduce[sd]?|lower quality|worse quality|quality loss|"
    r"unsuitable|incompatible|stress|damage|impair|compromise|"
    r"risk|vulnerable|unsustain|degrad|deteriorat|"
    r"loss of quality|quality decline|reduce quality|quality reduction"
    r")\b",
    re.I,
)

_WARMING_BENEFIT = re.compile(
    r"\b("
    r"benefit from warming|warming benefit|mild warming|moderate warming can|"
    r"cool climate.*warming|warming may improve|warmer.*(?:improve|benefit|help|favorable|favourable)|"
    r"increase suitability|more suitable|extend growing season|"
    r"positive effect.*warm|favorable.*warm"
    r")\b",
    re.I,
)


def is_warming_harmful_text(text: str) -> bool:
    """
    True when text links warming / higher temperatures to negative wine outcomes.

    Keeps neutral or positive warming passages (e.g. cool-climate benefit).
    """
    if not text or not _WINE_CONTEXT.search(text):
        return False
    if not _WARMING.search(text):
        return False
    if not _HARM.search(text):
        return False
    if _WARMING_BENEFIT.search(text) and not re.search(
        r"\b(severe|extreme|excessive|too much|high-end|upper limit)\b.*\b(warm|heat|temp)",
        text,
        re.I,
    ):
        return False
    return True


def is_warming_harmful_passage(passage: KnowledgePassage) -> bool:
    blob = f"{passage.source} {passage.content}"
    return is_warming_harmful_text(blob)


def partition_warming_harmful_passages(
    passages: list[KnowledgePassage],
) -> tuple[list[KnowledgePassage], list[KnowledgePassage]]:
    """Return (kept, excluded) after removing warming-harmful evidence."""
    kept: list[KnowledgePassage] = []
    excluded: list[KnowledgePassage] = []
    for p in passages:
        if is_warming_harmful_passage(p):
            excluded.append(p)
        else:
            kept.append(p)
    return kept, excluded
