"""Consistency checks across RAG sources; larger-sample evidence wins on conflict."""
from __future__ import annotations

import logging
import re
from typing import Literal

from wineclimate.rag.schemas import KnowledgePassage

logger = logging.getLogger(__name__)

Topic = Literal["temperature", "precipitation", "rating", "suitability", "general"]

_N_FROM_SLICE = re.compile(r"\(N=(\d+)\s*reviews?\)", re.I)
_N_FROM_TEXT = re.compile(r"\bN\s*[=:]\s*(\d+)\b", re.I)

_POS = {
    "temperature": (
        "warmer",
        "warming",
        "heat",
        "increase temperature",
        "higher temperature",
        "grow",
        "rise",
        "elevated",
    ),
    "precipitation": ("wetter", "more rain", "more precipitation", "increase prec", "higher prec"),
    "rating": (
        "higher rating",
        "better quality",
        "improve",
        "increase rating",
        "premium",
        "positive",
    ),
    "suitability": ("more suitable", "higher suitability", "optimal", "favorable", "compatible"),
}
_NEG = {
    "temperature": ("cooler", "cooling", "cold", "lower temperature", "decrease temperature", "decline"),
    "precipitation": ("drier", "drought", "less rain", "less precipitation", "decrease prec", "lower prec"),
    "rating": ("lower rating", "worse quality", "decline", "decrease rating", "poor", "negative"),
    "suitability": ("less suitable", "lower suitability", "unsuitable", "incompatible", "poorly suited"),
}


def parse_evidence_n(passage: KnowledgePassage) -> int:
    """Effective sample size for priority (explicit field, slice N=, or literature citations)."""
    if passage.evidence_n is not None and passage.evidence_n > 0:
        return int(passage.evidence_n)
    text = passage.content or ""
    m = _N_FROM_SLICE.search(text) or _N_FROM_TEXT.search(text)
    if m:
        return int(m.group(1))
    if passage.source.startswith("literature:"):
        return 0
    if passage.source.startswith("slice:"):
        return 0
    return 100


def _stance(text: str, topic: Topic) -> int:
    """-1 negative, 0 neutral/unknown, +1 positive for topic."""
    low = text.lower()
    pos = sum(1 for w in _POS.get(topic, ()) if w in low)
    neg = sum(1 for w in _NEG.get(topic, ()) if w in low)
    if pos > neg:
        return 1
    if neg > pos:
        return -1
    return 0


def _topics_for_passage(passage: KnowledgePassage) -> list[Topic]:
    low = (passage.content or "").lower()
    topics: list[Topic] = []
    if any(k in low for k in ("temperature", "temp", "warming", "heat", "cool")):
        topics.append("temperature")
    if any(k in low for k in ("precip", "rain", "drought", "wet")):
        topics.append("precipitation")
    if any(k in low for k in ("rating", "quality", "score")):
        topics.append("rating")
    if any(k in low for k in ("suitab", "maturity", "compatible")):
        topics.append("suitability")
    return topics or ["general"]


def _pair_conflicts(a: KnowledgePassage, b: KnowledgePassage) -> list[Topic]:
    shared = set(_topics_for_passage(a)) & set(_topics_for_passage(b))
    conflicts: list[Topic] = []
    for topic in shared:
        if topic == "general":
            continue
        sa, sb = _stance(a.content, topic), _stance(b.content, topic)
        if sa != 0 and sb != 0 and sa != sb:
            conflicts.append(topic)
    return conflicts


def resolve_source_conflicts(
    passages: list[KnowledgePassage],
) -> tuple[list[KnowledgePassage], list[str]]:
    """
    When sources disagree on a topic, keep the passage with larger ``evidence_n``;
    suppress weaker conflicting passages.
    """
    if len(passages) < 2:
        return passages, []

    enriched = [
        p.model_copy(update={"evidence_n": parse_evidence_n(p)})
        for p in passages
    ]
    suppressed: set[str] = set()
    notes: list[str] = []

    for i in range(len(enriched)):
        if enriched[i].id in suppressed:
            continue
        for j in range(i + 1, len(enriched)):
            if enriched[j].id in suppressed:
                continue
            topics = _pair_conflicts(enriched[i], enriched[j])
            if not topics:
                continue
            ni, nj = parse_evidence_n(enriched[i]), parse_evidence_n(enriched[j])
            if ni > nj:
                loser, winner, n_win, n_lose = enriched[j], enriched[i], ni, nj
            elif nj > ni:
                loser, winner, n_win, n_lose = enriched[i], enriched[j], nj, ni
            else:
                wi = enriched[i].attention_weight if enriched[i].attention_weight is not None else 0.0
                wj = enriched[j].attention_weight if enriched[j].attention_weight is not None else 0.0
                if wi >= wj:
                    loser, winner, n_win, n_lose = enriched[j], enriched[i], ni, nj
                else:
                    loser, winner, n_win, n_lose = enriched[i], enriched[j], nj, ni
            suppressed.add(loser.id)
            topic_str = ", ".join(topics)
            notes.append(
                f"Conflict on {topic_str}: kept [{winner.id}] (N≈{n_win}) over "
                f"[{loser.id}] (N≈{n_lose}); larger-sample / stronger evidence prioritized."
            )
            logger.info(
                "RAG consistency: %s — kept %s (N=%s) over %s (N=%s)",
                topic_str,
                winner.id,
                n_win,
                loser.id,
                n_lose,
            )

    kept = [p for p in enriched if p.id not in suppressed]
    return kept, notes
