"""RAG (+ existing LLM reasoning) corroboration of the historical climate–quality story.

Statistical results say: pre-2022 rating gains are mostly year trend and sample
mix; climate was still near variety windows; the same climate map declines under
future SSPs once GST exceeds those windows. This module retrieves Jones /
prompt-bank / literature passages that support the *mechanism*, and (when
present) counts Meteorologist 2080 reasoning that already names over-ripening
and heat stress.

RAG does not independently prove WineMag scoring drift. It corroborates why
climate effects are variety-specific and why future warming is not the same
process as 2001–2020.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

import pandas as pd

from wineclimate.rag.warming_harmful_filter import is_warming_harmful_text

CLAIMS: tuple[dict[str, str], ...] = (
    {
        "claim_id": "variety_windows",
        "title": "Cultivar-specific GST windows",
        "query": (
            "Jones climate maturity groupings Pinot Noir cool Cabernet Sauvignon "
            "hot premium temperature band cultivar specific 2-4 C"
        ),
        "stat_finding": (
            "Pinot Noir 14–16 °C vs Cabernet 16.8–20.2 °C; below-window warming "
            "+0.50 pt/°C, above-window ~0."
        ),
    },
    {
        "claim_id": "modest_warming_can_help",
        "title": "Modest warming can help cool / below-window sites",
        "query": (
            "modest warming cool climate improve ripening reliability wine quality "
            "non-uniform across varieties cool marginal climates"
        ),
        "stat_finding": (
            "Historically most pair-years were still in or below their own premium "
            "window; warming helped those still below it."
        ),
    },
    {
        "claim_id": "beyond_window_harms",
        "title": "Exceeding the cultivar window harms typicity",
        "query": (
            "temperature exceeds cultivar ideal maturity sugar before flavor "
            "acidity decline heat stress over-ripening quality loss"
        ),
        "stat_finding": (
            "The same climate-response model projects SSP5-8.5 −4.7 points by 2080 "
            "as GST moves above variety midpoints."
        ),
    },
    {
        "claim_id": "non_uniform_response",
        "title": "Quality is a response, not a thermometer",
        "query": (
            "narrow climatic niches variety-specific thresholds rather than all "
            "regions respond identically to 1 C wine rating suitability"
        ),
        "stat_finding": (
            "Do not read the 2001–2020 rating rise as proof that warming improved "
            "quality globally; composition and year trend dominate that rise."
        ),
    },
)

_VARIETY_WINDOW = re.compile(
    r"\b(maturity grouping|premium (?:window|band)|cultivar.?specific|"
    r"t_min_premium|jones|2.?4\s*°?c|narrow.{0,20}band)\b",
    re.I,
)
_MODEST_HELP = re.compile(
    r"\b(modest warming|cool (?:marginal )?climate|improve ripening|"
    r"ripening reliability|warming may improve|benefit from warming|"
    r"non-uniform|not uniform)\b",
    re.I,
)
_NON_UNIFORM = re.compile(
    r"\b(variety-specific|cultivar.?specific|not (?:all )?regions respond identically|"
    r"narrow geographic|quality is.{0,40}response|do not assume all regions)\b",
    re.I,
)


def label_passage_claims(text: str) -> list[str]:
    """Map a passage to the statistical claims it can corroborate."""
    blob = str(text or "")
    hits: list[str] = []
    if _VARIETY_WINDOW.search(blob) or ("pinot" in blob.lower() and "cabernet" in blob.lower()):
        hits.append("variety_windows")
    if _MODEST_HELP.search(blob) or (
        "cool" in blob.lower() and "warming" in blob.lower() and not is_warming_harmful_text(blob)
    ):
        hits.append("modest_warming_can_help")
    if is_warming_harmful_text(blob) or re.search(
        r"\b(exceed[s]? a cultivar|over-ripe|overripe|sugars? .{0,24}before flavor)\b",
        blob,
        re.I,
    ):
        hits.append("beyond_window_harms")
    if _NON_UNIFORM.search(blob):
        hits.append("non_uniform_response")
    return list(dict.fromkeys(hits))


_FOCUS_PATTERNS = {
    "variety_windows": re.compile(
        r"(Pinot Noir.{0,140}|Cabernet Sauvignon.{0,140}|t_min_premium.{0,100}|climate range.{0,100})",
        re.I | re.S,
    ),
    "modest_warming_can_help": re.compile(
        r".{0,30}modest warming.{0,220}|.{0,30}benefit from (?:mild |modest )?warming.{0,180}",
        re.I | re.S,
    ),
    "beyond_window_harms": re.compile(
        r".{0,30}exceeds a cultivar.{0,240}|.{0,30}sugars? rise.{0,180}|.{0,20}over-ripe.{0,140}",
        re.I | re.S,
    ),
    "non_uniform_response": re.compile(
        r".{0,40}narrow geographic.{0,200}|.{0,30}variety-specific thresholds.{0,180}|.{0,20}respond identically.{0,140}",
        re.I | re.S,
    ),
}


def focus_excerpt(text: str, claim_id: str, limit: int = 360) -> str:
    """Keep the sentence that actually speaks to the claim, not the chunk lead-in."""
    blob = " ".join(str(text or "").split())
    pat = _FOCUS_PATTERNS.get(claim_id)
    if pat:
        match = pat.search(blob)
        if match:
            blob = match.group(0).strip(" -#*")
    if len(blob) > limit:
        blob = blob[: limit - 1].rstrip() + "…"
    return blob


def prompt_bank_chunks() -> list[dict[str, Any]]:
    from wineclimate.rag.chunking import build_prompt_bank_chunks

    return build_prompt_bank_chunks()


def _keyword_score(query: str, text: str) -> float:
    q = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
    t = set(re.findall(r"[a-zA-Z0-9]+", str(text or "").lower()))
    if not q:
        return 0.0
    return float(len(q & t) / len(q))


def try_load_rag_index() -> Any | None:
    """Load the on-disk RAG index if present; never rebuild."""
    try:
        from wineclimate.rag.retriever import get_rag_index

        return get_rag_index()
    except FileNotFoundError:
        return None
    except Exception:
        return None


def retrieve_claim_passages(
    *,
    index: Any | None = None,
    chunks: Iterable[dict[str, Any]] | None = None,
    top_k: int = 6,
) -> pd.DataFrame:
    """Retrieve passages per claim from the RAG index plus prompt-bank chunks."""
    rows: list[dict[str, Any]] = []
    bank = list(chunks) if chunks is not None else prompt_bank_chunks()
    for claim in CLAIMS:
        retrieved: list[dict[str, Any]] = []
        if index is not None:
            try:
                hits = index.search(claim["query"], top_k=top_k)
            except Exception:
                hits = []
            for p in hits:
                retrieved.append(
                    {
                        "source": getattr(p, "source", ""),
                        "pathway": getattr(p, "pathway", ""),
                        "content": getattr(p, "content", ""),
                        "score": float(getattr(p, "score", 0.0) or 0.0),
                        "retrieval": "rag_index",
                    }
                )
        scored = sorted(
            ((_keyword_score(claim["query"], c.get("text") or ""), c) for c in bank),
            key=lambda x: x[0],
            reverse=True,
        )
        for score, chunk in scored[:top_k]:
            if score <= 0:
                continue
            retrieved.append(
                {
                    "source": chunk.get("source", ""),
                    "pathway": chunk.get("pathway", ""),
                    "content": chunk.get("text", ""),
                    "score": float(score),
                    "retrieval": "prompt_bank",
                }
            )
        ranked: list[dict[str, Any]] = []
        seen: set[str] = set()
        for hit in retrieved:
            key = f"{hit.get('source')}|{str(hit.get('content') or '')[:160]}"
            if key in seen:
                continue
            seen.add(key)
            content = str(hit.get("content") or "")
            labels = label_passage_claims(content)
            ranked.append(
                {
                    "claim_id": claim["claim_id"],
                    "claim_title": claim["title"],
                    "stat_finding": claim["stat_finding"],
                    "source": hit.get("source"),
                    "pathway": hit.get("pathway"),
                    "retrieval": hit.get("retrieval"),
                    "score": hit.get("score"),
                    "supports_claim": claim["claim_id"] in labels,
                    "labeled_claims": ",".join(labels),
                    "excerpt": focus_excerpt(content, claim["claim_id"]),
                }
            )
        ranked.sort(key=lambda r: (int(r["supports_claim"]), float(r["score"] or 0.0)), reverse=True)
        rows.extend(ranked[:top_k])
    return pd.DataFrame(rows)


def best_supporting_excerpts(passages: pd.DataFrame) -> pd.DataFrame:
    """One best supporting (or highest-scoring) excerpt per claim."""
    rows: list[dict[str, Any]] = []
    if passages.empty:
        return pd.DataFrame(columns=["claim_id", "claim_title", "source", "excerpt", "supports_claim"])
    for claim in CLAIMS:
        sub = passages.loc[passages["claim_id"].eq(claim["claim_id"])]
        if sub.empty:
            continue
        hit = sub.loc[sub["supports_claim"]] if "supports_claim" in sub.columns else sub
        if hit.empty:
            hit = sub
        extra = (
            hit["labeled_claims"].fillna("").map(
                lambda s: len([x for x in str(s).split(",") if x and x != claim["claim_id"]])
            )
            if "labeled_claims" in hit.columns
            else 0
        )
        hit = hit.assign(_extra=extra).sort_values(["_extra", "score"], ascending=[True, False])
        r = hit.iloc[0]
        rows.append(
            {
                "claim_id": claim["claim_id"],
                "claim_title": claim["title"],
                "stat_finding": claim["stat_finding"],
                "source": r.get("source"),
                "score": r.get("score"),
                "supports_claim": bool(r.get("supports_claim")),
                "excerpt": r.get("excerpt"),
            }
        )
    return pd.DataFrame(rows)


def division_of_labor() -> pd.DataFrame:
    """What RAG/LLM can corroborate vs what remains a statistical result."""
    return pd.DataFrame(
        [
            {
                "question": "Cultivar-specific GST windows",
                "answered_by": "Jones 2012 already in the prompt-bank (contextual retrieval)",
                "cannot_do": "Retrieving Jones does not independently validate the statistical slopes",
            },
            {
                "question": "Modest warming can help cool / below-window sites",
                "answered_by": "Literature already indexed in the prompt-bank",
                "cannot_do": "Not an independent test of the historical coefficients",
            },
            {
                "question": "Exceeding the window harms typicity (future SSPs)",
                "answered_by": "Mechanistic literature + LLM 2080 explanation language",
                "cannot_do": "LLM explanation frequency is not an empirical mechanism share; 2080 cannot be validated",
            },
            {
                "question": "Why reviewed-wine scores rose in 2001–2020",
                "answered_by": "Statistics (secular trend + composition)",
                "cannot_do": "Neither RAG nor the year term proves critic scoring drift",
            },
        ]
    )


def claim_support_summary(passages: pd.DataFrame) -> pd.DataFrame:
    """Retrieval relevance at k, not independent evidence strength."""
    rows: list[dict[str, Any]] = []
    for claim in CLAIMS:
        sub = passages.loc[passages["claim_id"].eq(claim["claim_id"])] if not passages.empty else passages
        n = int(len(sub))
        n_hit = int(sub["supports_claim"].sum()) if n and "supports_claim" in sub.columns else 0
        sources = sub["source"].dropna().astype(str) if n and "source" in sub.columns else pd.Series(dtype=str)
        n_src = int(sources.nunique()) if n else 0
        n_src_hit = int(sub.loc[sub["supports_claim"], "source"].nunique()) if n and n_hit else 0
        rows.append(
            {
                "claim_id": claim["claim_id"],
                "claim_title": claim["title"],
                "stat_finding": claim["stat_finding"],
                "n_retrieved": n,
                "n_supporting": n_hit,
                "n_unique_sources": n_src,
                "n_unique_supporting_sources": n_src_hit,
                "retrieval_relevance_at_k": float(n_hit / n) if n else 0.0,
                "support_rate": float(n_hit / n) if n else 0.0,
                "rag_role": "contextualizes estimated climate–quality relationships; not independent validation",
            }
        )
    return pd.DataFrame(rows)


def meteorologist_temperature_support(factors: pd.DataFrame) -> pd.DataFrame:
    """Frequency of temperature-related explanations in existing LLM outputs.

    These shares characterize model reasoning. They are not empirical estimates
    of how often each mechanism caused rating change.
    """
    if factors.empty:
        return pd.DataFrame(
            columns=["temperature_mechanism", "n_mentions", "mean_delta_rating", "share"]
        )
    col = "temperature_mechanism" if "temperature_mechanism" in factors.columns else "factor_mechanism"
    if col not in factors.columns:
        return pd.DataFrame(
            columns=["temperature_mechanism", "n_mentions", "mean_delta_rating", "share"]
        )
    src = factors.dropna(subset=[col]).copy()
    src = src.loc[src[col].astype(str).str.strip().ne("")]
    if src.empty:
        return pd.DataFrame(
            columns=["temperature_mechanism", "n_mentions", "mean_delta_rating", "share"]
        )
    w = pd.to_numeric(src.get("weight"), errors="coerce").fillna(1.0)
    src["_w"] = w
    total = float(src["_w"].sum())
    rows: list[dict[str, Any]] = []
    for name, grp in src.groupby(col, dropna=True):
        ww = grp["_w"]
        delta = pd.to_numeric(grp.get("delta_rating"), errors="coerce")
        rows.append(
            {
                "temperature_mechanism": str(name),
                "n_mentions": int(len(grp)),
                "mean_delta_rating": float(delta.mean()) if delta.notna().any() else float("nan"),
                "share": float(ww.sum() / total) if total else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values("n_mentions", ascending=False).reset_index(drop=True)
