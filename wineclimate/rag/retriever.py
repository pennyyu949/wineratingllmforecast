"""Multi-pathway RAG retrieval for wine climate forecasting."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import numpy as np

from config import RAG_MAX_CHARS, RAG_TOP_K
from wineclimate.rag.literature_journals import CANDIDATE_JOURNALS
from wineclimate.rag.ssp_climate import ssp_literature_query_suffix, ssp_rag_query, ssp_scenario_label
from config import RAG_PROMPT_TOP_N
from wineclimate.rag.consistency import resolve_source_conflicts
from wineclimate.rag.prompt_integration import format_structured_retrieval_bundle, rank_and_select_for_prompt
from wineclimate.rag.schemas import KnowledgePassage, RetrievalBundle
from wineclimate.rag.slice_index import ENVSIM_FEATURE_DIM, slice_feature_vector
from wineclimate.rag.store import RagIndex, build_index

logger = logging.getLogger(__name__)

RETRIEVAL_PATHWAYS = ("variety", "context", "geosim", "envsim")


def empty_retrieval_bundle() -> RetrievalBundle:
    """No-retrieval ablation: omit every pathway and do not search the index."""
    return RetrievalBundle(
        passages=[],
        query_summary="ablation_no_retrieval",
        pathway_counts={pathway: 0 for pathway in RETRIEVAL_PATHWAYS},
        consistency_notes=[
            "ablation: omitted all passages from variety, context, geosim, and envsim; "
            "static prior fallback disabled"
        ],
    )


@lru_cache(maxsize=1)
def get_rag_index() -> RagIndex:
    return build_index(rebuild=False)


def _query_lat_lon(structurer: dict[str, Any]) -> tuple[float | None, float | None]:
    region = structurer.get("region") or {}
    lat, lon = region.get("lat"), region.get("lon")
    if lat is None or lon is None:
        from utils.winemag_geo_centroids import province_centroid

        coord = province_centroid(
            str(region.get("country", "")),
            str(region.get("province", "")),
        )
        if coord:
            return coord[0], coord[1]
        return None, None
    try:
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None, None


def _query_vector_from_structurer(structurer: dict[str, Any]) -> np.ndarray:
    region = structurer.get("region") or {}
    country = str(region.get("country", ""))
    province = str(region.get("province", ""))
    rows = structurer.get("yearly_series") or []
    if not rows:
        return np.zeros(ENVSIM_FEATURE_DIM, dtype=float)
    import pandas as pd

    yearly_df = pd.DataFrame(rows)
    trends = structurer.get("trends") or {}
    terroir = structurer.get("terroir") or {}
    elev = terroir.get("elevation_m")
    return slice_feature_vector(
        country,
        province,
        yearly_df,
        trends,
        elevation_m=float(elev) if elev is not None else None,
    )


def _variety_query(structurer: dict[str, Any], ssp: str) -> str:
    """Calibration: cultivar maturity windows and compatible growing conditions."""
    region = structurer.get("region") or {}
    trends = structurer.get("trends") or {}
    return (
        f"{structurer.get('variety')} wine grape {region.get('country')} {region.get('province')} "
        f"compatible growing conditions calibration maturity groupings Jones premium window "
        f"rating trend {trends.get('rating')} temperature {trends.get('gs_temp')} "
        f"precipitation {trends.get('gs_prec')} {ssp}"
    )


def _context_query(structurer: dict[str, Any], ssp: str) -> str:
    """Context: equations and mechanisms valid under local climate and soil/terroir."""
    region = structurer.get("region") or {}
    lat, lon = region.get("lat"), region.get("lon")
    terroir = structurer.get("terroir") or {}
    alt_m = terroir.get("elevation_m")
    yearly = structurer.get("yearly_series") or []
    tail = yearly[-3:] if yearly else []
    climate_bits = []
    for y in tail:
        climate_bits.append(
            f"{y.get('year')}: T{y.get('gs_mean_temp_c')} P{y.get('gs_total_prec_mm')} "
            f"S{y.get('gs_mean_rsds_wm2')} H{y.get('gs_mean_huss_kgkg')}"
        )
    return (
        f"wine region {region.get('country')} {region.get('province')} {ssp} "
        f"{ssp_scenario_label(ssp)} {ssp_literature_query_suffix(ssp)} "
        f"lat {lat} lon {lon} elevation {alt_m} m local climate soil terroir suitability growing season "
        f"equations valid under regional conditions water holding topography "
        f"climate change adaptation {' '.join(climate_bits)}"
    )


def _geosim_literature_query(structurer: dict[str, Any], ssp: str) -> str:
    region = structurer.get("region") or {}
    variety = str(structurer.get("variety", ""))
    country = str(region.get("country", ""))
    province = str(region.get("province", ""))
    journals = " ".join(f'"{j}"' for j in CANDIDATE_JOURNALS)
    return (
        f"wine viticulture {variety} {country} {province} study site regional "
        f"climate projection {ssp} {ssp_scenario_label(ssp)} "
        f"grape growing season temperature precipitation scientific study {journals}"
    )


def _trim_to_char_budget(passages: list[KnowledgePassage], max_chars: int) -> list[KnowledgePassage]:
    out: list[KnowledgePassage] = []
    used = 0
    for p in passages:
        block = len(p.content) + len(p.source) + 40
        if used + block > max_chars and out:
            break
        out.append(p)
        used += block
    return out


def retrieve_for_forecast(
    structurer: dict[str, Any],
    *,
    ssp: str = "ssp126",
    top_k_per_pathway: int | None = None,
    max_chars: int | None = None,
    exclude_warming_harmful: bool = False,
) -> RetrievalBundle:
    """Retrieve grounded knowledge for Meteorologist prompt."""
    top_k = top_k_per_pathway or RAG_TOP_K
    budget = max_chars or RAG_MAX_CHARS

    try:
        index = get_rag_index()
    except FileNotFoundError:
        logger.warning("RAG index missing; run scripts/build_rag_index.py")
        return RetrievalBundle(query_summary="index_missing")

    region = structurer.get("region") or {}
    country = str(region.get("country", ""))
    province = str(region.get("province", ""))
    variety = str(structurer.get("variety", ""))
    slice_key = (country, province, variety)
    lat, lon = _query_lat_lon(structurer)
    qvec = _query_vector_from_structurer(structurer)

    candidates: list[KnowledgePassage] = []
    candidates.extend(
        index.search(_variety_query(structurer, ssp), pathway="variety", top_k=top_k)
    )
    candidates.extend(
        index.search(_context_query(structurer, ssp), pathway="context", top_k=top_k)
    )
    candidates.extend(
        index.search(
            ssp_rag_query(structurer, ssp=ssp),
            pathway="context",
            top_k=max(2, top_k),
        )
    )

    if lat is not None and lon is not None:
        candidates.extend(
            index.search_geosim(
                lat,
                lon,
                query=_geosim_literature_query(structurer, ssp),
                top_k=max(2, top_k),
            )
        )

    candidates.extend(
        index.search_envsim(qvec, exclude_slice_key=slice_key, top_k=top_k)
    )

    fused, consistency_notes = resolve_source_conflicts(candidates)
    excluded_warming_harmful: list[str] = []
    if exclude_warming_harmful:
        from wineclimate.rag.warming_harmful_filter import partition_warming_harmful_passages

        fused, dropped = partition_warming_harmful_passages(fused)
        excluded_warming_harmful = [p.id for p in dropped]
        if dropped:
            consistency_notes = list(consistency_notes) + [
                f"ablation: excluded {len(dropped)} warming-harmful passage(s): "
                + ", ".join(excluded_warming_harmful[:6])
                + (" …" if len(dropped) > 6 else "")
            ]
            logger.info(
                "RAG ablation exclude_warming_harmful: dropped %s ids=%s",
                len(dropped),
                excluded_warming_harmful,
            )

    selected = rank_and_select_for_prompt(fused, top_n=RAG_PROMPT_TOP_N)
    if exclude_warming_harmful:
        from wineclimate.rag.warming_harmful_filter import (
            is_warming_harmful_passage,
            partition_warming_harmful_passages,
        )

        selected, dropped_selected = partition_warming_harmful_passages(selected)
        if dropped_selected:
            excluded_warming_harmful.extend(p.id for p in dropped_selected)
            used_ids = {p.id for p in selected}
            for candidate in rank_and_select_for_prompt(fused, top_n=len(fused)):
                if candidate.id in used_ids:
                    continue
                if is_warming_harmful_passage(candidate):
                    excluded_warming_harmful.append(candidate.id)
                    continue
                selected.append(candidate)
                used_ids.add(candidate.id)
                if len(selected) >= RAG_PROMPT_TOP_N:
                    break
        excluded_warming_harmful = sorted(set(excluded_warming_harmful))
    selected = _trim_to_char_budget(selected, budget)

    counts: dict[str, int] = {}
    for p in selected:
        counts[p.pathway] = counts.get(p.pathway, 0) + 1

    summary = (
        f"{variety} @ {country}/{province} ({ssp}); "
        f"top_{len(selected)}_of_{len(fused)}_after_filter"
    )
    if exclude_warming_harmful:
        summary += f"; ablation_no_warming_harmful_excluded={len(excluded_warming_harmful)}"
    logger.info(
        "RAG prompt integration: %s pathways=%s composite_top=%s ids=%s",
        summary,
        counts,
        [round(p.composite_score or 0, 3) for p in selected],
        [p.id for p in selected],
    )
    bundle = RetrievalBundle(
        passages=selected,
        query_summary=summary,
        pathway_counts=counts,
        consistency_notes=consistency_notes,
    )
    if exclude_warming_harmful:
        bundle = bundle.model_copy(
            update={
                "consistency_notes": list(bundle.consistency_notes)
                + [f"excluded_warming_harmful_ids:{','.join(excluded_warming_harmful)}"]
            }
        )
    return bundle


def format_retrieval_bundle(bundle: RetrievalBundle) -> str:
    return format_structured_retrieval_bundle(bundle)
