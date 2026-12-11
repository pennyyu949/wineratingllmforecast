"""Meteorologist agent — LLM prediction with proof (0–100 scale)."""
from __future__ import annotations

import logging
from typing import Any

from config import (
    FUTURE_TARGET_YEARS,
    RATING_SCALE_MAX,
    RATING_SCALE_MIN,
    resolve_llm_model_key,
    resolve_meteorologist_model_keys,
)
from models import get_openai_client
from models.meteorologist_llm import call_meteorologist_llm
from models.prompts import build_meteorologist_prompt
from models.validation import (
    near_term_rating_warnings,
    normalize_meteorologist_result,
    validate_meteorologist_result,
)
from wineclimate.agents.meteorologist_log import log_meteorologist_prompt, log_meteorologist_reasoning
from wineclimate.agents.schemas.meteorologist import MeteorologistOutput
from wineclimate.agents.schemas.structurer import StructurerOutput
from wineclimate.data.world.align_future import align_future_to_catalog
from wineclimate.data.world.forecast_climate import climate_for_target_years
from wineclimate.data.world.catalog import is_validate_slice, load_validate_catalog
from wineclimate.data.world.loaders import load_future_climate
from wineclimate.prompt_bank import load_jones_maturity_json

logger = logging.getLogger(__name__)


def run_meteorologist(
    structurer: StructurerOutput | dict,
    *,
    ssp: str,
    target_years: list[int] | None = None,
    model_key: str | None = None,
    skip_experiment_gate: bool = False,
    rag_ablation: str | None = None,
) -> MeteorologistOutput:
    if isinstance(structurer, dict):
        structurer = StructurerOutput.model_validate(structurer)

    country = structurer.region.country
    province = structurer.region.province
    variety = structurer.variety
    if not is_validate_slice(country, province, variety):
        raise ValueError(f"Not a validate slice: {country}/{province}/{variety}")

    if not skip_experiment_gate:
        from wineclimate.experiment.slice_eligibility import require_experiment_eligible

        require_experiment_eligible(country, province, variety, ssp=ssp)
    elif not (
        structurer.meta.experiment_recommended
        if not isinstance(structurer, dict)
        else (structurer.get("meta") or {}).get("experiment_recommended", True)
    ):
        logger.warning(
            "Meteorologist running on slice not recommended for experiment (skip_experiment_gate=True)"
        )

    years = target_years or list(FUTURE_TARGET_YEARS)
    fut = align_future_to_catalog(load_future_climate(ssp))
    future_by_year = climate_for_target_years(country, province, ssp, years, future_df=fut)

    jones = load_jones_maturity_json()
    struct_dict = structurer.model_dump(mode="json")
    retrieval, use_static_prior_fallback = prepare_forecast_retrieval(
        struct_dict,
        ssp=ssp,
        rag_ablation=rag_ablation,
    )
    exclude_warming_harmful = rag_ablation == "no_warming_harmful_rag"
    excluded_passage_ids: list[str] = []
    if exclude_warming_harmful:
        for note in retrieval.consistency_notes:
            if str(note).startswith("excluded_warming_harmful_ids:"):
                excluded_passage_ids = [
                    x for x in str(note).split(":", 1)[1].split(",") if x.strip()
                ]
                break
    prompt = build_meteorologist_prompt(
        struct_dict,
        future_by_year,
        ssp=ssp,
        target_years=years,
        jones_maturity=jones,
        rating_min=RATING_SCALE_MIN,
        rating_max=RATING_SCALE_MAX,
        retrieval_bundle=retrieval.model_dump_for_prompt(),
        use_static_prior_fallback=use_static_prior_fallback,
    )
    retrieval_ids = retrieval.passage_ids()
    logger.info(
        "RAG pathways=%s n_passages=%s",
        retrieval.pathway_counts,
        len(retrieval.passages),
    )

    client = get_openai_client()
    model_keys = resolve_meteorologist_model_keys(model_key)
    raw: dict | None = None
    success_mk: str | None = None
    for mk in model_keys:
        logger.info("Meteorologist using model_key=%s", mk)
        log_meteorologist_prompt(logger, prompt, model_key=mk)
        raw = call_meteorologist_llm(
            client,
            prompt,
            years,
            model_key=mk,
            rating_min=RATING_SCALE_MIN,
            rating_max=RATING_SCALE_MAX,
            country=country,
            province=province,
            variety=variety,
        )
        if isinstance(raw, dict) and raw.get("predictions"):
            success_mk = mk
            if mk != model_keys[0]:
                logger.info("Meteorologist succeeded with fallback model %s", mk)
            break
        logger.warning("Meteorologist model %s returned no predictions", mk)

    if not isinstance(raw, dict):
        raise RuntimeError(
            "LLM did not return a JSON object. "
            f"Tried models: {', '.join(model_keys)}. "
            "Your gateway (OPENAI_BASE_URL) may return empty content for gpt-5 — "
            "set LLM_MODEL=gpt-4o in .env or METEOROLOGIST_FALLBACK_MODELS=gpt-4o,gemini-2.5-pro"
        )

    raw = normalize_meteorologist_result(
        raw,
        years,
        retrieval_ids=retrieval_ids,
        country=country,
        province=province,
        variety=variety,
        allow_catalog_fallback=True,
    )
    raw["ssp"] = ssp
    from wineclimate.experiment.variety_recommendations import apply_province_consensus_to_run

    raw = apply_province_consensus_to_run(
        raw,
        country=country,
        province=province,
        current_variety=variety,
    )
    from wineclimate.experiment.variety_recommendations import reconcile_variety_recommendation_if_poor

    raw = reconcile_variety_recommendation_if_poor(
        raw, country=country, province=province, variety=variety
    )
    from wineclimate.experiment.variety_recommendations import normalize_suitable_retain_recommendation

    raw = normalize_suitable_retain_recommendation(raw, current_variety=variety)
    ok, errs = validate_meteorologist_result(
        raw,
        years,
        retrieval_ids=retrieval_ids,
        yearly_series=struct_dict.get("yearly_series"),
    )
    anchor_warns = near_term_rating_warnings(raw, struct_dict.get("yearly_series"))
    if anchor_warns:
        logger.warning("Near-term rating anchor: %s", "; ".join(anchor_warns))
    raw["validation_ok"] = ok
    raw["validation_issues"] = list(errs)
    raw["rating_anchor_warnings"] = anchor_warns
    if not ok:
        logger.warning("Meteorologist validation issues: %s", errs)

    log_meteorologist_reasoning(logger, raw, ssp=ssp, model_key=success_mk)

    raw["country"] = country
    raw["province"] = province
    raw["variety"] = variety
    raw["retrieval"] = retrieval.model_dump(mode="json")
    if rag_ablation:
        raw["ablation"] = {
            "variant": rag_ablation,
            "excluded_passage_ids": excluded_passage_ids,
            "static_prior_fallback": use_static_prior_fallback,
        }
        if rag_ablation == "no_retrieval":
            raw["ablation"]["omitted_pathways"] = ["variety", "context", "geosim", "envsim"]
    return MeteorologistOutput.model_validate(raw)


def prepare_forecast_retrieval(
    structurer: dict[str, Any],
    *,
    ssp: str,
    rag_ablation: str | None,
) -> tuple[Any, bool]:
    """Return ``(bundle, use_static_prior_fallback)``.

    ``no_retrieval`` skips the index. Compact prompts must not refill that gap
    with prompt-bank literature.
    """
    if rag_ablation == "no_retrieval":
        from wineclimate.rag.retriever import empty_retrieval_bundle

        return empty_retrieval_bundle(), False
    if rag_ablation not in (None, "no_warming_harmful_rag"):
        raise ValueError(
            "rag_ablation must be None, 'no_warming_harmful_rag', or 'no_retrieval'; "
            f"got {rag_ablation!r}"
        )
    from wineclimate.rag import retriever as rag_retriever

    bundle = rag_retriever.retrieve_for_forecast(
        structurer,
        ssp=ssp,
        exclude_warming_harmful=rag_ablation == "no_warming_harmful_rag",
    )
    return bundle, True
