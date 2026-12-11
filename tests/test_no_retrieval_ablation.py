"""No-retrieval arm omits all pathways and does not refill static literature."""
from __future__ import annotations

import pytest

from models.prompts import NO_RETRIEVAL_PROMPT, build_meteorologist_prompt
from wineclimate.agents.meteorologist_core import prepare_forecast_retrieval
from wineclimate.rag.retriever import RETRIEVAL_PATHWAYS


def _future_climate() -> dict:
    months = range(1, 13)
    return {
        "temperature": {m: 18.0 for m in months},
        "precipitation": {m: 0.0 for m in months},
        "wind": {m: 1.0 for m in months},
        "rsds": {m: 180.0 for m in months},
        "humidity": {m: 0.008 for m in months},
    }


def _structurer() -> dict:
    return {
        "region": {"country": "France", "province": "Bordeaux"},
        "variety": "Merlot",
        "yearly_series": [
            {
                "year": 2015,
                "rating_mean": 90.0,
                "n_samples": 12,
                "gs_mean_temp_c": 18.0,
                "gs_total_prec_mm": 300.0,
            }
        ],
        "trends": {},
    }


def _prompt(*, use_static_prior_fallback: bool) -> str:
    return build_meteorologist_prompt(
        _structurer(),
        {2030: _future_climate()},
        ssp="ssp245",
        target_years=[2030],
        jones_maturity={"cultivars": [{"name": "Merlot", "maturity_class": "mid"}]},
        retrieval_bundle={"passages": [], "consistency_notes": [], "pathway_counts": {}},
        use_static_prior_fallback=use_static_prior_fallback,
        province_variety_alignment="",
    )


def test_no_retrieval_skips_index(monkeypatch):
    def _forbidden(*_args, **_kwargs):
        raise AssertionError("no_retrieval must not query the RAG index")

    monkeypatch.setattr(
        "wineclimate.rag.retriever.retrieve_for_forecast",
        _forbidden,
    )
    bundle, use_static_prior = prepare_forecast_retrieval(
        _structurer(),
        ssp="ssp245",
        rag_ablation="no_retrieval",
    )
    assert use_static_prior is False
    assert bundle.passages == []
    assert bundle.query_summary == "ablation_no_retrieval"
    assert tuple(bundle.pathway_counts) == RETRIEVAL_PATHWAYS
    assert all(count == 0 for count in bundle.pathway_counts.values())


def test_no_retrieval_prompt_omits_static_prior(monkeypatch):
    sentinel = "STATIC_PRIOR_SENTINEL climate_change_and_wine ssp_scenarios_climate"

    def _prior(**_kwargs):
        return sentinel

    monkeypatch.setattr("models.prompts.build_meteorologist_prior_section", _prior)
    monkeypatch.setattr("models.prompts.build_prior_knowledge_section", _prior)

    withheld = _prompt(use_static_prior_fallback=False)
    assert sentinel not in withheld
    assert "use prior knowledge" not in withheld
    assert NO_RETRIEVAL_PROMPT in withheld
    assert "(No static prior.)" in withheld
    assert "History JSON" in withheld
    assert "Merlot" in withheld
    assert "2030:" in withheld

    filled = _prompt(use_static_prior_fallback=True)
    assert sentinel in filled
    assert "use prior knowledge" in filled
    assert NO_RETRIEVAL_PROMPT not in filled


def test_warming_ablation_still_retrieves(monkeypatch):
    seen: dict[str, bool] = {}

    def _fake(_struct, *, ssp, exclude_warming_harmful=False, **_kwargs):
        seen["ssp"] = ssp
        seen["exclude"] = exclude_warming_harmful
        from wineclimate.rag.schemas import RetrievalBundle

        return RetrievalBundle(query_summary="fake")

    monkeypatch.setattr("wineclimate.rag.retriever.retrieve_for_forecast", _fake)
    _bundle, use_static_prior = prepare_forecast_retrieval(
        _structurer(),
        ssp="ssp126",
        rag_ablation="no_warming_harmful_rag",
    )
    assert seen == {"ssp": "ssp126", "exclude": True}
    assert use_static_prior is True


def test_unknown_rag_ablation_rejected():
    with pytest.raises(ValueError, match="no_retrieval"):
        prepare_forecast_retrieval(_structurer(), ssp="ssp245", rag_ablation="none")
