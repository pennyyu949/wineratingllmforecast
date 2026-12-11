"""
Configuration constants for LLM-based wine rating prediction.
"""
import os
from pathlib import Path
from typing import Dict, List

# --- Repository layout (human-written docs, generated figures) ---
# See README.md for the full tree.
DOCS_DIR = Path("docs")
DOCS_METHODOLOGY = DOCS_DIR / "methodology"
DOCS_REPORTS = DOCS_DIR / "reports"
TABLES_DIR = DOCS_DIR / "tables"

OUTPUTS_DIR = Path("outputs")
OUTPUTS_DEMONSTRATION = OUTPUTS_DIR / "demonstration"
OUTPUTS_MAPS = OUTPUTS_DIR / "maps"
OUTPUTS_RAG_INDEX = OUTPUTS_DIR / "rag_index"

# RAG 
RAG_INDEX_DIR = Path(os.environ.get("RAG_INDEX_DIR", str(OUTPUTS_RAG_INDEX)))
RAG_EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "all-MiniLM-L6-v2")
# tfidf = no PyTorch/torchvision (recommended). sentence_transformers needs working torch stack.
RAG_EMBED_KIND = os.environ.get("RAG_EMBED_KIND", "tfidf").strip().lower()
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "3"))
RAG_MAX_CHARS = int(os.environ.get("RAG_MAX_CHARS", "2500"))
RAG_HYBRID_ALPHA = float(os.environ.get("RAG_HYBRID_ALPHA", "0.6"))
RAG_GEOSIM_SCALE_KM = float(os.environ.get("RAG_GEOSIM_SCALE_KM", "1500"))
# Attention fusion over multi-pathway top-k (scaled dot-product q·k / sqrt(d))
RAG_FUSION_ATTENTION_TEMP = float(os.environ.get("RAG_FUSION_ATTENTION_TEMP", "1.0"))
RAG_FUSION_RETRIEVAL_LOG_WEIGHT = float(os.environ.get("RAG_FUSION_RETRIEVAL_LOG_WEIGHT", "0.35"))
RAG_FUSION_PATHWAY_BALANCE = os.environ.get("RAG_FUSION_PATHWAY_BALANCE", "true").strip().lower() in (
    "1",
    "true",
    "yes",
)
# log1p(evidence_n) added to attention logits; conflicts resolved by larger N
RAG_FUSION_EVIDENCE_LOG_WEIGHT = float(os.environ.get("RAG_FUSION_EVIDENCE_LOG_WEIGHT", "0.25"))
# Structured prompt injection: composite rank then top-N passages
RAG_PROMPT_TOP_N = int(os.environ.get("RAG_PROMPT_TOP_N", "5"))
RAG_SCORE_W_SIMILARITY = float(os.environ.get("RAG_SCORE_W_SIMILARITY", "0.45"))
RAG_SCORE_W_RELIABILITY = float(os.environ.get("RAG_SCORE_W_RELIABILITY", "0.35"))
RAG_SCORE_W_PRIOR = float(os.environ.get("RAG_SCORE_W_PRIOR", "0.20"))

# SSP scenario mapping
SSP_SCENARIOS = {
    'ssp126': 'SSP1-2.6 (Low Carbon Pathway - Mild Climate Change)',
    'ssp245': 'SSP2-4.5 (Intermediate Pathway - Moderate Climate Change)',
    'ssp585': 'SSP5-8.5 (High Carbon Pathway - Severe Climate Change)'
}

# World pipeline: future prediction years (WineMag 0–100 scale)
DEFAULT_TARGET_YEARS = [2017, 2018, 2019, 2020, 2030, 2040, 2050, 2060, 2070, 2080]
FUTURE_TARGET_YEARS = list(DEFAULT_TARGET_YEARS)
# Minimum calendar year with rows in region_climate_future_*.csv (all target years are CSV knots).
FUTURE_CSV_KNOT_MIN_YEAR = 2017


def pre_csv_knot_climate_years() -> List[int]:
    """Target years whose GS climate is interpolated from history toward the first CSV knot (none when min=2017)."""
    return [y for y in FUTURE_TARGET_YEARS if y < FUTURE_CSV_KNOT_MIN_YEAR]


def bridge_forecast_years() -> List[int]:
    """Target years whose GS climate is interpolated strictly between two future-CSV knot years (none today)."""
    return []


def years_required_in_future_csv() -> List[int]:
    """Forecast target years that must exist in aligned future climate CSV."""
    return [y for y in FUTURE_TARGET_YEARS if y >= FUTURE_CSV_KNOT_MIN_YEAR]
RATING_SCALE_MIN = 0.0
RATING_SCALE_MAX = 100.0

SSP_SCENARIO_IDS = ("ssp126", "ssp245", "ssp585")

# CMIP6-style short labels (also in wineclimate.ssp_labels — keep in sync)
SSP_SCENARIO_DISPLAY: Dict[str, str] = {
    "ssp126": "SSP1-2.6",
    "ssp245": "SSP2-4.5",
    "ssp585": "SSP5-8.5",
}


def ssp_display_name(ssp: str) -> str:
    """Formal scenario label for dashboards (e.g. ``ssp126`` → ``SSP1-2.6``)."""
    key = str(ssp or "").strip().lower()
    return SSP_SCENARIO_DISPLAY.get(key, key)


DEFAULT_API_TOTAL_CONTEXT_TOKENS = 32_768
DEFAULT_LLM_MAX_COMPLETION_TOKENS = 16_384

# Strict blind validation: single run per SSP (point estimate; no multi-run p10/p90 band).
BLIND_VALIDATION_N_RUNS_DEFAULT = 1


def blind_validation_n_runs() -> int:
    """Runs per SSP for ``run_blind_validation`` (env ``BLIND_VALIDATION_N_RUNS`` overrides)."""
    raw = os.environ.get("BLIND_VALIDATION_N_RUNS", "").strip()
    if raw.isdigit():
        return max(1, int(raw))
    return BLIND_VALIDATION_N_RUNS_DEFAULT


LLM_MODELS = {
    'deepseek-v3.2': {
        'model_name': 'deepseek-ai/DeepSeek-V3.2-exp',
        'temperature': 0.3,
        'max_tokens': 3000, 
        'description': 'DeepSeek V3.2 Experimental'
    },
    'gemini-3-pro-preview': {
        'model_name': 'gemini-3-pro-preview',
        'temperature': 0.3,
        'max_tokens': 6000, 
        'description': 'Gemini 3 Pro Preview'
    },
    'gpt-5.2': {
        'model_name': 'gpt-5.2',
        'temperature': 0.3,
        'max_tokens': 3000,
        'description': 'GPT-5.2'
    },
    'gpt-4o': {
        'model_name': 'gpt-4o',
        'temperature': 0.3,
        'max_tokens': DEFAULT_LLM_MAX_COMPLETION_TOKENS,
        'context_window_tokens': 128_000,
        'max_prompt_tokens': 24_000,
        'api_total_context_tokens': DEFAULT_API_TOTAL_CONTEXT_TOKENS,
        'description': 'GPT-4o',
    },
    'gpt-5': {
        'model_name': 'gpt-5',
        'temperature': 0.3,
        'max_tokens': DEFAULT_LLM_MAX_COMPLETION_TOKENS,
        'context_window_tokens': 128_000,
        'max_prompt_tokens': 24_000,
        'api_total_context_tokens': DEFAULT_API_TOTAL_CONTEXT_TOKENS,
        'description': 'GPT-5'
    },
    # Moonshot OpenAI-compatible API: set OPENAI_BASE_URL (e.g. https://api.moonshot.cn/v1) + OPENAI_API_KEY
    'kimi-k2.5': {
        'model_name': 'kimi-k2.5',
        'temperature': 1.0,
        'max_tokens': 6000,
        'description': 'Kimi K2.5 (Moonshot)'
    },
}

DEFAULT_LLM_MODEL = "gpt-4o"

# Benchmark gate: reject LLM runs on slices with anomalies / low experiment_recommended.
EXPERIMENT_REQUIRE_RECOMMENDED = os.environ.get(
    "EXPERIMENT_REQUIRE_RECOMMENDED", "1"
).strip().lower() in ("1", "true", "yes")

# When RAG passages were retrieved, require >=1 proof evidence with type=retrieval.
REQUIRE_RETRIEVAL_EVIDENCE = os.environ.get("REQUIRE_RETRIEVAL_EVIDENCE", "1").strip().lower() in (
    "1",
    "true",
    "yes",
)

# Used when primary model returns empty content (common gpt-5 proxy bug).
METEOROLOGIST_MODEL_FALLBACKS: tuple[str, ...] = (
    "gpt-4o",
    "gpt-5.2",
    "gemini-3-pro-preview",
)


def resolve_llm_model_key(model_key: str | None = None) -> str:
    """CLI / env ``LLM_MODEL`` override, else ``DEFAULT_LLM_MODEL`` (gpt-4o)."""
    key = (model_key or os.environ.get("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()
    if key not in LLM_MODELS:
        raise ValueError(f"Unknown LLM model {key!r}; choose from: {', '.join(LLM_MODELS)}")
    return key


def resolve_meteorologist_model_keys(model_key: str | None = None) -> list[str]:
    """Primary model plus fallbacks (env ``METEOROLOGIST_FALLBACK_MODELS`` comma-separated)."""
    primary = resolve_llm_model_key(model_key)
    env = os.environ.get("METEOROLOGIST_FALLBACK_MODELS", "").strip()
    fallbacks = (
        [p.strip() for p in env.split(",") if p.strip()]
        if env
        else list(METEOROLOGIST_MODEL_FALLBACKS)
    )
    keys: list[str] = [primary]
    for fb in fallbacks:
        if fb in LLM_MODELS and fb not in keys:
            keys.append(fb)
    return keys

LLM_MODEL_FAMILY_CLUSTER: Dict[str, str] = {
    "gpt-4o": "GPT",
    "gpt-5": "GPT",
    "gpt-5.2": "GPT",
    "gemini-2.5-pro": "Gemini",
    "gemini-3-pro-preview": "Gemini",
    "deepseek-v3.2": "DeepSeek",
    "kimi-k2.5": "Kimi",
}


def llm_family_cluster_for_model_key(model_key: str) -> str:
    k = str(model_key).strip()
    return LLM_MODEL_FAMILY_CLUSTER.get(k, k)


PROMPT_TECHNIQUES = {
    'few-shot': {
        'name': 'Few-Shot Prompting',
        'description': 'Uses earliest 5 years as examples to guide predictions',
        'enabled': True
    },
    'meta-prompt': {
        'name': 'Meta-Prompting',
        'description': 'Uses meta-cognitive approach: LLM analyzes task and develops strategy before predicting',
        'enabled': False
    }
}

# Default prompt technique
DEFAULT_PROMPT_TECHNIQUE = 'few-shot'  # Options: 'few-shot', 'meta-prompt', or 'none'

# Legacy regional experiment settings (see legacy/config_regions.py)
from legacy.config_regions import (  # noqa: E402
    EXCLUDED_MACRO_REGIONS_FOR_OVERVIEW_PLOTS,
    LLM_GEO_SUBREGION_HINTS,
    NORTHERN_HEMISPHERE_REGIONS,
    PREPROCESSED_DIRS,
    REGION_TARGET_YEARS,
    SOUTHERN_HEMISPHERE_REGIONS,
)


def get_hemisphere_for_region(region_name: str) -> str:
    return SOUTHERN_HEMISPHERE_REGIONS.get(region_name, "northern")


def get_hemisphere_for_country(country: str) -> str:
    """Growing-season months by country (WineMag world pipeline)."""
    from wineclimate.data.world.hemisphere import hemisphere_for_country

    return hemisphere_for_country(country)


def get_target_years_for_region(region_name: str) -> List[int]:
    return REGION_TARGET_YEARS.get(region_name, DEFAULT_TARGET_YEARS)
