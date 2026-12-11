"""
Load and merge LLM prediction CSVs from results/ across multiple models.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd

from config import LLM_MODELS, PREPROCESSED_DIRS, PROMPT_TECHNIQUES


def region_path_slug(region_name: str) -> str:
    return region_name.lower().replace(" ", "_").replace("-", "_")


def iter_llm_prediction_bases(results_region_parent: Path, model_key: str) -> List[Path]:
    """
    Ordered list of result directories for one model under results/<slug>/.

    Prefers newest ``llm_predictions_{model}_YYYYMMDD`` (by date suffix), then legacy
    ``llm_predictions_{model}`` without date.
    """
    if not results_region_parent.is_dir():
        return []
    prefix = f"llm_predictions_{model_key}_"
    dated: List[tuple[int, Path]] = []
    for p in results_region_parent.iterdir():
        if not p.is_dir() or not p.name.startswith(prefix):
            continue
        suf = p.name[len(prefix) :]
        if len(suf) == 8 and suf.isdigit():
            dated.append((int(suf), p))
    dated.sort(key=lambda x: x[0], reverse=True)
    out: List[Path] = [p for _, p in dated]
    legacy = results_region_parent / f"llm_predictions_{model_key}"
    if legacy.is_dir() and legacy not in out:
        out.append(legacy)
    return out


def find_latest_llm_predictions_base(
    region_name: str,
    model_key: str,
    *,
    results_root: Optional[Path] = None,
) -> Optional[Path]:
    """Newest-dated (or legacy) directory that contains at least one predictions_*.csv."""
    slug = region_path_slug(region_name)
    parent = (results_root or Path("results")) / slug
    for base in iter_llm_prediction_bases(parent, model_key):
        if any(base.glob("predictions_*.csv")):
            return base
    return None


def find_predictions_all_scenarios_path(
    region_name: str,
    model_key: str,
    prompt_technique: str,
    *,
    results_root: Optional[Path] = None,
) -> Optional[Path]:
    """
    Locate predictions_all_scenarios CSV for a region + model + prompt.
    Tries dated dirs ``llm_predictions_{model}_YYYYMMDD`` (newest first), then legacy
    ``llm_predictions_{model}/``.
    """
    slug = region_path_slug(region_name)
    parent = (results_root or Path("results")) / slug
    candidates_names = [
        f"predictions_all_scenarios_{model_key}_{prompt_technique}.csv",
        f"predictions_all_scenarios_{prompt_technique}.csv",
        f"predictions_all_scenarios_{model_key}.csv",
        "predictions_all_scenarios.csv",
    ]
    for base in iter_llm_prediction_bases(parent, model_key):
        for name in candidates_names:
            c = base / name
            if c.is_file():
                return c
    return None


def normalize_ssp_key(raw: object) -> Optional[str]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).lower()
    for key in ("ssp126", "ssp245", "ssp585"):
        if key in s:
            return key
    return None


def load_predictions_all_scenarios(
    region_name: str,
    model_key: str,
    prompt_technique: str,
) -> pd.DataFrame:
    path = find_predictions_all_scenarios_path(region_name, model_key, prompt_technique)
    if path is None:
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "Model" not in df.columns:
        df["Model"] = model_key
    df["model_key"] = model_key
    df["prompt_technique"] = prompt_technique
    df["ssp"] = df["SSP_scenario"].map(normalize_ssp_key)
    df = df.dropna(subset=["ssp"])
    # Ratings are on (0, 5]; zeros are invalid for visualization and pooling.
    if "Pred_rating" in df.columns:
        pr = pd.to_numeric(df["Pred_rating"], errors="coerce")
        df = df.loc[pr.notna() & (pr > 0)].copy()
    return df


def load_multi_model_predictions(
    region_name: str,
    prompt_technique: str,
    model_keys: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Concatenate prediction rows for all models that have a matching CSV.

    Columns include at least: Year, Grape_variety, Pred_rating, SSP_scenario, Model, ssp, model_key
    """
    keys = model_keys if model_keys is not None else list(LLM_MODELS.keys())
    parts: List[pd.DataFrame] = []
    for mk in keys:
        df = load_predictions_all_scenarios(region_name, mk, prompt_technique)
        if df.empty:
            continue
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def load_multi_model_all_prompts_predictions(
    region_name: str,
    model_keys: Optional[List[str]] = None,
    prompt_techniques: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Concatenate predictions for every prompt in ``prompt_techniques`` (default: all keys in
    ``PROMPT_TECHNIQUES``) and every model in ``model_keys`` (default: all ``LLM_MODELS``).
    Rows carry ``prompt_technique`` for downstream fusion.
    """
    prompts = (
        list(prompt_techniques)
        if prompt_techniques is not None
        else list(PROMPT_TECHNIQUES.keys())
    )
    parts: List[pd.DataFrame] = []
    for pt in prompts:
        df = load_multi_model_predictions(region_name, pt, model_keys)
        if df.empty:
            continue
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


_POOL_RATING_Q_COLS = ["Year", "ssp", "median", "q25", "q75", "n"]


def pred_rating_quantiles_by_year_ssp_pooled(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (Year, ssp), treat every row as one prediction (variety × model × prompt, etc.):
    ``median``, ``q25``, ``q75``, ``n`` over ``Pred_rating``.
    """
    if df.empty or "Pred_rating" not in df.columns:
        return pd.DataFrame(columns=_POOL_RATING_Q_COLS)
    pr = pd.to_numeric(df["Pred_rating"], errors="coerce")
    df = df.loc[pr.notna() & (pr > 0)]
    if df.empty:
        return pd.DataFrame(columns=_POOL_RATING_Q_COLS)
    return (
        df.groupby(["Year", "ssp"], as_index=False)["Pred_rating"]
        .agg(
            median="median",
            q25=lambda s: float(s.quantile(0.25)),
            q75=lambda s: float(s.quantile(0.75)),
            n="count",
        )
        .sort_values(["ssp", "Year"])
    )


def pred_rating_quantiles_by_year_ssp_model(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (Year, ssp, model), quantiles of ``Pred_rating`` over all rows for that model
    (typically variety × prompt replicates). Columns: ``model_key``, ``Model``, ``median``,
    ``q25``, ``q75``, ``n``.
    """
    if df.empty:
        return df
    pr = pd.to_numeric(df["Pred_rating"], errors="coerce")
    df = df.loc[pr.notna() & (pr > 0)]
    if df.empty:
        return pd.DataFrame()
    id_col = "model_key" if "model_key" in df.columns else "Model"
    g = (
        df.groupby(["Year", "ssp", id_col], as_index=False)["Pred_rating"]
        .agg(
            median="median",
            q25=lambda s: float(s.quantile(0.25)),
            q75=lambda s: float(s.quantile(0.75)),
            n="count",
        )
        .sort_values(["ssp", "Year", id_col])
    )
    if id_col == "model_key":
        g["Model"] = g["model_key"].astype(str)
    else:
        g["model_key"] = g["Model"].astype(str)
    return g


def mean_pred_by_model_year_ssp(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (Year, ssp, Model), average Pred_rating across Grape_variety (equal weight per variety).
    """
    if df.empty or "Pred_rating" not in df.columns:
        return df
    pr = pd.to_numeric(df["Pred_rating"], errors="coerce")
    df = df.loc[pr.notna() & (pr > 0)]
    if df.empty:
        return pd.DataFrame()
    g = (
        df.groupby(["Year", "ssp", "Model"], as_index=False)
        .agg(pred_mean=("Pred_rating", "mean"))
        .sort_values(["ssp", "Year"])
    )
    return g


def quantiles_across_models(agg: pd.DataFrame) -> pd.DataFrame:
    """Given mean_pred_by_model_year_ssp output, summarize across Model per (Year, ssp)."""
    if agg.empty:
        return agg

    out = (
        agg.groupby(["Year", "ssp"])["pred_mean"]
        .agg(
            median="median",
            q25=lambda s: float(s.quantile(0.25)),
            q75=lambda s: float(s.quantile(0.75)),
        )
        .reset_index()
        .sort_values(["ssp", "Year"])
    )
    return out


def _df_pick_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """First matching column, case-insensitive."""
    by_lower = {str(c).casefold(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if str(cand).casefold() in by_lower:
            return by_lower[str(cand).casefold()]
    return None


def load_regional_historical_wine_rows(
    region_name: str,
    end_year: int = 2022,
    ssp_for_file: str = "ssp245",
) -> pd.DataFrame:
    """
    Observed wine rows (one row per bottle/record) for Yr <= end_year.

    Used for per-record historical scatter plots (e.g. rating by year). Climate columns
    follow the regional ``wine_data_*_with_variety.csv`` schema.
    """
    from data.loaders import load_ssp_data

    if region_name not in PREPROCESSED_DIRS:
        raise KeyError(f"Unknown region {region_name!r}")
    p = Path(PREPROCESSED_DIRS[region_name])
    df = load_ssp_data(ssp_for_file, p)
    yr_c = _df_pick_column(df, ("Yr", "yr", "Year", "year"))
    rt_c = _df_pick_column(df, ("rating", "Rating"))
    if yr_c is None or rt_c is None:
        return pd.DataFrame()
    hist = df.rename(columns={yr_c: "Yr", rt_c: "rating"}).copy()
    hist["Yr"] = pd.to_numeric(hist["Yr"], errors="coerce")
    hist["rating"] = pd.to_numeric(hist["rating"], errors="coerce")
    # Observed wine ratings are on (0, 5]; zeros are placeholders / invalid, not real scores.
    hist = hist[
        (hist["Yr"] <= float(end_year)) & hist["rating"].notna() & (hist["rating"] > 0)
    ].copy()
    if hist.empty:
        return hist
    hist["region"] = region_name
    return hist


def load_regional_historical_rating_band(
    region_name: str,
    end_year: int = 2022,
    ssp_for_file: str = "ssp245",
) -> pd.DataFrame:
    """
    Observed rating distribution per calendar year (all rows in regional training CSV), Yr <= end_year.
    Returns columns: Year, median, q25, q75
    """
    from data.loaders import load_ssp_data

    if region_name not in PREPROCESSED_DIRS:
        raise KeyError(f"Unknown region {region_name!r}")
    p = Path(PREPROCESSED_DIRS[region_name])
    df = load_ssp_data(ssp_for_file, p)
    if "Yr" not in df.columns:
        raise ValueError("Expected Yr column in regional data")
    hist = df[df["Yr"] <= end_year].copy()
    hist["rating"] = pd.to_numeric(hist["rating"], errors="coerce")
    hist = hist[hist["rating"].notna() & (hist["rating"] > 0)]
    if hist.empty:
        return pd.DataFrame(columns=["Year", "median", "q25", "q75"])

    g = (
        hist.groupby("Yr")["rating"]
        .agg(
            median="median",
            q25=lambda s: float(s.quantile(0.25)),
            q75=lambda s: float(s.quantile(0.75)),
        )
        .reset_index()
        .rename(columns={"Yr": "Year"})
        .sort_values("Year")
    )
    return g
