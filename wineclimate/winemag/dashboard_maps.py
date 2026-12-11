"""Plotly world maps for the batch prediction dashboard."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.winemag_geo_centroids import province_centroid
from utils.winemag_map import (
    _rgba_to_hex,
    _variety_colors,
    build_world_map_plotly,
    plotly_chart_config,
)
from utils.winemag_variety_labels import variety_display_label, variety_group_key
from utils.winery_geo import marker_size
from wineclimate.ssp_labels import ssp_display_name
from wineclimate.winemag.dashboard_artifacts import (
    default_artifacts_dir,
    load_artifact,
    load_artifact_for_slice,
)

from wineclimate.experiment.suitability_thresholds import (
    SUITABILITY_MARGINAL_MIN,
    SUITABILITY_SUITABLE_MIN,
    is_actionable_2080_alternative,
)

STATUS_LABELS = {
    "suitable": "Still suitable (≥0.55)",
    "marginal": "Marginal (0.40–0.55)",
    "poor": "Poor for original variety (<0.40)",
    "no_data": "No 2080 prediction",
}

STATUS_COLORS = {
    "suitable": "#2d8659",
    "marginal": "#d4a017",
    "poor": "#c0392b",
    "no_data": "#9aa0a6",
}

# Visual-only lat/lon nudges for dashboard maps (province centroids otherwise stack).
# Keys: (country, province, variety) → (Δlat°, Δlon°).
DASHBOARD_MAP_DISPLAY_OFFSETS: dict[tuple[str, str, str], tuple[float, float]] = {
    ("US", "California", "Barbera"): (0.22, 0.28),
    ("US", "California", "Petit Verdot"): (0.14, -0.32),
    ("US", "California", "Mourvèdre"): (-0.26, -0.22),
    ("US", "California", "Meritage"): (-0.18, 0.34),
    ("US", "Washington", "Syrah"): (0.20, 0.24),
    ("US", "Washington", "Rhône-style Red Blend"): (-0.22, -0.26),
}


def apply_dashboard_map_offsets(geo: pd.DataFrame) -> pd.DataFrame:
    """Shift map marker positions for demonstration when slices share a province centroid."""
    if geo.empty or "lat" not in geo.columns or "lon" not in geo.columns:
        return geo
    out = geo.copy()
    for i, row in out.iterrows():
        key = (
            str(row.get("country", "")).strip(),
            str(row.get("province", "")).strip(),
            str(row.get("variety", "")).strip(),
        )
        delta = DASHBOARD_MAP_DISPLAY_OFFSETS.get(key)
        if not delta:
            continue
        dlat, dlon = delta
        out.at[i, "lat"] = float(row["lat"]) + dlat
        out.at[i, "lon"] = float(row["lon"]) + dlon
    return out


def catalog_geo_frame(idx: pd.DataFrame) -> pd.DataFrame:
    """Attach lat/lon; alias province → region for map helpers."""
    rows: list[dict[str, Any]] = []
    for _, row in idx.iterrows():
        c, p, v = str(row["country"]), str(row["province"]), str(row["variety"])
        coord = province_centroid(c, p)
        if coord is None:
            continue
        lat, lon = coord
        rows.append(
            {
                "country": c,
                "province": p,
                "region": p,
                "variety": v,
                "n_samples": int(row.get("n_samples", 0)),
                "has_artifact": bool(row.get("has_artifact")),
                "lat": lat,
                "lon": lon,
            }
        )
    return apply_dashboard_map_offsets(pd.DataFrame(rows))


def _marker_sizes(n_samples: pd.Series) -> list[float]:
    return [
        marker_size(int(n), min_s=7.0, max_s=22.0, calibrate_at_n=1500)
        for n in n_samples.astype(int)
    ]


def classify_original_variety_2080(
    growth_suitability: float | None,
    *,
    current_variety: str,
    alt_variety: str | None = None,
    alt_score: float | None = None,
    no_distinct_alternative: bool = False,
) -> str:
    """Discrete status for whether the validate variety remains viable at 2080."""
    if growth_suitability is None:
        return "no_data"
    gs = float(growth_suitability)
    if gs >= SUITABILITY_SUITABLE_MIN:
        if is_actionable_2080_alternative(
            gs,
            current_variety,
            alt_variety,
            alt_score,
            no_distinct_alternative=no_distinct_alternative,
        ):
            return "marginal"
        return "suitable"
    if gs >= SUITABILITY_MARGINAL_MIN:
        return "marginal"
    return "poor"


def metrics_2080_from_artifact(artifact: dict[str, Any], ssp: str) -> dict[str, Any]:
    """2080 growth_suitability and top alternative recommendation for one SSP run."""
    from wineclimate.winemag.rating_aggregate import build_prediction_intervals

    out: dict[str, Any] = {
        "growth_suitability_2080": None,
        "predicted_rating_2080": None,
        "alt_variety": None,
        "alt_score": None,
        "alt_rationale": None,
    }
    for row in build_prediction_intervals(artifact.get("meteorologist_runs") or []):
        if str(row.get("ssp", "")) != ssp or int(row.get("year", 0)) != 2080:
            continue
        if row.get("rating_mean") is not None:
            out["predicted_rating_2080"] = float(row["rating_mean"])
        if row.get("suitability_mean") is not None:
            out["growth_suitability_2080"] = float(row["suitability_mean"])
        elif row.get("suitability_p50") is not None:
            out["growth_suitability_2080"] = float(row["suitability_p50"])
        break
    for run in artifact.get("meteorologist_runs") or []:
        if not isinstance(run, dict) or str(run.get("ssp", "")) != ssp:
            continue
        recs = run.get("variety_recommendations_2080") or []
        if recs and isinstance(recs[0], dict):
            top = recs[0]
            raw_alt = str(top.get("variety") or top.get("name") or "").strip() or None
            no_distinct = bool(top.get("no_distinct_alternative"))
            gs = out["growth_suitability_2080"]
            structurer = artifact.get("structurer") if isinstance(artifact.get("structurer"), dict) else {}
            region = structurer.get("region") if isinstance(structurer.get("region"), dict) else {}
            current = str(
                structurer.get("variety") or artifact.get("variety") or region.get("variety") or ""
            ).strip()
            from wineclimate.experiment.variety_recommendations import effective_alt_variety_display

            alt_s = float(top["suitability_score"]) if top.get("suitability_score") is not None else None
            out["alt_variety"] = effective_alt_variety_display(
                current,
                raw_alt,
                gs,
                alt_score=alt_s,
                no_distinct_alternative=no_distinct,
            )
            out["alt_variety_raw"] = raw_alt
            out["no_distinct_alternative"] = no_distinct
            if top.get("suitability_score") is not None:
                out["alt_score"] = float(top["suitability_score"])
            out["alt_rationale"] = str(top.get("rationale") or "")[:240]
        break
    return out


def slice_scenario_variety_weights_from_artifact(
    artifact: dict[str, Any],
    ssp: str,
    *,
    current_variety: str,
) -> dict[str, float]:
    """Run-fraction weights for each recommended variety (Sankey / variety_result §4)."""
    from wineclimate.experiment.variety_recommendations import (
        is_non_red_variety,
        top_recommended_variety,
    )

    current_label = variety_display_label(str(current_variety))
    votes: Counter[str] = Counter()
    for run in artifact.get("meteorologist_runs") or []:
        if not isinstance(run, dict) or str(run.get("ssp", "")) != ssp:
            continue
        top = top_recommended_variety(run)
        if not top or is_non_red_variety(top):
            continue
        votes[variety_display_label(top)] += 1
    if not votes:
        return {current_label: 1.0}
    total = float(sum(votes.values()))
    return {label: count / total for label, count in votes.items()}


def slice_recommended_variety_2080_from_artifact(
    artifact: dict[str, Any],
    ssp: str,
    *,
    current_variety: str,
) -> str:
    """Plurality top recommendation across meteorologist runs."""
    weights = slice_scenario_variety_weights_from_artifact(
        artifact,
        ssp,
        current_variety=current_variety,
    )
    return max(weights.items(), key=lambda item: item[1])[0]


def suitability_2080_geo_frame(
    idx: pd.DataFrame,
    *,
    base: Path | None = None,
    ssp: str = "ssp585",
) -> pd.DataFrame:
    """One row per geocoded slice with 2080 suitability status (requires artifacts)."""
    root = base or default_artifacts_dir()
    geo = catalog_geo_frame(idx)
    if geo.empty:
        return geo.assign(
            ssp=ssp,
            growth_suitability_2080=pd.NA,
            predicted_rating_2080=pd.NA,
            alt_variety_2080=pd.NA,
            alt_score_2080=pd.NA,
            recommended_variety_2080=pd.NA,
            status_2080="no_data",
            status_label=STATUS_LABELS["no_data"],
        )

    statuses: list[str] = []
    gs_vals: list[float | None] = []
    ratings: list[float | None] = []
    alt_vars: list[str | None] = []
    alt_scores: list[float | None] = []
    recommended_vars: list[str | None] = []

    for _, row in geo.iterrows():
        c, p, v = row["country"], row["province"], row["variety"]
        art = load_artifact_for_slice(c, p, v, base=root)
        if art is None:
            path = row.get("artifact_path")
            if path and Path(str(path)).is_file():
                art = load_artifact(path)
        if art is None:
            statuses.append("no_data")
            gs_vals.append(None)
            ratings.append(None)
            alt_vars.append(None)
            alt_scores.append(None)
            recommended_vars.append(None)
            continue
        m = metrics_2080_from_artifact(art, ssp)
        gs = m["growth_suitability_2080"]
        current_label = variety_display_label(str(v))
        recommended_label = slice_recommended_variety_2080_from_artifact(
            art,
            ssp,
            current_variety=str(v),
        )
        status = classify_original_variety_2080(
            gs,
            current_variety=v,
            alt_variety=m["alt_variety"],
            alt_score=m["alt_score"],
            no_distinct_alternative=bool(m.get("no_distinct_alternative")),
        )
        statuses.append(status)
        gs_vals.append(gs)
        ratings.append(m["predicted_rating_2080"])
        alt_vars.append(m["alt_variety"])
        alt_scores.append(m["alt_score"])
        recommended_vars.append(recommended_label)

    out = geo.copy()
    out["ssp"] = ssp
    out["growth_suitability_2080"] = gs_vals
    out["predicted_rating_2080"] = ratings
    out["alt_variety_2080"] = alt_vars
    out["alt_score_2080"] = alt_scores
    out["recommended_variety_2080"] = recommended_vars
    out["status_2080"] = statuses
    out["status_label"] = out["status_2080"].map(STATUS_LABELS)
    return out


def _apply_world_geo(fig: go.Figure, *, row: int = 1, col: int = 1) -> None:
    fig.update_geos(
        projection_type="natural earth",
        showland=True,
        landcolor="#f2f0e8",
        showocean=True,
        oceancolor="#d8e8f4",
        showcountries=True,
        countrycolor="#999999",
        countrywidth=0.4,
        showlakes=True,
        lakecolor="#d8e8f4",
        row=row,
        col=col,
    )


def build_global_catalog_map(
    geo: pd.DataFrame,
    *,
    height: int = 520,
    title: str | None = None,
) -> go.Figure:
    """World map of all validate slices colored by current variety."""
    if geo.empty:
        fig = go.Figure()
        fig.update_layout(height=height)
        fig.add_annotation(text="No geocoded slices", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    g = geo.rename(columns={"province": "region"}) if "region" not in geo.columns else geo
    color_keys = [variety_group_key(str(v)) for v in g["variety"]]
    built = build_world_map_plotly(
        g,
        selected_country="",
        selected_region="",
        selected_variety="",
        height=height,
        chart_title=title
        or "Validate catalog — global slice coverage (province centroids, color = variety)",
        variety_color_keys=color_keys,
    )
    assert built is not None
    built.update_geos(fitbounds="locations")
    return built


def build_suitability_before_after_figure(
    geo: pd.DataFrame,
    suit: pd.DataFrame,
    *,
    ssp: str,
    height: int = 560,
) -> go.Figure:
    """
    Side-by-side world maps: current validate varieties (before) vs 2080 suitability (after).
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "geo"}, {"type": "geo"}]],
        subplot_titles=(
            "Before — current validate variety",
            f"After — 2080 growth suitability ({ssp_display_name(ssp)}) for original variety",
        ),
        horizontal_spacing=0.04,
    )

    if geo.empty:
        fig.update_layout(height=height, margin=dict(l=0, r=0, t=56, b=0))
        return fig

    # Before: one trace per variety
    sizes_before = np.array(_marker_sizes(geo["n_samples"]), dtype=float)
    color_keys = [variety_group_key(str(v)) for v in geo["variety"]]
    vcolors = _variety_colors(color_keys)
    vhex = {k: _rgba_to_hex(vcolors[k]) for k in vcolors}
    for v in sorted(geo["variety"].unique()):
        sub = geo.loc[geo["variety"].eq(v)]
        if sub.empty:
            continue
        ck = variety_group_key(str(v))
        fig.add_trace(
            go.Scattergeo(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers",
                name=variety_display_label(v),
                legendgroup=f"var_{ck}",
                marker=dict(
                    size=sizes_before[geo.index.get_indexer(sub.index)],
                    color=vhex.get(ck, "#666666"),
                    line=dict(width=0.4, color="#333"),
                    opacity=0.85,
                ),
                customdata=_stack_slice_hover(sub),
                hovertemplate=(
                    "<b>%{customdata[1]}</b><br>%{customdata[0]}<br>"
                    "Variety: %{customdata[2]}<br>Samples: %{customdata[3]}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    # After: one trace per status
    if not suit.empty:
        sizes_after = np.array(_marker_sizes(suit["n_samples"]), dtype=float)
        for status in ("suitable", "marginal", "poor", "no_data"):
            sub = suit.loc[suit["status_2080"].eq(status)]
            if sub.empty:
                continue
            fig.add_trace(
                go.Scattergeo(
                    lat=sub["lat"],
                    lon=sub["lon"],
                    mode="markers",
                    name=STATUS_LABELS[status],
                    legendgroup=f"st_{status}",
                    marker=dict(
                        size=sizes_after[suit.index.get_indexer(sub.index)],
                        color=STATUS_COLORS[status],
                        line=dict(width=0.5, color="#333"),
                    ),
                    customdata=_stack_suitability_hover(sub),
                    hovertemplate=(
                        "<b>%{customdata[1]}</b><br>%{customdata[0]}<br>"
                        "Variety: %{customdata[2]}<br>"
                        "2080 suitability: %{customdata[3]}<br>"
                        "Rating 2080: %{customdata[4]}<br>"
                        "Alt. variety: %{customdata[5]}<extra></extra>"
                    ),
                    showlegend=True,
                ),
                row=1,
                col=2,
            )

    _apply_world_geo(fig, row=1, col=1)
    _apply_world_geo(fig, row=1, col=2)
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=72, b=0),
        legend=dict(orientation="h", yanchor="top", y=-0.02, x=0.5, xanchor="center"),
        title=dict(
            text=(
                f"Original variety viability at 2080 — {ssp_display_name(ssp)} "
                f"(green ≥{SUITABILITY_SUITABLE_MIN}, amber {SUITABILITY_MARGINAL_MIN}–"
                f"{SUITABILITY_SUITABLE_MIN}, red <{SUITABILITY_MARGINAL_MIN})"
            ),
            x=0.5,
            xanchor="center",
        ),
    )
    return fig


def _stack_slice_hover(sub: pd.DataFrame) -> np.ndarray:
    return np.stack(
        [
            sub["country"].astype(str),
            sub["province"].astype(str),
            sub["variety"].astype(str).map(variety_display_label),
            sub["n_samples"].astype(int),
        ],
        axis=-1,
    )


def _stack_suitability_hover(sub: pd.DataFrame) -> np.ndarray:
    gs = sub["growth_suitability_2080"].apply(lambda x: f"{x:.2f}" if x is not None and pd.notna(x) else "—")
    rt = sub["predicted_rating_2080"].apply(lambda x: f"{x:.1f}" if x is not None and pd.notna(x) else "—")
    alt = sub.apply(
        lambda r: (
            variety_display_label(str(r["alt_variety_2080"]))
            if pd.notna(r.get("alt_variety_2080")) and str(r.get("alt_variety_2080") or "").strip()
            else "—"
        ),
        axis=1,
    )
    return np.stack(
        [
            sub["country"].astype(str),
            sub["province"].astype(str),
            sub["variety"].astype(str).map(variety_display_label),
            gs.astype(str),
            rt.astype(str),
            alt.astype(str),
        ],
        axis=-1,
    )


__all__ = [
    "STATUS_COLORS",
    "STATUS_LABELS",
    "DASHBOARD_MAP_DISPLAY_OFFSETS",
    "apply_dashboard_map_offsets",
    "build_global_catalog_map",
    "build_suitability_before_after_figure",
    "catalog_geo_frame",
    "classify_original_variety_2080",
    "metrics_2080_from_artifact",
    "plotly_chart_config",
    "suitability_2080_geo_frame",
]
