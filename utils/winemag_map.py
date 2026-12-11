"""World map for WineMag catalog slices (province centroids, color by variety)."""
from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.winemag_geo_centroids import province_centroid
from utils.winemag_variety_labels import variety_display_label, variety_group_key
from utils.winery_geo import marker_size

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


def _variety_color_key(variety: str) -> str:
    """Palette key (Shiraz/Syrah → Syrah); slice keys in ``geo`` stay unchanged."""
    return variety_group_key(str(variety or "").strip())


def _variety_colors(varieties: Iterable[str]) -> dict[str, tuple[float, float, float, float]]:
    uniq = sorted({str(v).strip() for v in varieties if str(v).strip()})
    palette = plt.colormaps["tab20"].colors
    return {v: palette[i % len(palette)] for i, v in enumerate(uniq)}


def _variety_colors_hex(varieties: Iterable[str]) -> dict[str, str]:
    colors = _variety_colors(varieties)
    return {k: _rgba_to_hex(colors[k]) for k in colors}


def _rgba_to_hex(rgba: tuple[float, ...]) -> str:
    r, g, b = int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)
    return f"#{r:02x}{g:02x}{b:02x}"


def _province_hover_label(country: str, region: str, region_display: str | None = None) -> str:
    """Province / region name for map hover (no ``Country —`` prefix)."""
    disp = str(region_display or "").strip()
    if disp:
        return disp
    reg = str(region or "").strip()
    c = str(country or "").strip()
    if c:
        pref = f"{c} — "
        if reg.startswith(pref):
            return reg[len(pref) :].strip()
    return reg


def _plotly_marker_sizes(n_samples: pd.Series, *, selected: pd.Series, factor_sel: float = 1.35) -> np.ndarray:
    base = np.array(
        [marker_size(int(n), min_s=8.0, max_s=28.0, calibrate_at_n=1500) for n in n_samples.astype(int)],
        dtype=float,
    )
    sel = selected.to_numpy(dtype=bool)
    out = base.copy()
    out[sel] *= factor_sel
    return out


def catalog_geo_frame(cat: pd.DataFrame, prep: pd.DataFrame) -> pd.DataFrame:
    """Attach lat/lon to each catalog slice using province centroids."""
    prov = (
        prep.groupby(["_country", "_reg"], sort=False)
        .agg(province=("province", "first"))
        .reset_index()
        .rename(columns={"_country": "country", "_reg": "region"})
    )
    out = cat.merge(prov, on=["country", "region"], how="left")
    lats: list[float] = []
    lons: list[float] = []
    for _, row in out.iterrows():
        coord = province_centroid(str(row["country"]), str(row.get("province") or ""))
        if coord is None:
            lats.append(np.nan)
            lons.append(np.nan)
            continue
        lat0, lon0 = coord
        lats.append(lat0)
        lons.append(lon0)
    out["lat"] = lats
    out["lon"] = lons
    return out.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def build_world_map_plotly(
    geo: pd.DataFrame,
    *,
    selected_country: str,
    selected_region: str,
    selected_variety: str,
    height: int = 520,
    chart_title: str | None = None,
    variety_color_keys: Iterable[str] | None = None,
) -> object:
    """Interactive world map (zoom / pan / hover). Returns None if plotly is not installed."""
    if not HAS_PLOTLY:
        return None
    if geo.empty:
        empty = go.Figure()
        empty.update_layout(height=height, margin=dict(l=0, r=0, t=40, b=0))
        empty.add_annotation(
            text="No geocoded catalog slices",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return empty

    color_keys = (
        list(variety_color_keys)
        if variety_color_keys is not None
        else [_variety_color_key(v) for v in geo["variety"]]
    )
    colors_hex = _variety_colors_hex(color_keys)
    sel = (
        geo["country"].eq(selected_country)
        & geo["region"].eq(selected_region)
        & geo["variety"].eq(selected_variety)
    )
    sizes = _plotly_marker_sizes(geo["n_samples"], selected=sel)
    show_country = not str(selected_country or "").strip()
    has_display = "region_display" in geo.columns

    def _slice_hover_customdata(sub: pd.DataFrame) -> np.ndarray:
        region_labels = [
            _province_hover_label(
                str(r["country"]),
                str(r["region"]),
                str(r["region_display"]) if has_display and pd.notna(r.get("region_display")) else None,
            )
            for _, r in sub.iterrows()
        ]
        stack = [
            sub["country"].astype(str),
            np.asarray(region_labels, dtype=object),
            sub["variety"].astype(str).map(variety_display_label),
            sub["n_samples"].astype(int),
        ]
        return np.stack(stack, axis=-1)

    if show_country:
        hover_tpl = (
            "<b>%{customdata[1]}</b><br>"
            "%{customdata[0]}<br>"
            "Variety: %{customdata[2]}<br>"
            "Samples: %{customdata[3]}<extra></extra>"
        )
        hover_tpl_sel = (
            "<b>%{customdata[1]}</b> (selected)<br>"
            "%{customdata[0]}<br>"
            "Variety: %{customdata[2]}<br>"
            "Samples: %{customdata[3]}<extra></extra>"
        )
    else:
        hover_tpl = (
            "<b>%{customdata[1]}</b><br>"
            "Variety: %{customdata[2]}<br>"
            "Samples: %{customdata[3]}<extra></extra>"
        )
        hover_tpl_sel = (
            "<b>%{customdata[1]}</b> (selected)<br>"
            "Variety: %{customdata[2]}<br>"
            "Samples: %{customdata[3]}<extra></extra>"
        )

    fig = go.Figure()
    for v in sorted(geo["variety"].unique()):
        mask = geo["variety"].eq(v)
        sub = geo.loc[mask]
        if sub.empty:
            continue
        idx = sub.index
        fig.add_trace(
            go.Scattergeo(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers",
                name=variety_display_label(v),
                legendgroup=variety_display_label(v),
                marker=dict(
                    size=sizes[geo.index.get_indexer(idx)],
                    color=colors_hex[_variety_color_key(v)],
                    line=dict(width=0.5, color="#333333"),
                ),
                showlegend=True,
                customdata=_slice_hover_customdata(sub),
                hovertemplate=hover_tpl,
            )
        )

    sel_sub = geo.loc[sel]
    if not sel_sub.empty:
        idx = sel_sub.index
        fig.add_trace(
            go.Scattergeo(
                lat=sel_sub["lat"],
                lon=sel_sub["lon"],
                mode="markers",
                name="Current selection",
                legendgroup="_sel",
                showlegend=False,
                marker=dict(
                    size=sizes[geo.index.get_indexer(idx)],
                    color=[colors_hex[_variety_color_key(str(v))] for v in sel_sub["variety"]],
                    line=dict(width=2.5, color="#111111"),
                ),
                customdata=_slice_hover_customdata(sel_sub),
                hovertemplate=hover_tpl_sel,
            )
        )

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
        fitbounds="locations",
    )
    default_title = (
        "Qualifying slices (province centroids) · same variety = same color · drag to pan, scroll to zoom"
    )
    fig.update_layout(
        title=chart_title if chart_title else default_title,
        height=height,
        margin=dict(l=0, r=0, t=48, b=120),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.32,
            xanchor="center",
            x=0.5,
            font=dict(size=10),
            itemsizing="constant",
            entrywidth=220,
            tracegroupgap=2,
        ),
        geo=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def build_sample_points_map_plotly(
    points: pd.DataFrame,
    *,
    selected_variety: str,
    selected_country: str = "",
    height: int = 480,
    chart_title: str | None = None,
    variety_color_keys: Iterable[str] | None = None,
) -> object:
    """
    One marker per WineMag row with LLM (or cached) coordinates.
    Expects columns: lat, lon, variety; optional winery, title, country, region.
    """
    if not HAS_PLOTLY:
        return None
    need = {"lat", "lon", "variety"}
    if points.empty or not need.issubset(points.columns):
        empty = go.Figure()
        empty.update_layout(height=height, margin=dict(l=0, r=0, t=40, b=0))
        empty.add_annotation(
            text="No sample-level coordinates to plot",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return empty

    geo = points.copy()
    geo["lat"] = pd.to_numeric(geo["lat"], errors="coerce")
    geo["lon"] = pd.to_numeric(geo["lon"], errors="coerce")
    geo = geo.dropna(subset=["lat", "lon"])
    if geo.empty:
        empty = go.Figure()
        empty.update_layout(height=height, margin=dict(l=0, r=0, t=40, b=0))
        empty.add_annotation(
            text="No valid lat/lon in sample points",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return empty

    color_keys = (
        list(variety_color_keys)
        if variety_color_keys is not None
        else [_variety_color_key(v) for v in geo["variety"]]
    )
    colors_hex = _variety_colors_hex(color_keys)
    sel_var = str(selected_variety).strip()
    show_country = not str(selected_country or "").strip()
    has_display = "region_display" in geo.columns

    fig = go.Figure()
    for v in sorted(geo["variety"].astype(str).unique()):
        sub = geo.loc[geo["variety"].astype(str).eq(v)]
        if sub.empty:
            continue
        is_sel = v == sel_var
        winery = sub["winery"].fillna("").astype(str) if "winery" in sub.columns else pd.Series([""] * len(sub))
        title = sub["title"].fillna("").astype(str) if "title" in sub.columns else pd.Series([""] * len(sub))
        country = sub["country"].fillna("").astype(str) if "country" in sub.columns else pd.Series([""] * len(sub))
        region_labels = []
        for _, r in sub.iterrows():
            rd = str(r["region_display"]) if has_display and pd.notna(r.get("region_display")) else None
            region_labels.append(
                _province_hover_label(
                    str(r["country"]) if "country" in sub.columns else "",
                    str(r["region"]) if "region" in sub.columns else "",
                    rd,
                )
            )
        region_labels = np.asarray(region_labels, dtype=object)
        if show_country:
            hovertemplate = (
                "<b>%{customdata[0]}</b><br>"
                "%{customdata[1]}<br>"
                "%{customdata[2]}, %{customdata[3]}<br>"
                f"Variety: {variety_display_label(v)}<extra></extra>"
            )
            customdata = np.stack([winery, title, region_labels, country], axis=-1)
        else:
            hovertemplate = (
                "<b>%{customdata[0]}</b><br>"
                "%{customdata[1]}<br>"
                "%{customdata[2]}<br>"
                f"Variety: {variety_display_label(v)}<extra></extra>"
            )
            customdata = np.stack([winery, title, region_labels], axis=-1)
        fig.add_trace(
            go.Scattergeo(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers",
                name=variety_display_label(v),
                legendgroup=variety_display_label(v),
                marker=dict(
                    size=9.0 if is_sel else 6.0,
                    color=colors_hex.get(_variety_color_key(v), "#666666"),
                    line=dict(width=2.0 if is_sel else 0.4, color="#111111" if is_sel else "#333333"),
                    opacity=1.0 if is_sel else 0.75,
                ),
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )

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
        fitbounds="locations",
    )
    fig.update_layout(
        title=chart_title or "Sample-level coordinates (LLM) · drag / scroll / hover",
        height=height,
        margin=dict(l=0, r=0, t=48, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=10),
        ),
        geo=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def plotly_chart_config() -> dict:
    """Streamlit plotly_chart config: wheel zoom, export."""
    return {
        "scrollZoom": True,
        "displayModeBar": True,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        "toImageButtonOptions": {"format": "png", "filename": "winemag_catalog_map"},
    }
