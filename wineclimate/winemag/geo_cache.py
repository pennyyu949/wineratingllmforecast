"""Per-sample LLM geocode cache (optional; off in dashboard by default)."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from wineclimate.env import load_dotenv_if_present

_CACHE_COLUMNS = [
    "sample_key",
    "title",
    "winery",
    "country",
    "province",
    "region_1",
    "variety",
    "lat",
    "lon",
    "resolved_source",
    "model_key",
    "updated_at",
]


def sample_geo_key(row: pd.Series) -> str:
    raw = "|".join(
        [
            str(row.get("title", "")).strip(),
            str(row.get("winery", "")).strip(),
            str(row.get("country", "")).strip(),
            str(row.get("province", "")).strip(),
            str(row.get("region_1", "")).strip(),
            str(row.get("variety", "")).strip(),
        ]
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def load_sample_geo_cache(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=_CACHE_COLUMNS)
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=_CACHE_COLUMNS)
    for c in _CACHE_COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    return df[_CACHE_COLUMNS].copy()


def save_sample_geo_cache(path: Path, cache: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cache.to_csv(path, index=False)


def ensure_sample_geo_cache_file(path: Path) -> None:
    if path.is_file():
        return
    save_sample_geo_cache(path, load_sample_geo_cache(path))


def country_for_llm(country: str) -> str:
    c = str(country or "").strip()
    return "United States" if c == "US" else c


def resolve_sample_geocode_with_llm(
    rows: pd.DataFrame,
    cache: pd.DataFrame,
    cache_path: Path,
    *,
    model_key: str,
    max_new: int,
) -> tuple[pd.DataFrame, int, str | None]:
    if max_new <= 0:
        return cache, 0, None
    load_dotenv_if_present()
    try:
        from utils.winemag_geo_llm import llm_resolve_winemag_sample_coordinates
        from models.client import get_openai_client
    except Exception as exc:
        return cache, 0, f"LLM geocoder unavailable: {exc}"
    if "sample_key" not in rows.columns:
        return cache, 0, "Internal error: sample_key missing on rows."
    known = set(cache["sample_key"].dropna().astype(str).tolist()) if not cache.empty else set()
    todo = rows[~rows["sample_key"].astype(str).isin(known)].copy()
    if todo.empty:
        return cache, 0, None
    todo = todo.head(int(max_new))
    try:
        client = get_openai_client()
    except Exception as exc:
        return cache, 0, f"OpenAI client failed (check OPENAI_API_KEY / OPENAI_BASE_URL): {exc}"
    new_rows: list[dict] = []
    n_fail = 0
    for _, r in todo.iterrows():
        winery = str(r.get("winery", "")).strip()
        if not winery:
            continue
        country = country_for_llm(str(r.get("country", "")))
        try:
            hit = llm_resolve_winemag_sample_coordinates(
                title=str(r.get("title", "")),
                winery=winery,
                country=country,
                province=str(r.get("province", "")),
                region_1=str(r.get("region_1", "")),
                region_2=str(r.get("region_2", "")),
                variety=str(r.get("variety", "")),
                designation=str(r.get("designation", "")),
                model_key=model_key,
                strict_country=True,
                client=client,
            )
        except Exception:
            hit = None
        if not hit:
            n_fail += 1
            continue
        lat, lon = hit
        new_rows.append(
            {
                "sample_key": str(r["sample_key"]),
                "title": str(r.get("title", "")),
                "winery": winery,
                "country": str(r.get("country", "")),
                "province": str(r.get("province", "")),
                "region_1": str(r.get("region_1", "")),
                "variety": str(r.get("variety", "")),
                "lat": float(lat),
                "lon": float(lon),
                "resolved_source": "llm_assisted",
                "model_key": model_key,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    if not new_rows:
        msg = (
            f"LLM returned no coordinates for {len(todo)} sample(s) "
            f"({n_fail} failed). Check API key, model access, and country bbox."
        )
        return cache, 0, msg
    out = pd.concat([cache, pd.DataFrame(new_rows)], ignore_index=True)
    out = out.drop_duplicates(subset=["sample_key"], keep="last")
    save_sample_geo_cache(cache_path, out)
    return out, len(new_rows), None


def attach_sample_geo(rows: pd.DataFrame, cache: pd.DataFrame) -> pd.DataFrame:
    if rows.empty or cache.empty or "sample_key" not in rows.columns:
        return pd.DataFrame()
    g = cache[["sample_key", "lat", "lon"] + (["resolved_source"] if "resolved_source" in cache.columns else [])].copy()
    g["lat"] = pd.to_numeric(g["lat"], errors="coerce")
    g["lon"] = pd.to_numeric(g["lon"], errors="coerce")
    g = g.dropna(subset=["lat", "lon"])
    if g.empty:
        return pd.DataFrame()
    out = rows.merge(g, on="sample_key", how="inner")
    out["country"] = out["_country"] if "_country" in out.columns else out.get("country", "")
    out["region"] = out["_reg"] if "_reg" in out.columns else out.get("region", "")
    if "_reg_display" in out.columns:
        out["region_display"] = out["_reg_display"]
    out["variety"] = out["_var"] if "_var" in out.columns else out.get("variety", "")
    return out.dropna(subset=["lat", "lon"])
