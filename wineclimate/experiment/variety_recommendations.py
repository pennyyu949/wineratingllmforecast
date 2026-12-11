"""2080 alternative variety recommendations (P0 field)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from config import SSP_SCENARIO_IDS
from wineclimate.data.world.catalog import load_validate_catalog
from wineclimate.logging_setup import predict_log_stem
from wineclimate.ssp_labels import ssp_display_name
from wineclimate.experiment.suitability_thresholds import (
    POOR_ORIGINAL_SUITABILITY_BELOW,
    SUITABILITY_SUITABLE_MIN,
    is_actionable_2080_alternative,
    recommendation_mode_2080,
    varieties_match,
)
from wineclimate.winemag.dashboard_artifacts import default_artifacts_dir, load_artifact
from wineclimate.winemag.filters import is_non_red_variety

CATALOG_FALLBACK_NOTE = "catalog-fallback"
PROVINCE_CONSENSUS_NOTE = "provincial-consensus"
NO_DISTINCT_ALT_NOTE = "no-distinct-alternative"
RETAIN_SUITABLE_NOTE = "retain-suitable"


def is_catalog_fallback_recommendation(result: dict[str, Any]) -> bool:
    """True when the top recommendation was filled by catalog fallback."""
    recs = result.get("variety_recommendations_2080")
    if not isinstance(recs, list) or not recs or not isinstance(recs[0], dict):
        return False
    rationale = str(recs[0].get("rationale") or "").lower()
    return CATALOG_FALLBACK_NOTE in rationale


def has_variety_recommendation_2080(result: dict[str, Any]) -> bool:
    recs = result.get("variety_recommendations_2080")
    if not isinstance(recs, list) or len(recs) < 1:
        return False
    item = recs[0]
    if not isinstance(item, dict):
        return False
    variety = str(item.get("variety") or item.get("name") or "").strip()
    return bool(variety)


def sibling_varieties_in_country(
    country: str,
    *,
    exclude_variety: str,
    exclude_province: str | None = None,
) -> list[tuple[str, int, str]]:
    """Validate-catalog varieties elsewhere in the same country (province, variety, n_samples)."""
    cat = load_validate_catalog()
    if cat.empty:
        return []
    c = str(country).strip()
    v = str(exclude_variety).strip()
    p_ex = str(exclude_province or "").strip()
    mask = cat["country"].astype(str).str.strip().eq(c) & cat["variety"].astype(str).str.strip().ne(v)
    if p_ex:
        mask &= cat["province"].astype(str).str.strip().ne(p_ex)
    sub = cat.loc[mask, ["province", "variety", "n_samples"]].copy()
    if sub.empty:
        return []
    sub = sub.sort_values("n_samples", ascending=False)
    return [(str(r["province"]), str(r["variety"]), int(r["n_samples"])) for _, r in sub.iterrows()]


def sibling_varieties_in_province(
    country: str,
    province: str,
    *,
    exclude_variety: str,
) -> list[tuple[str, int]]:
    """Other validate-catalog varieties in the same province, sorted by sample count."""
    cat = load_validate_catalog()
    if cat.empty:
        return []
    c, p, v = str(country).strip(), str(province).strip(), str(exclude_variety).strip()
    mask = (
        (cat["country"].astype(str).str.strip() == c)
        & (cat["province"].astype(str).str.strip() == p)
        & (cat["variety"].astype(str).str.strip() != v)
    )
    sub = cat.loc[mask, ["variety", "n_samples"]].copy()
    if sub.empty:
        return []
    sub = sub.sort_values("n_samples", ascending=False)
    out: list[tuple[str, int]] = []
    for _, row in sub.iterrows():
        out.append((str(row["variety"]), int(row["n_samples"])))
    return out


def effective_alt_variety_display(
    current_variety: str,
    alt_variety: str | None,
    growth_suitability: float | None,
    *,
    alt_score: float | None = None,
    no_distinct_alternative: bool = False,
) -> str | None:
    """Alt variety for maps/dashboard; None when switching is not actionable."""
    alt = str(alt_variety or "").strip()
    if not is_actionable_2080_alternative(
        growth_suitability,
        current_variety,
        alt,
        alt_score,
        no_distinct_alternative=no_distinct_alternative,
    ):
        return None
    from utils.winemag_variety_labels import variety_display_label

    return variety_display_label(alt)

TOP_ALTERNATIVE_CANDIDATES = 2

def parse_variety_recommendation_candidates(
    recs: object,
    *,
    max_items: int = TOP_ALTERNATIVE_CANDIDATES,
) -> list[dict[str, Any]]:
    """Normalize and rank up to ``max_items`` LLM recommendation dicts by suitability_score."""
    if not isinstance(recs, list):
        return []
    out: list[dict[str, Any]] = []
    for i, item in enumerate(recs):
        if isinstance(item, str):
            variety = item.strip()
            if is_non_red_variety(variety):
                continue
            out.append(
                {
                    "variety": variety,
                    "suitability_score": round(max(0.3, 0.9 - i * 0.1), 2),
                    "rationale": variety,
                }
            )
        elif isinstance(item, dict):
            raw_score = item.get("suitability_score")
            if raw_score is None:
                raw_score = item.get("score", item.get("suitability"))
            try:
                score_f = float(raw_score) if raw_score is not None else max(0.3, 0.85 - i * 0.1)
            except (TypeError, ValueError):
                score_f = max(0.3, 0.85 - i * 0.1)
            if score_f > 1.0 and score_f <= 100.0:
                score_f = score_f / 100.0
            score_f = max(0.0, min(1.0, score_f))
            variety = str(item.get("variety") or item.get("name") or "").strip()
            if not variety or is_non_red_variety(variety):
                continue
            out.append(
                {
                    "variety": variety,
                    "suitability_score": score_f,
                    "rationale": str(
                        item.get("rationale")
                        or item.get("reason")
                        or item.get("description")
                        or ""
                    ),
                }
            )
    out.sort(key=lambda r: float(r.get("suitability_score") or 0.0), reverse=True)
    return out[: max(1, max_items)]


def ranked_catalog_alternative_candidates(
    country: str,
    province: str,
    current_variety: str,
) -> list[dict[str, Any]]:
    """
    Validate-catalog alternatives for this slice, ranked by sample count (province + country).

    Not province-first then country-first — one merged list for top-2 selection.
    """
    rows: list[dict[str, Any]] = []
    for alt, n in sibling_varieties_in_province(country, province, exclude_variety=current_variety):
        rows.append(
            {
                "variety": alt,
                "province": province,
                "n_samples": n,
                "scope": "province",
            }
        )
    seen = {variety_key(r["variety"]) for r in rows}
    for alt_prov, alt, n in sibling_varieties_in_country(
        country, exclude_variety=current_variety, exclude_province=province
    ):
        key = variety_key(alt)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "variety": alt,
                "province": alt_prov,
                "n_samples": n,
                "scope": "country",
            }
        )
    rows.sort(key=lambda r: int(r["n_samples"]), reverse=True)
    return rows


def _recommendation_from_catalog_row(
    row: dict[str, Any],
    *,
    country: str,
    province: str,
    current_variety: str,
    suitability_score: float | None,
    rank: int,
) -> dict[str, Any]:
    alt = str(row["variety"])
    alt_prov = str(row["province"])
    n = int(row["n_samples"])
    scope = str(row["scope"])
    gs = float(suitability_score) if suitability_score is not None else None
    bump = 0.18 - 0.03 * max(0, rank - 1)
    score = round(min(0.85, max((gs or 0.35) + bump, 0.50)), 2) if gs is not None else 0.62 - 0.04 * rank
    where = f"{country} / {alt_prov}" if scope == "province" else f"{alt_prov}, {country}"
    return {
        "variety": alt,
        "suitability_score": score,
        "rationale": (
            f"2080 growth suitability for {current_variety} is poor (<{POOR_ORIGINAL_SUITABILITY_BELOW}); "
            f"catalog alternative #{rank + 1}: {alt} ({where}, n={n} validate samples). "
            f"({CATALOG_FALLBACK_NOTE})."
        ),
    }


def pick_alternative_when_poor(
    run: dict[str, Any],
    *,
    country: str,
    province: str,
    current_variety: str,
) -> list[dict[str, Any]]:
    """
    When 2080 suitability is poor and the top LLM pick equals the current variety,
    choose the first **distinct** option among LLM top-2, then catalog top-2 (by n_samples).
    """
    gs = growth_suitability_2080(run)
    llm_top = parse_variety_recommendation_candidates(
        run.get("variety_recommendations_2080"),
        max_items=TOP_ALTERNATIVE_CANDIDATES,
    )
    for rank, item in enumerate(llm_top):
        alt = str(item.get("variety") or "").strip()
        if alt and not is_non_red_variety(alt) and not varieties_match(alt, current_variety):
            score = float(item.get("suitability_score") or (gs or 0.5))
            rationale = str(item.get("rationale") or "").strip()
            if not rationale:
                rationale = (
                    f"2080 suitability poor for {current_variety}; using LLM alternative "
                    f"candidate #{rank + 1} ({alt})."
                )
            return [{"variety": alt, "suitability_score": round(score, 2), "rationale": rationale}]

    catalog_top = ranked_catalog_alternative_candidates(country, province, current_variety)[
        :TOP_ALTERNATIVE_CANDIDATES
    ]
    for rank, row in enumerate(catalog_top):
        if not varieties_match(str(row["variety"]), current_variety):
            return [
                _recommendation_from_catalog_row(
                    row,
                    country=country,
                    province=province,
                    current_variety=current_variety,
                    suitability_score=gs,
                    rank=rank,
                )
            ]

    score = round(max(0.0, min(1.0, gs if gs is not None else 0.35)), 2)
    return [
        {
            "variety": current_variety,
            "suitability_score": score,
            "no_distinct_alternative": True,
            "rationale": (
                f"No distinct alternative in LLM top-{TOP_ALTERNATIVE_CANDIDATES} or catalog "
                f"top-{TOP_ALTERNATIVE_CANDIDATES} for {country} / {province}; "
                f"{current_variety} remains poor at 2080 ({NO_DISTINCT_ALT_NOTE})."
            ),
        }
    ]


def top_recommended_score(run: dict[str, Any]) -> float | None:
    recs = run.get("variety_recommendations_2080")
    if not isinstance(recs, list) or not recs or not isinstance(recs[0], dict):
        return None
    raw = recs[0].get("suitability_score")
    if raw is None:
        return None
    try:
        return max(0.0, min(1.0, float(raw)))
    except (TypeError, ValueError):
        return None


def normalize_suitable_retain_recommendation(
    run: dict[str, Any],
    *,
    current_variety: str,
) -> dict[str, Any]:
    """When 2080 viability is still adequate, keep recommendation on the current variety."""
    gs = growth_suitability_2080(run)
    if gs is None or gs < SUITABILITY_SUITABLE_MIN:
        return run
    top = top_recommended_variety(run)
    if not top:
        return run
    if recommendation_mode_2080(
        gs, current_variety, top, top_recommended_score(run)
    ) == "retain":
        if varieties_match(current_variety, top):
            return run
        run = dict(run)
        run["variety_recommendations_2080"] = [
            {
                "variety": current_variety,
                "suitability_score": round(float(gs), 2),
                "rationale": (
                    f"2080 growth suitability for {current_variety} remains adequate "
                    f"(≥{SUITABILITY_SUITABLE_MIN}); retain current validate variety. "
                    f"Provincial switch not applied ({RETAIN_SUITABLE_NOTE})."
                ),
            }
        ]
    return run


def reconcile_variety_recommendation_if_poor(
    run: dict[str, Any],
    *,
    country: str,
    province: str,
    variety: str,
) -> dict[str, Any]:
    """Replace same-as-current alt recommendations when 2080 suitability is poor."""
    gs = growth_suitability_2080(run)
    if gs is None or gs >= POOR_ORIGINAL_SUITABILITY_BELOW:
        return run
    top = top_recommended_variety(run)
    if not top or not varieties_match(variety, top):
        return run
    run = dict(run)
    run["variety_recommendations_2080"] = pick_alternative_when_poor(
        run, country=country, province=province, current_variety=variety
    )
    return run


def catalog_fallback_variety_recommendation_2080(
    country: str,
    province: str,
    current_variety: str,
    *,
    suitability_score: float = 0.62,
) -> list[dict[str, Any]]:
    """
    Pick the most-sampled alternative red variety in the same province.

    Used only when the LLM omits variety_recommendations_2080 after retries.
    """
    siblings = sibling_varieties_in_province(
        country, province, exclude_variety=current_variety
    )
    if not siblings:
        alt, n = current_variety, 0
        rationale = (
            f"No other validate-catalog variety in {country} / {province}; "
            f"retain {current_variety} as the regional default for 2080 ({CATALOG_FALLBACK_NOTE})."
        )
        score = max(0.35, min(0.55, suitability_score - 0.1))
    else:
        alt, n = siblings[0]
        rationale = (
            f"Catalog fallback: {alt} is the next most common validate variety in "
            f"{country} / {province} (n={n} samples vs current {current_variety}). "
            f"Score is a conservative prior for 2080 suitability under continued warming "
            f"({CATALOG_FALLBACK_NOTE})."
        )
        score = suitability_score
    return [
        {
            "variety": alt,
            "suitability_score": round(max(0.0, min(1.0, score)), 2),
            "rationale": rationale,
        }
    ]


def ensure_variety_recommendation_2080(
    result: dict[str, Any],
    *,
    country: str,
    province: str,
    variety: str,
    allow_catalog_fallback: bool = True,
) -> dict[str, Any]:
    """Normalize and optionally fill variety_recommendations_2080 on a run dict."""
    from models.validation import _normalize_variety_recommendations

    gs = growth_suitability_2080(result)
    if gs is not None and gs < POOR_ORIGINAL_SUITABILITY_BELOW:
        result = reconcile_variety_recommendation_if_poor(
            result, country=country, province=province, variety=variety
        )
    if has_variety_recommendation_2080(result):
        result["variety_recommendations_2080"] = _normalize_variety_recommendations(
            result.get("variety_recommendations_2080")
        )
        return normalize_suitable_retain_recommendation(
            result, current_variety=variety
        )
    if not allow_catalog_fallback:
        return result
    result["variety_recommendations_2080"] = catalog_fallback_variety_recommendation_2080(
        country, province, variety
    )
    result = reconcile_variety_recommendation_if_poor(
        result, country=country, province=province, variety=variety
    )
    return normalize_suitable_retain_recommendation(result, current_variety=variety)


def variety_key(name: str) -> str:
    from utils.winemag_variety_labels import variety_group_key

    return variety_group_key(name).casefold()


def top_recommended_variety(run: dict[str, Any]) -> str | None:
    recs = run.get("variety_recommendations_2080")
    if not isinstance(recs, list) or not recs or not isinstance(recs[0], dict):
        return None
    v = str(recs[0].get("variety") or recs[0].get("name") or "").strip()
    return v or None


def growth_suitability_2080(run: dict[str, Any]) -> float | None:
    for pred in run.get("predictions") or []:
        if not isinstance(pred, dict) or pred.get("year") is None:
            continue
        if int(pred["year"]) != 2080:
            continue
        gs = pred.get("growth_suitability")
        if gs is None:
            return None
        try:
            return max(0.0, min(1.0, float(gs)))
        except (TypeError, ValueError):
            return None
    return None


def _consensus_with_catalog_tiebreak(
    country: str,
    province: str,
    per_ssp: dict[str, Counter[str]],
) -> dict[str, str]:
    siblings = [variety_key(v) for v, _ in sibling_varieties_in_province(country, province, exclude_variety="")]
    key_to_label = {variety_key(v): v for v, _ in sibling_varieties_in_province(country, province, exclude_variety="")}
    consensus: dict[str, str] = {}
    for ssp, counter in per_ssp.items():
        if not counter:
            continue
        top = counter.most_common()
        best_key = top[0][0]
        if len(top) > 1 and top[0][1] == top[1][1]:
            for sk in siblings:
                if counter.get(sk, 0) == top[0][1]:
                    best_key = sk
                    break
        consensus[ssp] = key_to_label.get(best_key, best_key)
    return consensus


def compute_province_consensus_alts_for_catalog(
    country: str,
    province: str,
    *,
    artifacts_dir: Path | None = None,
) -> dict[str, str]:
    """Build consensus from on-disk artifacts for all validate slices in a province."""
    root = artifacts_dir or default_artifacts_dir()
    cat = load_validate_catalog()
    mask = (
        (cat["country"].astype(str).str.strip() == str(country).strip())
        & (cat["province"].astype(str).str.strip() == str(province).strip())
    )
    per_ssp: dict[str, Counter[str]] = {}
    for _, row in cat.loc[mask].iterrows():
        c, p, v = str(row["country"]), str(row["province"]), str(row["variety"])
        path = root / f"{predict_log_stem(c, p, v)}_result.json"
        if not path.is_file():
            continue
        art = load_artifact(path)
        for run in art.get("meteorologist_runs") or []:
            if not isinstance(run, dict):
                continue
            alt = top_recommended_variety(run)
            if not alt or is_non_red_variety(alt) or varieties_match(v, alt):
                continue
            if is_catalog_fallback_recommendation(run):
                continue
            gs = growth_suitability_2080(run)
            alt_score = top_recommended_score(run)
            no_distinct = bool(
                (run.get("variety_recommendations_2080") or [{}])[0].get("no_distinct_alternative")
                if run.get("variety_recommendations_2080")
                else False
            )
            if not is_actionable_2080_alternative(
                gs, v, alt, alt_score, no_distinct_alternative=no_distinct
            ):
                continue
            ssp = str(run.get("ssp", ""))
            if ssp:
                per_ssp.setdefault(ssp, Counter())[variety_key(alt)] += 1
    if not per_ssp:
        return {}
    return _consensus_with_catalog_tiebreak(country, province, per_ssp)


def align_run_variety_recommendation(
    run: dict[str, Any],
    *,
    current_variety: str,
    province_consensus: dict[str, str],
    country: str,
    province: str,
) -> dict[str, Any]:
    """Rewrite ``variety_recommendations_2080`` for cross-slice provincial consistency."""
    ssp = str(run.get("ssp", ""))
    consensus = province_consensus.get(ssp)
    if not consensus:
        return run
    gs = growth_suitability_2080(run)
    if gs is not None and gs >= SUITABILITY_SUITABLE_MIN:
        return normalize_suitable_retain_recommendation(run, current_variety=current_variety)
    base_score = round(max(gs if gs is not None else 0.62, 0.55), 2)

    if varieties_match(current_variety, consensus):
        if gs is not None and gs < POOR_ORIGINAL_SUITABILITY_BELOW:
            return reconcile_variety_recommendation_if_poor(
                run,
                country=country,
                province=province,
                variety=current_variety,
            )
        run["variety_recommendations_2080"] = [
            {
                "variety": current_variety,
                "suitability_score": base_score,
                "rationale": (
                    f"Provincial 2080 consensus: {current_variety} is the aligned regional "
                    f"alternative under warming in {country} / {province} (other validate "
                    f"slices in this province also point here). Retain current variety "
                    f"({PROVINCE_CONSENSUS_NOTE})."
                ),
            }
        ]
    else:
        alt_score = round(min(0.85, base_score + 0.05), 2) if gs is not None else 0.68
        run["variety_recommendations_2080"] = [
            {
                "variety": consensus,
                "suitability_score": alt_score,
                "rationale": (
                    f"Provincial 2080 consensus alternative for {country} / {province}: "
                    f"{consensus} (aligned across validate slices; current variety "
                    f"{current_variety} less favored under 2080 climate). "
                    f"({PROVINCE_CONSENSUS_NOTE})."
                ),
            }
        ]
    return run


def _slice_geo_from_artifact(artifact: dict[str, Any]) -> tuple[str, str, str]:
    st = artifact.get("structurer") if isinstance(artifact.get("structurer"), dict) else {}
    reg = st.get("region") if isinstance(st.get("region"), dict) else {}
    return (
        str(reg.get("country") or artifact.get("country") or "").strip(),
        str(reg.get("province") or artifact.get("province") or "").strip(),
        str(st.get("variety") or artifact.get("variety") or "").strip(),
    )


def reconcile_artifact_poor_alternatives(artifact: dict[str, Any]) -> dict[str, Any]:
    """Rewrite runs: poor-slice distinct alts + suitable slices retain current variety."""
    country, province, variety = _slice_geo_from_artifact(artifact)
    if not all([country, province, variety]):
        return artifact
    runs = artifact.get("meteorologist_runs") or []
    out_runs = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        r = reconcile_variety_recommendation_if_poor(
            dict(run),
            country=country,
            province=province,
            variety=variety,
        )
        out_runs.append(
            normalize_suitable_retain_recommendation(r, current_variety=variety)
        )
    if not out_runs:
        return artifact
    artifact = dict(artifact)
    artifact["meteorologist_runs"] = out_runs
    return artifact


def align_artifact_province_recommendations(
    artifact: dict[str, Any],
    *,
    country: str,
    province: str,
    province_consensus: dict[str, str] | None = None,
) -> dict[str, Any]:
    consensus = province_consensus or compute_province_consensus_alts_for_catalog(
        country, province
    )
    if not consensus:
        return reconcile_artifact_poor_alternatives(artifact)
    structurer = artifact.get("structurer") if isinstance(artifact.get("structurer"), dict) else {}
    variety = str(structurer.get("variety") or "").strip()
    runs = artifact.get("meteorologist_runs") or []
    out_runs = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        cur = variety or str(run.get("variety") or "").strip()
        out_runs.append(
            reconcile_variety_recommendation_if_poor(
                align_run_variety_recommendation(
                    dict(run),
                    current_variety=cur,
                    province_consensus=consensus,
                    country=country,
                    province=province,
                ),
                country=country,
                province=province,
                variety=cur,
            )
        )
    artifact = dict(artifact)
    artifact["meteorologist_runs"] = out_runs
    return reconcile_artifact_poor_alternatives(artifact)


def build_province_variety_alignment_prompt_section(
    country: str,
    province: str,
    current_variety: str,
    *,
    artifacts_dir: Path | None = None,
) -> str:
    """
    Prompt block: all validate slices in this province share one 2080 alternative per SSP.
    """
    siblings = sibling_varieties_in_province(country, province, exclude_variety=current_variety)
    consensus = compute_province_consensus_alts_for_catalog(
        country, province, artifacts_dir=artifacts_dir
    )
    sib_lines = [f"- {name} (n={n})" for name, n in siblings[:12]]
    if len(siblings) > 12:
        sib_lines.append(f"- … ({len(siblings)} other validate varieties in province)")

    lines = [
        "PROVINCIAL 2080 VARIETY ALIGNMENT (required — all validate slices in this province must agree):",
        f"Region: {country} / {province}. Current validate variety for this run: **{current_variety}**.",
        "Other validate red varieties in the same province (catalog):",
        *(sib_lines or ["- (none)"]),
    ]
    if consensus:
        lines.append(
            "Consensus so far from other slices with artifacts on disk (use these unless 2080 climate strongly contradicts):"
        )
        for ssp in SSP_SCENARIO_IDS:
            alt = consensus.get(ssp)
            if alt:
                lines.append(f"- {ssp_display_name(ssp)}: **{alt}**")
    else:
        lines.append(
            "No provincial consensus on disk yet (first slices in this province). Pick the best "
            "province-wide 2080 alternative from climate + catalog context; later slices will align."
        )

    lines.extend(
        [
            "Rules for `variety_recommendations_2080` (exactly one item):",
            "Scope: recommend red wine grape varieties only. Do not recommend white/non-red varieties such as Chardonnay, Riesling, Chenin Blanc, Sauvignon Blanc, or Viognier.",
            (
                f"0) If 2080 **growth_suitability** for the **current** variety is ≥ {SUITABILITY_SUITABLE_MIN}, "
                "you MUST recommend **retaining** the current variety (variety field = current name). "
                "Provincial consensus from other slices does not override adequate viability."
            ),
            (
                "1) If **current variety** equals the provincial consensus for this SSP → recommend "
                "**retaining** the current variety (variety field = current name, suitability_score reflects "
                "2080 viability, rationale cites provincial consensus)."
            ),
            (
                "2) Else (current variety marginal/poor at 2080) → recommend the **same** provincial "
                "consensus variety for this SSP (not a different ad-hoc variety per slice)."
            ),
            "3) Do not recommend switching to another validate variety already grown in this province "
            "unless it matches the provincial consensus for that SSP and current variety is not adequate at 2080.",
        ]
    )
    return "\n".join(lines)


def apply_province_consensus_to_run(
    result: dict[str, Any],
    *,
    country: str,
    province: str,
    current_variety: str,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Apply on-disk provincial consensus to one meteorologist run dict (must include ``ssp``)."""
    consensus = compute_province_consensus_alts_for_catalog(
        country, province, artifacts_dir=artifacts_dir
    )
    if not consensus:
        return result
    return normalize_suitable_retain_recommendation(
        align_run_variety_recommendation(
            result,
            current_variety=current_variety,
            province_consensus=consensus,
            country=country,
            province=province,
        ),
        current_variety=current_variety,
    )


def align_all_provinces_with_artifacts(
    *,
    artifacts_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Align variety_recommendations_2080 for every (country, province) that has ≥1 artifact."""
    root = artifacts_dir or default_artifacts_dir()
    cat = load_validate_catalog()
    reports: list[dict[str, Any]] = []
    for (country, province), grp in cat.groupby(["country", "province"], sort=False):
        c, p = str(country).strip(), str(province).strip()
        has_any = any(
            (root / f"{predict_log_stem(c, p, str(row['variety']))}_result.json").is_file()
            for _, row in grp.iterrows()
        )
        if not has_any:
            continue
        rep = align_province_artifacts_on_disk(c, p, artifacts_dir=root)
        if rep.get("aligned"):
            reports.append({"country": c, "province": p, **rep})
    return reports


def align_province_artifacts_on_disk(
    country: str,
    province: str,
    *,
    artifacts_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Align all artifacts in one province; returns summary dict."""
    root = artifacts_dir or default_artifacts_dir()
    consensus = compute_province_consensus_alts_for_catalog(country, province, artifacts_dir=root)
    if not consensus:
        return {"aligned": 0, "consensus": {}, "message": "no votes"}

    cat = load_validate_catalog()
    mask = (
        (cat["country"].astype(str).str.strip() == str(country).strip())
        & (cat["province"].astype(str).str.strip() == str(province).strip())
    )
    n = 0
    for _, row in cat.loc[mask].iterrows():
        c, p, v = str(row["country"]), str(row["province"]), str(row["variety"])
        path = root / f"{predict_log_stem(c, p, v)}_result.json"
        if not path.is_file():
            continue
        art = align_artifact_province_recommendations(
            load_artifact(path),
            country=c,
            province=p,
            province_consensus=consensus,
        )
        if not dry_run:
            path.write_text(json.dumps(art, indent=2, ensure_ascii=False), encoding="utf-8")
        n += 1
    return {"aligned": n, "consensus": consensus, "dry_run": dry_run}
