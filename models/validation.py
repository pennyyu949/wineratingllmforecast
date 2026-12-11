"""
Validation utilities for LLM prediction responses.
"""
import logging
import re
from typing import Dict, List, Tuple

from config import RATING_SCALE_MAX, RATING_SCALE_MIN, REQUIRE_RETRIEVAL_EVIDENCE

logger = logging.getLogger(__name__)

METEOROLOGIST_TEMPLATE_REASONING_RE = re.compile(
    r"^projected rating for \d{4} under ssp climate trajectory\.?$",
    re.I,
)


def is_empty_or_template_reasoning(text: object) -> bool:
    """True when reasoning is missing or the legacy normalize placeholder."""
    s = str(text or "").strip()
    if not s:
        return True
    return bool(METEOROLOGIST_TEMPLATE_REASONING_RE.match(s))


def missing_variety_recommendation_2080(result: Dict) -> bool:
    """True when variety_recommendations_2080 is missing or has no named variety."""
    from wineclimate.experiment.variety_recommendations import has_variety_recommendation_2080

    return not has_variety_recommendation_2080(result)


def missing_reasoning_years(result: Dict, expected_years: List[int]) -> List[int]:
    """Forecast years without non-empty, non-template reasoning."""
    by_year: dict[int, dict] = {}
    for pred in result.get("predictions") or []:
        if isinstance(pred, dict) and pred.get("year") is not None:
            by_year[int(pred["year"])] = pred
    missing: list[int] = []
    for yr in expected_years:
        pred = by_year.get(int(yr))
        if pred is None or is_empty_or_template_reasoning(pred.get("reasoning")):
            missing.append(int(yr))
    return missing

_RATING_MIN = RATING_SCALE_MIN
_RATING_MAX = RATING_SCALE_MAX


def validate_predictions(
    result: Dict,
    expected_years: List[int],
    *,
    rating_min: float = 0.0,
    rating_max: float = 5.0,
) -> Tuple[bool, List[str]]:
    """
    Validate predictions structure and content.
    
    Args:
        result: Dictionary containing predictions from LLM
        expected_years: List of years that should be predicted
    
    Returns:
        Tuple of (all_valid, invalid_predictions)
        - all_valid: True if all predictions are valid
        - invalid_predictions: List of error messages for invalid predictions
    """
    all_valid = True
    invalid_predictions = []
    
    if 'predictions' not in result or not isinstance(result['predictions'], list):
        return False, ["Missing or invalid 'predictions' field"]
    
    predicted_years = [p.get('year') for p in result['predictions']]
    missing_years = set(expected_years) - set(predicted_years)
    
    if missing_years:
        missing_years_str = ', '.join(map(str, sorted(missing_years)))
        invalid_predictions.append(f"Missing predictions for years: {missing_years_str}")
        all_valid = False
    
    # Validate each prediction
    for pred in result['predictions']:
        year = pred.get('year', 'unknown')
        
        # Check predicted_rating
        if 'predicted_rating' not in pred:
            logger.warning(f"Missing 'predicted_rating' field for year {year}")
            invalid_predictions.append(f"year {year}: missing predicted_rating field")
            all_valid = False
        else:
            try:
                rating = float(pred['predicted_rating'])
                if not (rating_min <= rating <= rating_max):
                    logger.warning(
                        f"Invalid rating {rating} for year {year} "
                        f"(must be between {rating_min} and {rating_max})"
                    )
                    invalid_predictions.append(f"year {year}: rating {rating} out of range")
                    all_valid = False
            except (ValueError, TypeError) as e:
                logger.warning(f"Invalid rating value for year {year}: {pred.get('predicted_rating')} ({e})")
                invalid_predictions.append(f"year {year}: invalid rating value")
                all_valid = False
        
        # Check reasoning
        if 'reasoning' not in pred or not pred.get('reasoning', '').strip():
            logger.warning(f"Missing or empty 'reasoning' field for year {year}")
            invalid_predictions.append(f"year {year}: missing or empty reasoning field")
            all_valid = False
        
        # Check growth_suitability
        if 'growth_suitability' not in pred:
            logger.warning(f"Missing 'growth_suitability' field for year {year}")
            invalid_predictions.append(f"year {year}: missing growth_suitability field")
            all_valid = False
        else:
            try:
                suitability = float(pred['growth_suitability'])
                if not (0.0 <= suitability <= 1.0):
                    logger.warning(f"Invalid growth_suitability {suitability} for year {year} (must be between 0.0 and 1.0)")
                    invalid_predictions.append(f"year {year}: growth_suitability {suitability} out of range")
                    all_valid = False
            except (ValueError, TypeError) as e:
                logger.warning(f"Invalid growth_suitability value for year {year}: {pred.get('growth_suitability')} ({e})")
                invalid_predictions.append(f"year {year}: invalid growth_suitability value")
                all_valid = False
        
        # Check key_factors (optional but recommended)
        if 'key_factors' not in pred:
            logger.debug(f"Missing 'key_factors' field for year {year} (optional but recommended)")
        elif not isinstance(pred['key_factors'], list):
            logger.warning(f"Invalid 'key_factors' format for year {year} (should be a list)")
            invalid_predictions.append(f"year {year}: invalid key_factors format")
            all_valid = False
    
    return all_valid, invalid_predictions


def validate_and_convert_overall_key_factors(result: Dict) -> Tuple[bool, List[str]]:
    """
    Validate and auto-convert overall_key_factors format.
    
    Args:
        result: Dictionary containing predictions from LLM
    
    Returns:
        Tuple of (all_valid, invalid_predictions)
        - all_valid: True if all factors are valid
        - invalid_predictions: List of error messages for invalid factors
    """
    all_valid = True
    invalid_predictions = []
    
    if 'overall_key_factors' not in result:
        return True, []  # Optional field
    
    overall_factors = result['overall_key_factors']
    if not isinstance(overall_factors, list) or len(overall_factors) == 0:
        return True, []  # Empty or invalid format, but not critical
    
    # Check if factors are dictionaries with required fields
    converted_factors = []
    needs_conversion = False
    
    for i, factor in enumerate(overall_factors):
        if isinstance(factor, str):
            converted_factors.append(
                {
                    "factor": factor,
                    "importance": "medium",
                    "description": factor,
                }
            )
            needs_conversion = True
        elif isinstance(factor, dict):
            name = str(factor.get("factor") or factor.get("name") or f"factor_{i + 1}")
            desc = factor.get("description") or factor.get("detail") or name
            imp = factor.get("importance", "medium")
            fixed = {
                "factor": name,
                "importance": str(imp) if imp else "medium",
                "description": str(desc),
            }
            if fixed != factor or not all(k in factor for k in ("factor", "importance", "description")):
                needs_conversion = True
            converted_factors.append(fixed)
        else:
            logger.warning(
                "overall_key_factors[%s] is not a dictionary or string (got %s)",
                i,
                type(factor).__name__,
            )
            invalid_predictions.append(
                f"overall_key_factors[{i}]: must be a dictionary with 'factor', 'importance', and 'description' fields"
            )
            all_valid = False

    if needs_conversion and converted_factors:
        result["overall_key_factors"] = converted_factors
        logger.info("Normalized overall_key_factors to factor/importance/description dicts")
    
    return all_valid, invalid_predictions


def _normalize_key_factors_list(factors: object) -> list[dict]:
    if not isinstance(factors, list):
        return []
    out: list[dict] = []
    for item in factors:
        if isinstance(item, str):
            out.append({"factor": item, "impact": "neutral", "description": item})
        elif isinstance(item, dict):
            out.append(
                {
                    "factor": str(item.get("factor") or item.get("name") or "factor"),
                    "impact": item.get("impact", "neutral"),
                    "description": str(item.get("description") or item.get("factor") or ""),
                }
            )
    return out


def _normalize_reasoning_trace(trace: object) -> dict | None:
    """Normalize optional public reasoning trace fields without requiring them."""
    if trace is None:
        return None
    if isinstance(trace, str):
        text = trace.strip()
        return {"evidence": text, "mechanism": "", "impact": "", "uncertainty": ""} if text else None
    if not isinstance(trace, dict):
        return None
    out = {
        "evidence": str(trace.get("evidence") or trace.get("climate_evidence") or "").strip(),
        "mechanism": str(trace.get("mechanism") or trace.get("physiology") or "").strip(),
        "impact": str(trace.get("impact") or trace.get("rating_impact") or "").strip(),
        "uncertainty": str(trace.get("uncertainty") or trace.get("caution") or "").strip(),
    }
    return out if any(out.values()) else None


def _clamp01(value: object, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if v > 1.0 and v <= 100.0:
        v /= 100.0
    return max(0.0, min(1.0, v))


def _normalize_prediction_item(pred: Dict, *, default_year: int | None = None) -> Dict:
    """Fill missing Meteorologist prediction fields from common LLM aliases."""
    out = dict(pred)
    year = out.get("year", default_year)
    if year is not None:
        out["year"] = int(year)

    if out.get("predicted_rating") is None:
        for key in ("rating", "predicted_score", "score", "wine_rating"):
            if out.get(key) is not None:
                out["predicted_rating"] = out[key]
                break

    gs = out.get("growth_suitability")
    if gs is None:
        gs = out.get("suitability", out.get("climate_suitability", out.get("growth_potential")))
    out["growth_suitability"] = _clamp01(gs, 0.7)

    reasoning = out.get("reasoning") or out.get("rationale") or out.get("explanation") or ""
    out["reasoning"] = str(reasoning).strip()
    trace = _normalize_reasoning_trace(out.get("reasoning_trace") or out.get("trace"))
    if trace is not None:
        out["reasoning_trace"] = trace

    conf = out.get("confidence")
    out["confidence"] = _clamp01(conf, 0.6) if conf is not None else 0.6

    out["key_factors"] = _normalize_key_factors_list(out.get("key_factors"))
    return out


def _normalize_predictions_list(
    preds: object, expected_years: List[int] | None = None,
) -> list[dict]:
    if not isinstance(preds, list):
        return []
    normalized: list[dict] = []
    for p in preds:
        if not isinstance(p, dict):
            continue
        item = _normalize_prediction_item(p)
        if item.get("predicted_rating") is None:
            logger.warning("prediction year %s missing predicted_rating; defaulting to 88.0", item.get("year"))
            item["predicted_rating"] = 88.0
        else:
            from wineclimate.winemag.rating_aggregate import align_predicted_rating

            item["predicted_rating"] = align_predicted_rating(float(item["predicted_rating"]))
        normalized.append(item)
    if not expected_years:
        return normalized
    by_year = {int(p["year"]): p for p in normalized if p.get("year") is not None}
    return [by_year[yr] for yr in sorted(expected_years) if yr in by_year]


def proof_claim_statement(claim: dict) -> str:
    """Extract human-readable claim text from common LLM proof shapes."""
    for key in ("statement", "claim", "text", "description", "content", "summary"):
        val = claim.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    for ev in claim.get("evidence") or []:
        if not isinstance(ev, dict):
            continue
        for key in ("note", "value", "description"):
            val = ev.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
    return ""


def _fix_retrieval_evidence(
    claims: list[dict], retrieval_ids: set[str] | None
) -> list[dict]:
    if not retrieval_ids:
        return claims
    out = []
    for claim in claims:
        ev = claim.get("evidence") or []
        fixed = []
        for e in ev:
            if not isinstance(e, dict):
                continue
            if e.get("type") == "retrieval" and e.get("ref") not in retrieval_ids:
                e = {**e, "type": "prior", "note": f"unresolved ref {e.get('ref')}"}
                e.pop("ref", None)
            fixed.append(e)
        if not fixed:
            fixed = [{"type": "prior", "note": "inferred"}]
        out.append({**claim, "evidence": fixed})
    return out


def normalize_meteorologist_result(
    result: Dict,
    expected_years: List[int] | None = None,
    *,
    retrieval_ids: set[str] | None = None,
    country: str | None = None,
    province: str | None = None,
    variety: str | None = None,
    allow_catalog_fallback: bool = True,
) -> Dict:
    """Coerce common LLM JSON shapes to MeteorologistOutput-friendly structure."""
    preds = result.get("predictions")
    if isinstance(preds, list):
        result["predictions"] = _normalize_predictions_list(preds, expected_years)

    validate_and_convert_overall_key_factors(result)

    proof = result.get("proof")
    if not isinstance(proof, dict):
        proof = {}
        result["proof"] = proof
    claims = proof.get("claims")
    if not isinstance(claims, list):
        claims = []
    normalized_claims: list[dict] = []
    for claim in claims:
        if isinstance(claim, str):
            normalized_claims.append({"statement": claim, "evidence": [{"type": "prior", "note": claim}]})
        elif isinstance(claim, dict):
            ev = claim.get("evidence")
            if not isinstance(ev, list):
                ev = [{"type": "prior", "note": "inferred"}]
            else:
                fixed_ev = []
                for e in ev:
                    if isinstance(e, dict):
                        fixed_ev.append(e)
                    elif isinstance(e, str):
                        fixed_ev.append({"type": "prior", "note": e})
                ev = fixed_ev or [{"type": "prior", "note": "inferred"}]
            stmt = proof_claim_statement(claim)
            normalized_claims.append(
                {
                    "statement": stmt,
                    "evidence": ev,
                }
            )
    if not normalized_claims:
        stmt = "Predictions derived from structured historical stats and future climate."
        if expected_years:
            stmt += f" Years: {', '.join(map(str, sorted(expected_years)))}."
        normalized_claims.append(
            {
                "statement": stmt,
                "evidence": [{"type": "prior", "note": "auto-filled; LLM omitted proof block"}],
            }
        )
    proof["claims"] = _fix_retrieval_evidence(normalized_claims, retrieval_ids)

    result["variety_recommendations_2080"] = _normalize_variety_recommendations(
        result.get("variety_recommendations_2080")
    )
    if country and province and variety:
        from wineclimate.experiment.variety_recommendations import ensure_variety_recommendation_2080

        ensure_variety_recommendation_2080(
            result,
            country=country,
            province=province,
            variety=variety,
            allow_catalog_fallback=allow_catalog_fallback,
        )

    return result


def _normalize_variety_recommendations(recs: object) -> list[dict]:
    """Keep only the single highest red-wine ``suitability_score`` entry."""
    from wineclimate.winemag.filters import is_non_red_variety

    if not isinstance(recs, list):
        return []
    out: list[dict] = []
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
            variety = str(item.get("variety") or item.get("name") or f"variety_{i + 1}").strip()
            if is_non_red_variety(variety):
                continue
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
    if not out:
        return []
    out.sort(key=lambda r: float(r.get("suitability_score") or 0.0), reverse=True)
    return [out[0]]


def validate_mechanistic_reasoning(
    result: Dict,
    *,
    retrieval_ids: set[str] | None = None,
) -> Tuple[bool, List[str]]:
    """Validate that reasoning uses red-wine viticulture mechanisms without hallucinated chemistry."""
    from wineclimate.experiment.understanding import assess_meteorologist_understanding

    assessment = assess_meteorologist_understanding(
        result,
        retrieval_ids=retrieval_ids,
        require_retrieval=bool(retrieval_ids and REQUIRE_RETRIEVAL_EVIDENCE),
    )
    errors = []
    if assessment.mechanism_score < 2:
        errors.append(
            "mechanistic reasoning score < 2: reasoning should connect climate evidence "
            "to ripening/viticulture mechanism and rating/suitability impact"
        )
    errors.extend(assessment.warnings)
    return not errors, errors


def rating_anchor_from_yearly(yearly_series: list | None, *, last_n: int = 5) -> dict[str, float | int] | None:
    """Recent WineMag rating stats for near-term forecast anchoring (mean-based)."""
    from wineclimate.winemag.rating_aggregate import rating_anchor_from_yearly as _anchor

    return _anchor(yearly_series, last_n=last_n)


def near_term_rating_warnings(
    result: Dict,
    yearly_series: list | None,
    *,
    max_jump_vs_recent: float = 6.0,
) -> list[str]:
    """Warn when near-term forecast years drift far above recent historical mean (common LLM optimism)."""
    anchor = rating_anchor_from_yearly(yearly_series)
    if not anchor:
        return []
    recent_mean = float(anchor["recent_mean"])
    warnings: list[str] = []
    by_year = {
        int(p["year"]): float(p["predicted_rating"])
        for p in result.get("predictions") or []
        if isinstance(p, dict) and p.get("year") is not None and p.get("predicted_rating") is not None
    }
    from config import FUTURE_TARGET_YEARS

    for yr in [y for y in FUTURE_TARGET_YEARS if y <= 2030]:
        pred = by_year.get(yr)
        if pred is None:
            continue
        delta = pred - recent_mean
        if delta > max_jump_vs_recent:
            warnings.append(
                f"year {yr}: predicted_rating {pred:.1f} is {delta:.1f} points above "
                f"recent historical mean {recent_mean:.1f} — check anchoring to History JSON"
            )
    return warnings


def validate_meteorologist_result(
    result: Dict,
    expected_years: List[int],
    *,
    retrieval_ids: set[str] | None = None,
    yearly_series: list | None = None,
) -> Tuple[bool, List[str]]:
    """Validate Meteorologist JSON (0–100 ratings + proof block)."""
    all_valid, invalid = validate_predictions(
        result,
        expected_years,
        rating_min=RATING_SCALE_MIN,
        rating_max=RATING_SCALE_MAX,
    )
    if "proof" not in result or not isinstance(result.get("proof"), dict):
        invalid.append("missing or invalid 'proof' object")
        all_valid = False
    else:
        claims = result["proof"].get("claims")
        if not isinstance(claims, list) or len(claims) < 1:
            invalid.append("proof.claims must be a non-empty list")
            all_valid = False
        elif retrieval_ids:
            has_any_retrieval = False
            for i, claim in enumerate(claims):
                if not isinstance(claim, dict):
                    continue
                ev = claim.get("evidence") or []
                has_grounded = any(
                    isinstance(e, dict)
                    and (
                        e.get("type") == "retrieval"
                        and e.get("ref") in retrieval_ids
                        or e.get("type") in ("yearly_stat", "trend", "future_climate")
                    )
                    for e in ev
                )
                if any(
                    isinstance(e, dict)
                    and e.get("type") == "retrieval"
                    and e.get("ref") in retrieval_ids
                    for e in ev
                ):
                    has_any_retrieval = True
                if not has_grounded and ev:
                    logger.debug("claim %s lacks retrieval/yearly evidence", i)
            if len(claims) < 2:
                invalid.append("proof.claims should contain at least 2 items for benchmark runs")
                all_valid = False
            if REQUIRE_RETRIEVAL_EVIDENCE and not has_any_retrieval:
                invalid.append(
                    "proof must cite at least one retrieval id when RAG passages were provided"
                )
                all_valid = False
    mech_ok, mech_errs = validate_mechanistic_reasoning(
        result, retrieval_ids=retrieval_ids
    )
    if not mech_ok:
        invalid.extend(mech_errs)
        all_valid = False
    rec = result.get("variety_recommendations_2080")
    if rec is not None and not isinstance(rec, list):
        invalid.append("variety_recommendations_2080 must be a list")
        all_valid = False
    elif missing_variety_recommendation_2080(result):
        invalid.append(
            "variety_recommendations_2080 must contain exactly one item with variety and rationale"
        )
        all_valid = False
    else:
        item = rec[0]
        if isinstance(item, dict) and not str(item.get("rationale") or "").strip():
            invalid.append("variety_recommendations_2080[0].rationale must be non-empty")
            all_valid = False
    return all_valid, invalid
