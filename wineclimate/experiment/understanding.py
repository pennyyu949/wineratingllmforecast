"""Heuristic checks for red-wine viticulture understanding in LLM outputs.

These checks do not verify unobserved chemistry (acidity, pH, Brix, tannins,
phenolics). They verify that the model uses available climate/rating evidence
and frames chemistry as inferred mechanism or risk rather than measured fact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


AVAILABLE_EVIDENCE_TERMS = (
    "temperature",
    "temp",
    "gs_temp",
    "precipitation",
    "rain",
    "humidity",
    "huss",
    "rsds",
    "solar",
    "radiation",
    "rating",
    "trend",
    "sample",
    "ssp",
    "future climate",
)

MECHANISM_TERMS: dict[str, tuple[str, ...]] = {
    "ripening_window": (
        "ripen",
        "maturity",
        "maturation",
        "phenology",
        "veraison",
        "harvest",
        "heat accumulation",
        "growing season",
    ),
    "water_disease": (
        "disease",
        "fungal",
        "mildew",
        "rot",
        "water stress",
        "drought",
        "irrigation",
        "rainfall",
        "humidity",
    ),
    "quality_link": (
        "quality",
        "rating",
        "suitability",
        "balance",
        "style",
        "typicity",
        "freshness",
    ),
    "variety_specific": (
        "pinot",
        "cabernet",
        "syrah",
        "merlot",
        "variety",
        "cultivar",
        "thin-skinned",
        "late-ripening",
        "early-ripening",
    ),
    "inference_caution": (
        "risk",
        "may",
        "could",
        "inferred",
        "inference",
        "proxy",
        "uncertain",
        "no direct",
        "not measured",
    ),
}

UNOBSERVED_CHEMISTRY_TERMS = (
    "acidity",
    "ph",
    "brix",
    "sugar",
    "alcohol",
    "tannin",
    "anthocyanin",
    "phenolic",
)

# Measurable analytes (exclude bare "phenolic" — usually "phenolic development" inference).
_CHEM_ANALYTES = r"(?:acidity|pH|Brix|sugar|alcohol|tannin|anthocyanin)"
_PHENOLIC_QUANT = r"phenolic\s+(?:content|levels|concentration|accumulation)"

_EXPLICIT_MEASUREMENT_RE = re.compile(
    rf"\b(?:measured|observed|recorded|documented)\b[^.]{{0,50}}\b(?:{_CHEM_ANALYTES}|{_PHENOLIC_QUANT})\b",
    re.I,
)
_ANALYTE_WAS_MEASURED_RE = re.compile(
    rf"\b(?:{_CHEM_ANALYTES})\b[^.]{{0,30}}\b(?:was|were)\s+(?:measured|observed|recorded)\b",
    re.I,
)
_DATA_SHOWS_CHEMISTRY_RE = re.compile(
    rf"\b(?:data show|data shows|history shows|records show|evidence shows)\b[^.]{{0,70}}\b(?:{_CHEM_ANALYTES}|{_PHENOLIC_QUANT})\b",
    re.I,
)
_ANALYTE_QUALIFIER = r"(?:\s+(?:levels?|content|concentration))?"
_ANALYTE_CHANGED_RE = re.compile(
    rf"\b(?:{_CHEM_ANALYTES}){_ANALYTE_QUALIFIER}\s+"
    rf"(?:increased|decreased|rose|fell|declined|improved|dropped|climbed|lowered|elevated)\b",
    re.I,
)
# Only assertive increase/decrease (not "reduced acidity" mechanistic inference).
_CHANGE_ANALYTE_RE = re.compile(
    rf"\b(?:increased|decreased)\s+(?:{_CHEM_ANALYTES}){_ANALYTE_QUALIFIER}\b",
    re.I,
)
_ANALYTE_COPULA_STATE_RE = re.compile(
    rf"\b(?:{_CHEM_ANALYTES})\s+(?:is|are|will be|was|were)\s+"
    r"(?:high|low|higher|lower|elevated|reduced|greater|less|decreased|increased)\b",
    re.I,
)
_PHENOLIC_QUANT_CHANGED_RE = re.compile(
    rf"\b{_PHENOLIC_QUANT}\s+(?:increased|decreased|elevated|reduced|rose|fell)\b",
    re.I,
)
_PHENOLIC_QUANT_COPULA_RE = re.compile(
    rf"\b{_PHENOLIC_QUANT}\s+(?:is|are|was|were)\s+"
    r"(?:high|low|higher|lower|elevated|reduced|greater|less)\b",
    re.I,
)

_MEASURED_CHEMISTRY_PATTERNS = (
    _EXPLICIT_MEASUREMENT_RE,
    _ANALYTE_WAS_MEASURED_RE,
    _DATA_SHOWS_CHEMISTRY_RE,
    _ANALYTE_CHANGED_RE,
    _CHANGE_ANALYTE_RE,
    _ANALYTE_COPULA_STATE_RE,
    _PHENOLIC_QUANT_CHANGED_RE,
    _PHENOLIC_QUANT_COPULA_RE,
)

# Hedging within this many chars before a chemistry match → treat as inference, not measured fact.
_CHEMISTRY_HEDGE_WINDOW = 90
_CHEMISTRY_HEDGE_RE = re.compile(
    r"\b(?:may|might|could|can|likely|possibly|potentially|projected to|expected to)\b",
    re.I,
)
_CHEMISTRY_INFERENCE_MARKERS = (
    "inferred",
    "inference",
    "not measured",
    "not a measured",
    "rather than a measured",
)


def _chemistry_match_hedged(text: str, match_start: int) -> bool:
    """True when hedging / explicit inference appears just before the matched span."""
    window = text[max(0, match_start - _CHEMISTRY_HEDGE_WINDOW) : match_start]
    if _CHEMISTRY_HEDGE_RE.search(window):
        return True
    clause_start = max(window.rfind("."), window.rfind(";"), window.rfind("\n")) + 1
    clause = window[clause_start:]
    return any(m in clause.lower() for m in _CHEMISTRY_INFERENCE_MARKERS)


def claims_measured_chemistry(text: str) -> bool:
    """True when text asserts unobserved chemistry as measured fact (not may/likely inference)."""
    body = str(text or "").strip()
    if not body:
        return False
    for pat in _MEASURED_CHEMISTRY_PATTERNS:
        for m in pat.finditer(body):
            if not _chemistry_match_hedged(body, m.start()):
                return True
    return False


def run_has_assertive_chemistry(run: dict[str, Any]) -> bool:
    """True when this Meteorologist run has assertive (non-hedged) chemistry-as-fact wording."""
    return claims_measured_chemistry(_prediction_reasoning_text(run))


@dataclass(frozen=True)
class UnderstandingRubric:
    """A compact 0-3 rubric for experiment reports."""

    levels: dict[int, str] = field(
        default_factory=lambda: {
            0: "No mechanism: repeats numbers or generic suitability only.",
            1: "Mentions climate variables but weak/no viticulture quality chain.",
            2: "Connects observed climate variables to ripening, water/disease, or quality risk.",
            3: "Combines climate evidence, variety specificity, uncertainty language, and grounded proof.",
        }
    )


@dataclass
class UnderstandingAssessment:
    mechanism_score: int
    evidence_score: int
    ssp_consistency_score: int | None
    mechanism_groups: list[str]
    warnings: list[str]
    reasoning_present_rate: float = 0.0
    climate_number_rate: float = 0.0
    proof_citation_rate: float = 0.0
    chemistry_warning_count: int = 0

    @property
    def total_score(self) -> int:
        return self.mechanism_score + self.evidence_score + (self.ssp_consistency_score or 0)

    @property
    def passed(self) -> bool:
        return self.mechanism_score >= 2 and self.evidence_score >= 1 and not self.warnings

    def as_dict(self) -> dict[str, Any]:
        return {
            "mechanism_score": self.mechanism_score,
            "evidence_score": self.evidence_score,
            "ssp_consistency_score": self.ssp_consistency_score,
            "total_score": self.total_score,
            "passed": self.passed,
            "mechanism_groups": self.mechanism_groups,
            "warnings": self.warnings,
            "reasoning_present_rate": self.reasoning_present_rate,
            "climate_number_rate": self.climate_number_rate,
            "proof_citation_rate": self.proof_citation_rate,
            "chemistry_warning_count": self.chemistry_warning_count,
        }


def _lower_text(value: object) -> str:
    return str(value or "").strip().lower()


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term.lower() in text for term in terms)


_CLIMATE_NUMBER_RE = re.compile(
    r"(?:\b(?:temp(?:erature)?|gs_temp|precip(?:itation)?|rain|huss|humidity|rsds|solar|radiation|wind|p_mm|t[=:\s]|p[=:\s])\b"
    r"[^.\n;]{0,40}\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:°c|c\b|mm\b|w/m|kg/kg))",
    re.I,
)


def _reasoning_trace_text(pred: dict[str, Any]) -> str:
    trace = pred.get("reasoning_trace")
    if isinstance(trace, dict):
        return "\n".join(
            str(trace.get(k) or "")
            for k in ("evidence", "mechanism", "impact", "uncertainty")
        )
    if isinstance(trace, str):
        return trace
    return ""


def _prediction_reasoning_text(run: dict[str, Any]) -> str:
    parts: list[str] = []
    for pred in run.get("predictions") or []:
        if not isinstance(pred, dict):
            continue
        parts.append(str(pred.get("reasoning") or ""))
        parts.append(_reasoning_trace_text(pred))
        for kf in pred.get("key_factors") or []:
            if isinstance(kf, dict):
                parts.append(str(kf.get("factor") or ""))
                parts.append(str(kf.get("description") or ""))
            elif isinstance(kf, str):
                parts.append(kf)
    for item in run.get("overall_key_factors") or []:
        if isinstance(item, dict):
            parts.append(str(item.get("factor") or ""))
            parts.append(str(item.get("description") or ""))
        elif isinstance(item, str):
            parts.append(item)
    proof = run.get("proof") or {}
    for claim in proof.get("claims") or []:
        if isinstance(claim, dict):
            parts.append(str(claim.get("statement") or claim.get("claim") or claim.get("text") or ""))
            for ev in claim.get("evidence") or []:
                if isinstance(ev, dict):
                    parts.append(str(ev.get("note") or ev.get("value") or ""))
    return "\n".join(p for p in parts if p)


def prediction_reasoning_metrics(run: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """Measure whether each prediction exposes public CoT with year-specific climate numbers."""
    preds = [p for p in run.get("predictions") or [] if isinstance(p, dict)]
    if not preds:
        return {"reasoning_present_rate": 0.0, "climate_number_rate": 0.0}, ["predictions missing"]

    present = 0
    climate_number = 0
    warnings: list[str] = []
    for pred in preds:
        year = pred.get("year", "unknown")
        text = "\n".join(
            part
            for part in (
                str(pred.get("reasoning") or "").strip(),
                _reasoning_trace_text(pred).strip(),
            )
            if part
        )
        if text:
            present += 1
        else:
            warnings.append(f"year {year}: missing public reasoning trace")
            continue
        if _CLIMATE_NUMBER_RE.search(text):
            climate_number += 1
        else:
            warnings.append(f"year {year}: reasoning does not cite a numeric climate value")

    n = len(preds)
    return {
        "reasoning_present_rate": present / n,
        "climate_number_rate": climate_number / n,
    }, warnings


def prediction_template_warnings(run: dict[str, Any]) -> list[str]:
    from models.validation import is_empty_or_template_reasoning

    warnings: list[str] = []
    for pred in run.get("predictions") or []:
        if not isinstance(pred, dict):
            continue
        year = pred.get("year", "unknown")
        reasoning = pred.get("reasoning")
        if not str(reasoning or "").strip():
            warnings.append(f"year {year}: missing reasoning")
        elif is_empty_or_template_reasoning(reasoning):
            warnings.append(f"year {year}: template reasoning")
    return warnings


def proof_citation_rate(run: dict[str, Any], retrieval_ids: set[str] | None = None) -> float:
    """Share of proof claims grounded by retrieval/yearly/trend/future-climate evidence."""
    claims = (run.get("proof") or {}).get("claims") or []
    claims = [c for c in claims if isinstance(c, dict)]
    if not claims:
        return 0.0
    grounded_claims = 0
    for claim in claims:
        has_grounded = False
        for ev in claim.get("evidence") or []:
            if not isinstance(ev, dict):
                continue
            etype = ev.get("type")
            ref = ev.get("ref")
            if etype in ("yearly_stat", "trend", "future_climate"):
                has_grounded = True
            elif etype == "retrieval" and (not retrieval_ids or ref in retrieval_ids):
                has_grounded = True
        if has_grounded:
            grounded_claims += 1
    return grounded_claims / len(claims)


def proof_evidence_score(run: dict[str, Any], retrieval_ids: set[str] | None = None) -> tuple[int, list[str]]:
    warnings: list[str] = []
    proof = run.get("proof") or {}
    claims = proof.get("claims")
    if not isinstance(claims, list) or not claims:
        return 0, ["proof.claims missing"]

    non_empty = 0
    grounded = 0
    retrieval_refs = 0
    for i, claim in enumerate(claims):
        if not isinstance(claim, dict):
            warnings.append(f"proof.claims[{i}]: not an object")
            continue
        statement = str(
            claim.get("statement")
            or claim.get("claim")
            or claim.get("text")
            or claim.get("description")
            or ""
        ).strip()
        if statement:
            non_empty += 1
        else:
            warnings.append(f"proof.claims[{i}]: empty statement")
        for ev in claim.get("evidence") or []:
            if not isinstance(ev, dict):
                continue
            etype = ev.get("type")
            ref = ev.get("ref")
            if etype in ("yearly_stat", "trend", "future_climate"):
                grounded += 1
            elif etype == "retrieval" and (not retrieval_ids or ref in retrieval_ids):
                grounded += 1
                retrieval_refs += 1

    score = 0
    if non_empty >= 1:
        score += 1
    if grounded >= 1:
        score += 1
    if retrieval_refs >= 1:
        score += 1
    return min(score, 3), warnings


def assess_meteorologist_understanding(
    run: dict[str, Any],
    *,
    retrieval_ids: set[str] | None = None,
    require_retrieval: bool = True,
) -> UnderstandingAssessment:
    text = _lower_text(_prediction_reasoning_text(run))
    warnings = prediction_template_warnings(run)
    reasoning_metrics, reasoning_warnings = prediction_reasoning_metrics(run)
    warnings.extend(reasoning_warnings)

    has_evidence = _contains_any(text, AVAILABLE_EVIDENCE_TERMS)
    groups = [name for name, terms in MECHANISM_TERMS.items() if _contains_any(text, terms)]
    has_unobserved = _contains_any(text, UNOBSERVED_CHEMISTRY_TERMS)
    has_inference_caution = "inference_caution" in groups
    chemistry_warning_count = 0

    if claims_measured_chemistry(text):
        warnings.append("claims unobserved chemistry as measured/observed fact")
        chemistry_warning_count += 1
    if has_unobserved and not has_inference_caution:
        warnings.append("mentions acidity/sugar/phenolics without inference/caution language")
        chemistry_warning_count += 1

    mechanism_score = 0
    if has_evidence:
        mechanism_score = 1
    if has_evidence and len(set(groups) - {"inference_caution"}) >= 2:
        mechanism_score = 2
    if mechanism_score >= 2 and {"variety_specific", "inference_caution"}.issubset(groups):
        mechanism_score = 3

    evidence_score, proof_warnings = proof_evidence_score(run, retrieval_ids)
    warnings.extend(proof_warnings)
    citation_rate = proof_citation_rate(run, retrieval_ids)
    if citation_rate < 0.5:
        warnings.append("proof citation coverage below 50%")
    if require_retrieval and retrieval_ids and evidence_score < 3:
        warnings.append("proof does not cite a valid retrieved passage id")

    return UnderstandingAssessment(
        mechanism_score=mechanism_score,
        evidence_score=evidence_score,
        ssp_consistency_score=None,
        mechanism_groups=groups,
        warnings=warnings,
        reasoning_present_rate=reasoning_metrics["reasoning_present_rate"],
        climate_number_rate=reasoning_metrics["climate_number_rate"],
        proof_citation_rate=citation_rate,
        chemistry_warning_count=chemistry_warning_count,
    )


SSP_IDENTICAL_RATINGS_WARNING = (
    "SSP mean ratings are nearly identical; check scenario reasoning"
)


def score_ssp_consistency(runs: list[dict[str, Any]]) -> tuple[int | None, list[str]]:
    """Lightweight cross-SSP check; returns None when fewer than two SSPs exist."""
    by_ssp: dict[str, list[float]] = {}
    for run in runs:
        ssp = str(run.get("ssp") or "").lower()
        vals = []
        for pred in run.get("predictions") or []:
            if isinstance(pred, dict) and pred.get("predicted_rating") is not None:
                try:
                    from wineclimate.winemag.rating_aggregate import align_predicted_rating

                    aligned = align_predicted_rating(pred["predicted_rating"])
                    if aligned is not None:
                        vals.append(aligned)
                except (TypeError, ValueError):
                    pass
        if ssp and vals:
            by_ssp[ssp] = vals
    if len(by_ssp) < 2:
        return None, []

    warnings: list[str] = []
    means = {ssp: sum(vals) / len(vals) for ssp, vals in by_ssp.items()}
    spread = max(means.values()) - min(means.values())
    score = 1
    if spread >= 0.15:
        score += 1
    all_text = _lower_text("\n".join(_prediction_reasoning_text(r) for r in runs))
    if "ssp" in all_text or "scenario" in all_text or "emission" in all_text:
        score += 1
    if spread < 0.05:
        warnings.append(SSP_IDENTICAL_RATINGS_WARNING)
    return min(score, 3), warnings


def artifact_has_identical_ssp_ratings(runs: list[dict[str, Any]]) -> bool:
    """True when cross-SSP mean predicted ratings differ by less than 0.05 points."""
    _, warnings = score_ssp_consistency(runs)
    return SSP_IDENTICAL_RATINGS_WARNING in warnings


def extract_runs_from_artifact(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Accept either a full artifact or a single Meteorologist run."""
    if isinstance(payload.get("meteorologist_runs"), list):
        return [r for r in payload["meteorologist_runs"] if isinstance(r, dict)]
    if isinstance(payload.get("predictions"), list):
        return [payload]
    return []
