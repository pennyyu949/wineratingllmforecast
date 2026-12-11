"""Log Meteorologist prompts and reasoning for experiment traceability."""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from models.validation import proof_claim_statement

_LOG_PROMPT = os.environ.get("LOG_METEOROLOGIST_PROMPT", "0").strip().lower() in (
    "1",
    "true",
    "yes",
)
_REASONING_SNIPPET = int(os.environ.get("LOG_METEOROLOGIST_REASONING_MAX_CHARS", "1200"))


def _snippet(text: str, *, max_chars: int | None = None) -> str:
    limit = max_chars if max_chars is not None else _REASONING_SNIPPET
    t = str(text or "").strip().replace("\n", " ")
    if len(t) <= limit:
        return t
    return t[: max(limit - 3, 0)].rstrip() + "..."


def _overall_factor_fields(item: object) -> tuple[str, str, str] | None:
    if isinstance(item, dict):
        factor = str(item.get("factor") or item.get("name") or "").strip() or "?"
        importance = str(item.get("importance") or item.get("impact") or "—").strip()
        description = str(item.get("description") or item.get("detail") or "").strip()
        return factor, importance, description
    if isinstance(item, str) and item.strip():
        name = item.strip()
        return name, "medium", name
    return None


def _description_informative(factor: str, description: str) -> bool:
    """True when description adds detail beyond repeating the factor name."""
    f = factor.strip().lower()
    d = description.strip().lower()
    if not d or len(d) < 24:
        return False
    if d == f:
        return False
    if d.startswith(f) and len(d) - len(f) < 16:
        return False
    return True


def log_meteorologist_prompt(logger: logging.Logger, prompt: str, *, model_key: str | None = None) -> None:
    """Log full prompt when ``LOG_METEOROLOGIST_PROMPT=1``; always log size at DEBUG."""
    logger.debug("Meteorologist prompt (%s chars)%s", len(prompt), f" model={model_key}" if model_key else "")
    if not _LOG_PROMPT:
        return
    header = f"Meteorologist prompt begin (model={model_key})" if model_key else "Meteorologist prompt begin"
    logger.info("%s\n%s\nMeteorologist prompt end (%s chars)", header, prompt, len(prompt))


def log_meteorologist_reasoning(
    logger: logging.Logger,
    raw: dict[str, Any],
    *,
    ssp: str | None = None,
    model_key: str | None = None,
) -> None:
    """Write per-year reasoning, proof claims, and overall_key_factors to the run log."""
    if not isinstance(raw, dict):
        return
    head = "Meteorologist response"
    parts = [head]
    if model_key:
        parts.append(f"model={model_key}")
    if ssp:
        parts.append(f"ssp={ssp}")
    logger.info(" — ".join(parts))

    preds = raw.get("predictions") or []
    if preds:
        logger.info("Predictions (%s years):", len(preds))
        for p in sorted(preds, key=lambda x: int(x.get("year") or 0)):
            if not isinstance(p, dict):
                continue
            year = p.get("year")
            rating = p.get("predicted_rating")
            suit = p.get("growth_suitability")
            conf = p.get("confidence")
            reasoning = _snippet(str(p.get("reasoning") or ""))
            kf = p.get("key_factors") or []
            kf_names = []
            for item in kf[:5]:
                if isinstance(item, dict):
                    kf_names.append(str(item.get("factor") or item.get("name") or "?"))
                elif isinstance(item, str):
                    kf_names.append(item)
            kf_txt = f" key_factors=[{', '.join(kf_names)}]" if kf_names else ""
            logger.info(
                "  %s: rating=%s suitability=%s confidence=%s | %s%s",
                year,
                rating,
                suit,
                conf,
                reasoning or "(no reasoning)",
                kf_txt,
            )

    proof = raw.get("proof") or {}
    claims = proof.get("claims") if isinstance(proof, dict) else []
    if claims:
        logger.info("Proof claims (%s):", len(claims))
        for i, c in enumerate(claims, 1):
            if not isinstance(c, dict):
                continue
            stmt = _snippet(proof_claim_statement(c), max_chars=800)
            evidence = c.get("evidence") or []
            ev_bits: list[str] = []
            for ev in evidence:
                if not isinstance(ev, dict):
                    continue
                parts = [str(ev.get("type") or "evidence")]
                if ev.get("ref"):
                    parts.append(f"ref={ev['ref']}")
                if ev.get("field"):
                    parts.append(f"field={ev['field']}")
                if ev.get("note"):
                    parts.append(_snippet(str(ev["note"]), max_chars=120))
                ev_bits.append("|".join(parts))
            ref_txt = f" evidence=[{'; '.join(ev_bits)}]" if ev_bits else ""
            if not stmt:
                logger.info("  %s. (no statement text from model)%s", i, ref_txt)
            else:
                logger.info("  %s. %s%s", i, stmt, ref_txt)

    overall = raw.get("overall_key_factors") or []
    if overall:
        _log_overall_key_factors(logger, overall)

    recs = raw.get("variety_recommendations_2080") or []
    if recs:
        logger.info("Top variety recommendation 2080:")
        for r in recs[:1]:
            if isinstance(r, dict):
                logger.info(
                    "  %s (score=%s): %s",
                    r.get("variety"),
                    r.get("suitability_score"),
                    _snippet(str(r.get("rationale") or ""), max_chars=300),
                )

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Meteorologist raw JSON (truncated): %s",
            json.dumps(raw, ensure_ascii=False)[:4000],
        )


def _log_overall_key_factors(logger: logging.Logger, overall: list) -> None:
    """Log overall_key_factors; collapse name-only placeholders from the model."""
    detailed: list[tuple[int, str, str, str]] = []
    shallow: list[tuple[str, str]] = []

    for i, item in enumerate(overall[:7], 1):
        fields = _overall_factor_fields(item)
        if not fields:
            continue
        factor, importance, description = fields
        if _description_informative(factor, description):
            detailed.append((i, factor, importance, description))
        else:
            shallow.append((factor, importance))

    if not detailed and shallow:
        by_imp: dict[str, list[str]] = {}
        for factor, importance in shallow:
            by_imp.setdefault(importance, []).append(factor)
        parts = []
        for imp in ("high", "medium", "low"):
            names = by_imp.get(imp)
            if names:
                parts.append(f"{imp}: {', '.join(names)}")
        for imp, names in by_imp.items():
            if imp not in ("high", "medium", "low"):
                parts.append(f"{imp}: {', '.join(names)}")
        logger.info(
            "Overall key factors (%s names only, no detail from model): %s",
            len(shallow),
            "; ".join(parts) if parts else ", ".join(f for f, _ in shallow),
        )
        return

    logger.info("Overall key factors (%s):", len(detailed) + len(shallow))
    for i, factor, importance, description in detailed:
        logger.info(
            "  %s. %s (%s): %s",
            i,
            factor,
            importance,
            _snippet(description, max_chars=400),
        )
    if shallow:
        logger.info(
            "  (+ %s more: %s)",
            len(shallow),
            ", ".join(f"{f} [{imp}]" for f, imp in shallow),
        )
