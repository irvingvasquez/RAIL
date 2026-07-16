"""Deterministic quote-containment enforcement for dimension caps (CR-1)."""

from __future__ import annotations

import re
import unicodedata

from rail.schemas import DimensionResult, DimensionVerdict

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_quote(s: str) -> str:
    """Normalize text for verbatim quote containment checks.

    NFC + casefold + collapse whitespace; accents preserved; soft hyphens removed.
    """
    text = unicodedata.normalize("NFC", s or "")
    text = text.replace("\u00ad", "")
    text = text.casefold()
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def enforce_quote_containment(
    description: str,
    dims: list[DimensionResult],
    min_chars: int = 15,
    min_words: int = 3,
) -> list[DimensionResult]:
    """Coerce cap < 9 to 9 when evidence is empty, too short, or not in the description.

    Cap 9 is never touched. Evidence Expert is not checked here (caller scopes D1–D6).
    """
    norm_desc = normalize_for_quote(description)
    out: list[DimensionResult] = []
    for dim in dims:
        v = dim.verdict
        if v.cap >= 9:
            out.append(dim)
            continue

        norm_ev = normalize_for_quote(v.evidence)
        reason = ""
        if not norm_ev:
            reason = "empty_evidence"
        elif len(norm_ev) < min_chars or len(norm_ev.split()) < min_words:
            reason = "quote_too_short"
        elif norm_ev not in norm_desc:
            reason = "quote_not_in_text"

        if not reason:
            out.append(dim)
            continue

        coerced = DimensionVerdict(
            cap=9,
            evidence=v.evidence,
            rationale=v.rationale,
            coerced=True,
            original_cap=v.cap,
            coercion_reason=reason,
        )
        out.append(DimensionResult(key=dim.key, name=dim.name, verdict=coerced))
    return out
