"""Pydantic JSON contracts for RAIL agent verdicts and results."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from rail.rulebook import ALLOWED_APPLIED_RULES


def _clamp_level(v: int) -> int:
    return max(1, min(9, int(v)))


class EvidenceVerdict(BaseModel):
    provisional_level: int
    environment: str
    decisive_evidence: str
    regulated_domain_flag: bool
    certification_mentioned: bool
    applied_rules: list[str] = Field(default_factory=list)
    rationale: str

    @field_validator("provisional_level", mode="before")
    @classmethod
    def _level(cls, v: Any) -> int:
        return _clamp_level(v)

    @field_validator("applied_rules", mode="before")
    @classmethod
    def _rules(cls, v: Any) -> list[str]:
        if v is None:
            return []
        rules = [str(r) for r in v]
        # R9 is expressed via flags + aggregator rho — strip if model invents it
        return [r for r in rules if r in ALLOWED_APPLIED_RULES]


class DimensionVerdict(BaseModel):
    cap: int
    evidence: str = ""
    rationale: str = ""
    # Quote-containment coercion (CR-1); defaults keep old logs schema-compatible
    coerced: bool = False
    original_cap: int | None = None
    coercion_reason: str = ""

    @field_validator("cap", mode="before")
    @classmethod
    def _cap(cls, v: Any) -> int:
        try:
            c = int(v)
        except (TypeError, ValueError):
            return 9
        return c if c in (4, 6, 9) else 9


class DimensionResult(BaseModel):
    key: str
    name: str
    verdict: DimensionVerdict


class ChiefVerdict(BaseModel):
    level: int
    agrees_with_panel: bool
    justification: str
    dissent: str = ""

    @field_validator("level", mode="before")
    @classmethod
    def _level(cls, v: Any) -> int:
        return _clamp_level(v)


class RailResult(BaseModel):
    final_level: int
    provisional_level: int
    deterministic_level: int
    applied_caps: list[str]
    justification: str
    evidence: EvidenceVerdict
    dimensions: list[DimensionResult]
    chief: ChiefVerdict | None
    model_info: dict[str, Any] = Field(default_factory=dict)
