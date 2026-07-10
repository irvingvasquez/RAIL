"""Stage-1 and Stage-3 agent runners."""

from __future__ import annotations

from rail import prompts
from rail.client import chat
from rail.config import Config
from rail.rulebook import DIMENSIONS, DimensionSpec
from rail.schemas import (
    ChiefVerdict,
    DimensionResult,
    DimensionVerdict,
    EvidenceVerdict,
)


def run_evidence(description: str, cfg: Config) -> EvidenceVerdict:
    data = chat(
        cfg.model_for_role("evidence"),
        prompts.evidence_system(),
        prompts.evidence_user(description),
        EvidenceVerdict,
        cfg,
        role="evidence",
    )
    return EvidenceVerdict.model_validate(data)


def run_dimension(description: str, dim: DimensionSpec, cfg: Config) -> DimensionResult:
    data = chat(
        cfg.model_for_role("dimension"),
        prompts.dimension_system(dim),
        prompts.dimension_user(description),
        DimensionVerdict,
        cfg,
        role="dimension",
    )
    verdict = DimensionVerdict.model_validate(data)
    return DimensionResult(key=dim.key, name=dim.name, verdict=verdict)


def run_all_dimensions(description: str, cfg: Config) -> list[DimensionResult]:
    return [run_dimension(description, dim, cfg) for dim in DIMENSIONS]


def run_chief(
    description: str,
    evidence: EvidenceVerdict,
    dimensions: list[DimensionResult],
    l_star: int,
    binding: list[str],
    cfg: Config,
) -> ChiefVerdict:
    data = chat(
        cfg.model_for_role("chief"),
        prompts.chief_system(),
        prompts.chief_user(description, evidence, dimensions, l_star, binding),
        ChiefVerdict,
        cfg,
        role="chief",
    )
    return ChiefVerdict.model_validate(data)
