"""Stage-1 and Stage-3 agent runners."""

from __future__ import annotations

from typing import Any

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


def _pp(cfg: Config) -> str:
    return str(cfg.expert_prompts_path)


def run_evidence(description: str, cfg: Config) -> tuple[EvidenceVerdict, dict[str, Any]]:
    data, usage = chat(
        cfg.model_for_role("evidence"),
        prompts.evidence_system(prompts_path=_pp(cfg)),
        prompts.evidence_user(description, prompts_path=_pp(cfg)),
        EvidenceVerdict,
        cfg,
        role="evidence",
    )
    return EvidenceVerdict.model_validate(data), usage


def run_dimension(
    description: str, dim: DimensionSpec, cfg: Config
) -> tuple[DimensionResult, dict[str, Any]]:
    data, usage = chat(
        cfg.model_for_role("dimension"),
        prompts.dimension_system(dim, prompts_path=_pp(cfg)),
        prompts.dimension_user(description, dim, prompts_path=_pp(cfg)),
        DimensionVerdict,
        cfg,
        role="dimension",
    )
    verdict = DimensionVerdict.model_validate(data)
    return DimensionResult(key=dim.key, name=dim.name, verdict=verdict), usage


def run_all_dimensions(
    description: str, cfg: Config
) -> tuple[list[DimensionResult], list[dict[str, Any]]]:
    results: list[DimensionResult] = []
    usages: list[dict[str, Any]] = []
    for dim in DIMENSIONS:
        result, usage = run_dimension(description, dim, cfg)
        results.append(result)
        usages.append({"role": dim.key, **usage})
    return results, usages


def run_chief(
    description: str,
    evidence: EvidenceVerdict,
    dimensions: list[DimensionResult],
    l_star: int,
    binding: list[str],
    cfg: Config,
) -> tuple[ChiefVerdict, dict[str, Any]]:
    data, usage = chat(
        cfg.model_for_role("chief"),
        prompts.chief_system(prompts_path=_pp(cfg)),
        prompts.chief_user(
            description,
            evidence,
            dimensions,
            l_star,
            binding,
            prompts_path=_pp(cfg),
        ),
        ChiefVerdict,
        cfg,
        role="chief",
    )
    return ChiefVerdict.model_validate(data), usage
