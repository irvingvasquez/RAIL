"""Prompt builders for Evidence, Dimension, and Chief experts.

Templates are loaded from a single JSON file (default
``prompts/rail_experts_claude_v6.json``) with keys ``evidence``, ``D1``…``D6``,
and ``chief``. Each entry has ``system`` and ``user`` strings. Supported
placeholders:

- ``{description}`` — work description
- ``{panel_report}`` — structured panel summary (chief user only)
- ``{l_star}`` / ``{binding}`` — deterministic recommendation (chief user only)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rail.config import default_expert_prompts_path
from rail.rulebook import DimensionSpec
from rail.schemas import DimensionResult, EvidenceVerdict

DEFAULT_EXPERT_PROMPTS_PATH = default_expert_prompts_path()

_REQUIRED_KEYS = ("evidence", "D1", "D2", "D3", "D4", "D5", "D6", "chief")

_cache_path: Path | None = None
_cache_data: dict[str, Any] | None = None


def clear_prompt_cache() -> None:
    global _cache_path, _cache_data
    _cache_path = None
    _cache_data = None


def load_expert_prompts(path: Path | str | None = None) -> dict[str, Any]:
    """Load and cache the expert-prompts JSON."""
    global _cache_path, _cache_data
    p = Path(path) if path else DEFAULT_EXPERT_PROMPTS_PATH
    p = p.resolve() if p.exists() else p
    if _cache_data is not None and _cache_path == p:
        return _cache_data
    if not p.is_file():
        raise FileNotFoundError(f"expert prompts JSON not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    for key in _REQUIRED_KEYS:
        if key not in data:
            raise KeyError(f"expert prompts JSON missing key {key!r} in {p}")
        entry = data[key]
        if not isinstance(entry, dict) or "system" not in entry or "user" not in entry:
            raise KeyError(f"expert {key!r} must have 'system' and 'user' strings in {p}")
    _cache_path = p
    _cache_data = data
    return data


def _entry(expert: str, path: Path | str | None = None) -> dict[str, Any]:
    return load_expert_prompts(path)[expert]


def _format(template: str, **kwargs: object) -> str:
    # Use replace for known keys so literal braces in prompts don't break
    out = template
    for key, value in kwargs.items():
        out = out.replace("{" + key + "}", str(value))
    return out


def evidence_system(*, prompts_path: Path | str | None = None) -> str:
    return _entry("evidence", prompts_path)["system"]


def evidence_user(description: str, *, prompts_path: Path | str | None = None) -> str:
    return _format(_entry("evidence", prompts_path)["user"], description=description)


def dimension_system(dim: DimensionSpec, *, prompts_path: Path | str | None = None) -> str:
    return _entry(dim.key, prompts_path)["system"]


def dimension_user(
    description: str,
    dim: DimensionSpec | None = None,
    *,
    prompts_path: Path | str | None = None,
) -> str:
    key = dim.key if dim is not None else "D1"
    # Prefer the matching dimension's user template; all default to {description}
    try:
        tmpl = _entry(key, prompts_path)["user"]
    except KeyError:
        tmpl = "{description}"
    return _format(tmpl, description=description)


def chief_system(*, prompts_path: Path | str | None = None) -> str:
    return _entry("chief", prompts_path)["system"]


def _panel_report(evidence: EvidenceVerdict, dimensions: list[DimensionResult]) -> str:
    dim_lines = []
    for d in dimensions:
        quote = d.verdict.evidence.strip() if d.verdict.evidence.strip() else "(silent)"
        v = d.verdict
        if v.coerced and v.original_cap is not None:
            cap_label = (
                f"cap={v.cap} (coerced from {v.original_cap}: {v.coercion_reason})"
            )
        else:
            cap_label = f"cap={v.cap}"
        dim_lines.append(f"- {d.key} ({d.name}): {cap_label}, evidence={quote}")
    dims_block = "\n".join(dim_lines)
    return f"""Evidence Expert:
  provisional_level={evidence.provisional_level}
  environment={evidence.environment}
  decisive_evidence={evidence.decisive_evidence}
  regulated_domain_flag={evidence.regulated_domain_flag}
  certification_mentioned={evidence.certification_mentioned}
  applied_rules={evidence.applied_rules}
  rationale={evidence.rationale}

Dimension experts:
{dims_block}"""


def chief_user(
    description: str,
    evidence: EvidenceVerdict,
    dimensions: list[DimensionResult],
    l_star: int,
    binding: list[str],
    *,
    prompts_path: Path | str | None = None,
) -> str:
    binding_str = ", ".join(binding) if binding else "(none)"
    return _format(
        _entry("chief", prompts_path)["user"],
        description=description,
        panel_report=_panel_report(evidence, dimensions),
        l_star=l_star,
        binding=binding_str,
    )
