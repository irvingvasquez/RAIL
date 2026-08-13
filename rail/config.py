"""Runtime configuration for RAIL."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

Profile = Literal["single", "hetero"]

DEFAULT_EXPERT_PROMPTS_REL = "prompts/rail_experts_claude_v6.json"
DEFAULT_RESEARCH_LOG_REL = "logs/rail_research.jsonl"
DEFAULT_BASELINE_PROMPT_REL = "prompts/baseline_general.txt"
DEFAULT_BASELINE_LOG_REL = "logs/rail_baseline.jsonl"

# Backward-compatible alias (relative path string; resolved via repo_root()).
DEFAULT_EXPERT_PROMPTS = DEFAULT_EXPERT_PROMPTS_REL


def repo_root() -> Path:
    """Clone root: the directory that contains the ``rail`` package."""
    return Path(__file__).resolve().parent.parent


def default_expert_prompts_path() -> Path:
    return repo_root() / DEFAULT_EXPERT_PROMPTS_REL


def default_research_log_path() -> Path:
    return repo_root() / DEFAULT_RESEARCH_LOG_REL


def default_baseline_prompt_path() -> Path:
    return repo_root() / DEFAULT_BASELINE_PROMPT_REL


def default_baseline_log_path() -> Path:
    return repo_root() / DEFAULT_BASELINE_LOG_REL


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _env_path(name: str, default: Path) -> Path:
    """Env override as given (absolute or CWD-relative); default is repo-rooted."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return Path(raw)


@dataclass
class Config:
    host: str = "http://localhost:11434"
    model: str = "qwen3:32b"
    dim_model: str = "qwen3:14b"
    profile: Profile = "single"
    num_ctx: int = 8192
    temperature: float = 0.0  # always 0; not overridable to non-zero
    seed: int = 7
    parallel: int = 1
    audit_path: Path | None = None
    research_log_path: Path = field(default_factory=default_research_log_path)
    expert_prompts_path: Path = field(default_factory=default_expert_prompts_path)
    quote_check: bool = True
    web_host: str = "0.0.0.0"
    web_port: int = 8000

    def model_for_role(self, role: str) -> str:
        if self.profile == "hetero" and role == "dimension":
            return self.dim_model
        return self.model

    def with_overrides(self, **kwargs: object) -> Config:
        return replace(self, **kwargs)


def load_config(**overrides: object) -> Config:
    """Build Config from environment variables, then apply explicit overrides."""
    profile = os.environ.get("RAIL_PROFILE", "single")
    if profile not in ("single", "hetero"):
        profile = "single"

    audit = os.environ.get("RAIL_AUDIT")

    cfg = Config(
        host=os.environ.get("OLLAMA_HOST", os.environ.get("RAIL_OLLAMA_HOST", "http://localhost:11434")),
        model=os.environ.get("RAIL_MODEL", "qwen3:32b"),
        dim_model=os.environ.get("RAIL_DIM_MODEL", "qwen3:14b"),
        profile=profile,  # type: ignore[arg-type]
        num_ctx=int(os.environ.get("RAIL_NUM_CTX", "8192")),
        seed=int(os.environ.get("RAIL_SEED", "7")),
        research_log_path=_env_path("RAIL_RESEARCH_LOG", default_research_log_path()),
        audit_path=Path(audit) if audit else None,
        expert_prompts_path=_env_path("RAIL_EXPERT_PROMPTS", default_expert_prompts_path()),
        quote_check=_env_bool("RAIL_QUOTE_CHECK", True),
        web_host=os.environ.get("RAIL_WEB_HOST", "0.0.0.0"),
        web_port=int(os.environ.get("RAIL_WEB_PORT", "8000")),
    )
    # temperature is always 0
    cfg.temperature = 0.0
    if overrides:
        # never allow non-zero temperature
        overrides = {k: v for k, v in overrides.items() if k != "temperature" or v == 0}
        cfg = cfg.with_overrides(**overrides)
        cfg.temperature = 0.0
    return cfg
