"""Single-shot AIRL baseline for comparison with the RAIL panel method.

Reads a prompt template file and a work-description file, composes the LLM
query, and calls Ollama once.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from rail.client import chat
from rail.config import Config, default_baseline_log_path, default_baseline_prompt_path, load_config

DEFAULT_PROMPT_PATH = default_baseline_prompt_path()
DEFAULT_LOG_PATH = default_baseline_log_path()

_FALLBACK_SYSTEM = (
    "Follow the instructions in the user message. "
    "Respond ONLY with a single JSON object matching the schema. "
    "No prose, no markdown fences."
)


class BaselineVerdict(BaseModel):
    level: int
    environment: str = ""
    decisive_evidence: str = ""
    justification: str
    applied_rules: list[str] = Field(default_factory=list)

    @field_validator("level", mode="before")
    @classmethod
    def _level(cls, v: Any) -> int:
        return max(1, min(9, int(v)))


def load_text_file(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"file is empty: {path}")
    return text


def compose_query(prompt_template: str, description: str) -> tuple[str, str]:
    """Build (system, user) messages from a prompt file and a description.

    If the template contains ``{description}``, it is substituted and the filled
    text becomes the user message (with a short system reminder).
    Otherwise the template is the system message and the description is the user
    message (fenced).
    """
    description = description.strip()
    if "{description}" in prompt_template:
        user = prompt_template.replace("{description}", description)
        return _FALLBACK_SYSTEM, user
    user = (
        "Classify the following AI/ML work description.\n\n"
        f'"""\n{description}\n"""'
    )
    return prompt_template.strip(), user


def classify_baseline(
    description: str,
    cfg: Config | None = None,
    *,
    prompt_template: str | None = None,
    prompt_path: Path | str | None = None,
) -> tuple[BaselineVerdict, dict[str, Any]]:
    """Classify using a prompt template string or file plus the description.

    Returns ``(verdict, token_usage)`` where ``prompt_pct_of_ctx`` is the
    share of configured ``num_ctx`` consumed by the prompt.
    """
    if cfg is None:
        cfg = load_config()

    if prompt_template is None:
        path = Path(prompt_path) if prompt_path else DEFAULT_PROMPT_PATH
        prompt_template = load_text_file(path)

    system, user = compose_query(prompt_template, description)
    data, usage = chat(
        cfg.model,
        system,
        user,
        BaselineVerdict,
        cfg,
        role="evidence",
    )
    return BaselineVerdict.model_validate(data), usage


def append_baseline_log(
    path: Path,
    description_path: str,
    description: str,
    verdict: BaselineVerdict,
    cfg: Config,
    *,
    prompt_path: str = "",
    token_usage: dict[str, Any] | None = None,
) -> None:
    record = {
        "id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "method": "baseline_single_shot",
        "prompt_path": prompt_path,
        "description_path": description_path,
        "description": description,
        "verdict": verdict.model_dump(),
        "model": cfg.model,
        "seed": cfg.seed,
        "token_usage": token_usage
        or {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "num_ctx": cfg.num_ctx,
            "prompt_pct_of_ctx": None,
        },
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"rail-baseline: log write failed: {e}", file=sys.stderr)
