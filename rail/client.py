"""Thin Ollama chat wrapper with structured output, retries, and parse fallback."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from rail.config import Config

Role = Literal["evidence", "dimension", "chief"]

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"could not parse JSON object from: {text[:200]!r}")


def _audit_write(path: Path, record: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"rail: audit write failed: {e}", file=sys.stderr)


def parse_and_validate(raw: str | dict[str, Any], model: type[BaseModel]) -> dict[str, Any]:
    if isinstance(raw, dict):
        data = raw
    else:
        data = _extract_json_object(raw)
    return model.model_validate(data).model_dump()


def fail_neutral_dimension(err: str) -> dict[str, Any]:
    return {"cap": 9, "evidence": "", "rationale": f"fail-neutral: {err}"}


def chat(
    model: str,
    system: str,
    user: str,
    schema: type[BaseModel],
    cfg: Config,
    *,
    role: Role = "evidence",
) -> dict[str, Any]:
    """Call Ollama chat with JSON schema format; retry; role-aware failure."""
    import ollama

    client = ollama.Client(host=cfg.host)
    format_schema = schema.model_json_schema()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last_err: Exception | None = None
    user_content = user

    for attempt in range(3):  # initial + 2 retries
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]
        try:
            resp = client.chat(
                model=model,
                messages=messages,
                format=format_schema,
                options={
                    "temperature": 0,
                    "seed": cfg.seed,
                    "num_ctx": cfg.num_ctx,
                },
            )
            content = resp["message"]["content"]
            if cfg.audit_path:
                _audit_write(
                    cfg.audit_path,
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "role": role,
                        "model": model,
                        "attempt": attempt,
                        "request": {"system": system, "user": user_content},
                        "response": content,
                    },
                )
            return parse_and_validate(content, schema)
        except Exception as e:  # noqa: BLE001 — connection, JSON, validation
            last_err = e
            user_content = (
                f"{user}\n\nPrevious response was invalid ({e}). "
                "Respond ONLY with a single valid JSON object matching the schema."
            )

    err_msg = str(last_err) if last_err else "unknown error"
    if role == "dimension":
        return fail_neutral_dimension(err_msg)
    if role == "evidence":
        raise RuntimeError(f"evidence agent failed after retries: {err_msg}") from last_err
    # chief: caller handles fallback
    raise RuntimeError(f"chief agent failed after retries: {err_msg}") from last_err
