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


def empty_token_usage(num_ctx: int) -> dict[str, Any]:
    return {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "num_ctx": num_ctx,
        "prompt_pct_of_ctx": None,
    }


def token_usage_from_response(resp: Any, num_ctx: int) -> dict[str, Any]:
    """Extract Ollama prompt/completion counts; pct is vs configured num_ctx."""

    def _get(key: str) -> int | None:
        if resp is None:
            return None
        if isinstance(resp, dict):
            val = resp.get(key)
        else:
            val = getattr(resp, key, None)
        if val is None:
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    prompt = _get("prompt_eval_count")
    completion = _get("eval_count")
    total = None
    if prompt is not None or completion is not None:
        total = (prompt or 0) + (completion or 0)
    pct = None
    if prompt is not None and num_ctx > 0:
        pct = round(100.0 * prompt / num_ctx, 2)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "num_ctx": num_ctx,
        "prompt_pct_of_ctx": pct,
    }


def chat(
    model: str,
    system: str,
    user: str,
    schema: type[BaseModel],
    cfg: Config,
    *,
    role: Role = "evidence",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call Ollama chat with JSON schema format; retry; role-aware failure.

    Returns ``(parsed_payload, token_usage)``. ``prompt_pct_of_ctx`` is
    prompt_tokens / num_ctx * 100 (configured context window for the call).
    """
    import ollama

    client = ollama.Client(host=cfg.host)
    format_schema = schema.model_json_schema()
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
            if isinstance(resp, dict):
                content = resp["message"]["content"]
            else:
                content = resp.message.content
            usage = token_usage_from_response(resp, cfg.num_ctx)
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
                        "token_usage": usage,
                    },
                )
            return parse_and_validate(content, schema), usage
        except Exception as e:  # noqa: BLE001 — connection, JSON, validation
            last_err = e
            user_content = (
                f"{user}\n\nPrevious response was invalid ({e}). "
                "Respond ONLY with a single valid JSON object matching the schema."
            )

    err_msg = str(last_err) if last_err else "unknown error"
    usage = empty_token_usage(cfg.num_ctx)
    if role == "dimension":
        return fail_neutral_dimension(err_msg), usage
    if role == "evidence":
        raise RuntimeError(f"evidence agent failed after retries: {err_msg}") from last_err
    raise RuntimeError(f"chief agent failed after retries: {err_msg}") from last_err
