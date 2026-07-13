"""Append-only research JSONL log for expert comments and aggregation."""

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rail.aggregate import rho
from rail.schemas import RailResult


def build_research_record(description: str, result: RailResult) -> dict[str, Any]:
    ev = result.evidence
    return {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "description": description,
        "evidence": ev.model_dump(),
        "dimensions": [
            {
                "key": d.key,
                "name": d.name,
                "cap": d.verdict.cap,
                "evidence": d.verdict.evidence,
                "rationale": d.verdict.rationale,
            }
            for d in result.dimensions
        ],
        "minimum_rule": {
            "deterministic_level": result.deterministic_level,
            "applied_caps": [c for c in result.applied_caps if c != "CHIEF"],
            "rho": rho(ev.regulated_domain_flag, ev.certification_mentioned),
        },
        "chief": result.chief.model_dump() if result.chief else None,
        "final_level": result.final_level,
        "justification": result.justification,
        "model_info": result.model_info,
    }


def append_research_log(path: Path, description: str, result: RailResult) -> dict[str, Any] | None:
    """Write one research record. Best-effort: log errors to stderr, never raise."""
    record = build_research_record(description, result)
    # Surface token usage at top level for easier grepping
    token_usage = result.model_info.get("token_usage")
    if token_usage is not None:
        record["token_usage"] = token_usage
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
    except OSError as e:
        print(f"rail: research log write failed: {e}", file=sys.stderr)
        return None
