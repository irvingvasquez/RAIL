"""Tests for JSON-backed expert prompts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rail.prompts import (
    DEFAULT_EXPERT_PROMPTS_PATH,
    clear_prompt_cache,
    dimension_system,
    evidence_system,
    evidence_user,
    load_expert_prompts,
)
from rail.rulebook import DIMENSIONS
from rail.schemas import DimensionResult, DimensionVerdict, EvidenceVerdict
from rail.prompts import chief_user


@pytest.fixture(autouse=True)
def _clear_cache():
    clear_prompt_cache()
    yield
    clear_prompt_cache()


def test_default_json_has_all_experts():
    data = load_expert_prompts(DEFAULT_EXPERT_PROMPTS_PATH)
    for key in ("evidence", "D1", "D2", "D3", "D4", "D5", "D6", "chief"):
        assert key in data
        assert "system" in data[key] and "user" in data[key]


def test_evidence_loads_from_json():
    sys = evidence_system()
    assert "Evidence Expert" in sys
    user = evidence_user("hello world")
    assert "hello world" in user


def test_dimension_prompts_per_expert():
    for dim in DIMENSIONS:
        text = dimension_system(dim)
        assert dim.key in text or dim.name in text


def test_custom_prompts_file(tmp_path: Path):
    custom = {
        "evidence": {
            "system": "CUSTOM EVIDENCE SYSTEM",
            "user": "DESC={description}",
        },
        "D1": {"system": "D1sys", "user": "{description}"},
        "D2": {"system": "D2sys", "user": "{description}"},
        "D3": {"system": "D3sys", "user": "{description}"},
        "D4": {"system": "D4sys", "user": "{description}"},
        "D5": {"system": "D5sys", "user": "{description}"},
        "D6": {"system": "D6sys", "user": "{description}"},
        "chief": {"system": "CHIEFsys", "user": "{description}\n{panel_report}\n{l_star}\n{binding}"},
    }
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(custom), encoding="utf-8")
    assert evidence_system(prompts_path=path) == "CUSTOM EVIDENCE SYSTEM"
    assert evidence_user("x", prompts_path=path) == "DESC=x"

    ev = EvidenceVerdict(
        provisional_level=5,
        environment="lab",
        decisive_evidence="e",
        regulated_domain_flag=False,
        certification_mentioned=False,
        applied_rules=[],
        rationale="r",
    )
    dims = [
        DimensionResult(
            key="D1",
            name="Specification",
            verdict=DimensionVerdict(cap=9, evidence="", rationale=""),
        )
    ]
    cu = chief_user("desc", ev, dims, 5, [], prompts_path=path)
    assert "desc" in cu
    assert "Evidence Expert" in cu or "provisional_level" in cu
