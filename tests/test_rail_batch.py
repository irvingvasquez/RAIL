"""Tests for RAIL folder batch (mocked classify)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from rail.rail_batch import run_rail_batch
from rail.schemas import (
    ChiefVerdict,
    DimensionResult,
    DimensionVerdict,
    EvidenceVerdict,
    RailResult,
)


def _fake_result() -> RailResult:
    return RailResult(
        final_level=4,
        provisional_level=5,
        deterministic_level=4,
        applied_caps=["D4"],
        justification="Legal gap.",
        evidence=EvidenceVerdict(
            provisional_level=5,
            environment="lab",
            decisive_evidence="x",
            regulated_domain_flag=False,
            certification_mentioned=False,
            applied_rules=["R2"],
            rationale="r",
        ),
        dimensions=[
            DimensionResult(
                key="D1",
                name="Specification",
                verdict=DimensionVerdict(cap=9, evidence="", rationale=""),
            )
        ],
        chief=ChiefVerdict(
            level=4,
            agrees_with_panel=True,
            justification="Legal gap.",
            dissent="",
        ),
        model_info={"seed": 7},
    )


def test_run_rail_batch_writes_json(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "one.txt").write_text("Description one.", encoding="utf-8")
    (data / "two.txt").write_text("Description two.", encoding="utf-8")

    prompts = tmp_path / "prompts.json"
    # minimal valid expert prompts file for config check
    prompts.write_text(
        json.dumps(
            {
                "evidence": {"system": "s", "user": "{description}"},
                "D1": {"system": "s", "user": "{description}"},
                "D2": {"system": "s", "user": "{description}"},
                "D3": {"system": "s", "user": "{description}"},
                "D4": {"system": "s", "user": "{description}"},
                "D5": {"system": "s", "user": "{description}"},
                "D6": {"system": "s", "user": "{description}"},
                "chief": {"system": "s", "user": "{description}"},
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out.json"

    with patch("rail.rail_batch.classify", return_value=_fake_result()):
        payload = run_rail_batch(
            data,
            out,
            prompts_path=prompts,
            write_research_log=False,
        )

    assert out.is_file()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["method"] == "rail_panel"
    assert loaded["count"] == 2
    assert loaded["results"][0]["result"]["final_level"] == 4
    assert payload["error_count"] == 0
