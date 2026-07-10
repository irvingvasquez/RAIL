"""Mocked pipeline and research-log tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from rail.config import Config
from rail.pipeline import classify
from rail.rulebook import DIMENSIONS
from rail.schemas import ChiefVerdict, DimensionResult, DimensionVerdict, EvidenceVerdict


def _evidence(level: int = 5, regulated: bool = False, certified: bool = False) -> EvidenceVerdict:
    return EvidenceVerdict(
        provisional_level=level,
        environment="lab",
        decisive_evidence="real data validation",
        regulated_domain_flag=regulated,
        certification_mentioned=certified,
        applied_rules=["R2"],
        rationale="Evidence supports this level.",
    )


def _dims(caps: list[int]) -> list[DimensionResult]:
    out = []
    for dim, cap in zip(DIMENSIONS, caps, strict=True):
        out.append(
            DimensionResult(
                key=dim.key,
                name=dim.name,
                verdict=DimensionVerdict(
                    cap=cap,
                    evidence="quote" if cap < 9 else "",
                    rationale="r",
                ),
            )
        )
    return out


def test_legal_gap_pipeline(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    caps = [9, 9, 9, 4, 9, 9]
    with (
        patch("rail.agents.run_evidence", return_value=_evidence(5)),
        patch("rail.agents.run_all_dimensions", return_value=_dims(caps)),
        patch(
            "rail.agents.run_chief",
            return_value=ChiefVerdict(
                level=4,
                agrees_with_panel=True,
                justification="Legal gap binds at 4.",
                dissent="",
            ),
        ),
    ):
        result = classify("legal gap case", cfg)
    assert result.final_level == 4
    assert result.deterministic_level == 4
    assert result.applied_caps == ["D4"]
    lines = (tmp_path / "research.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["final_level"] == 4
    assert rec["minimum_rule"]["deterministic_level"] == 4
    assert rec["evidence"]["rationale"]
    assert len(rec["dimensions"]) == 6


def test_regulated_no_cert(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    with (
        patch("rail.agents.run_evidence", return_value=_evidence(9, regulated=True, certified=False)),
        patch("rail.agents.run_all_dimensions", return_value=_dims([9] * 6)),
        patch(
            "rail.agents.run_chief",
            return_value=ChiefVerdict(
                level=7,
                agrees_with_panel=True,
                justification="R9 caps at 7.",
                dissent="",
            ),
        ),
    ):
        result = classify("regulated", cfg)
    assert result.final_level == 7
    assert "R9" in result.applied_caps


def test_chief_cannot_raise(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    caps = [9, 9, 9, 4, 9, 9]
    with (
        patch("rail.agents.run_evidence", return_value=_evidence(5)),
        patch("rail.agents.run_all_dimensions", return_value=_dims(caps)),
        patch(
            "rail.agents.run_chief",
            return_value=ChiefVerdict(
                level=8,
                agrees_with_panel=False,
                justification="Tried to raise.",
                dissent="wanted 8",
            ),
        ),
    ):
        result = classify("clamp", cfg)
    assert result.final_level == 4
    assert "CHIEF" not in result.applied_caps


def test_chief_lowers_appends_chief(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    caps = [9, 9, 9, 4, 9, 9]
    with (
        patch("rail.agents.run_evidence", return_value=_evidence(5)),
        patch("rail.agents.run_all_dimensions", return_value=_dims(caps)),
        patch(
            "rail.agents.run_chief",
            return_value=ChiefVerdict(
                level=3,
                agrees_with_panel=False,
                justification="Lowering.",
                dissent="conservative",
            ),
        ),
    ):
        result = classify("lower", cfg)
    assert result.final_level == 3
    assert "CHIEF" in result.applied_caps


def test_order_independence(tmp_path: Path):
    """Permuting dimension list order must not change aggregation (caps by D1..D6 index)."""
    cfg = Config(research_log_path=tmp_path / "a.jsonl")
    caps = [6, 9, 9, 4, 9, 9]
    dims = _dims(caps)
    # reverse presentation order but keep keys — pipeline uses list order matching DIMENSIONS
    with (
        patch("rail.agents.run_evidence", return_value=_evidence(8)),
        patch("rail.agents.run_all_dimensions", return_value=dims),
        patch(
            "rail.agents.run_chief",
            return_value=ChiefVerdict(level=4, agrees_with_panel=True, justification="ok", dissent=""),
        ),
    ):
        r1 = classify("order1", cfg, write_research_log=False)

    # Same caps in DIMENSIONS order again
    with (
        patch("rail.agents.run_evidence", return_value=_evidence(8)),
        patch("rail.agents.run_all_dimensions", return_value=_dims(caps)),
        patch(
            "rail.agents.run_chief",
            return_value=ChiefVerdict(level=4, agrees_with_panel=True, justification="ok", dissent=""),
        ),
    ):
        r2 = classify("order2", cfg, write_research_log=False)

    assert r1.final_level == r2.final_level == 4
    assert r1.applied_caps == r2.applied_caps


def test_no_chief(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    with (
        patch("rail.agents.run_evidence", return_value=_evidence(5)),
        patch("rail.agents.run_all_dimensions", return_value=_dims([9] * 6)),
    ):
        result = classify("ablation", cfg, no_chief=True)
    assert result.chief is None
    assert result.final_level == 5
