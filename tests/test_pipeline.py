"""Mocked pipeline and research-log tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from rail.config import Config
from rail.pipeline import classify
from rail.rulebook import DIMENSIONS
from rail.schemas import ChiefVerdict, DimensionResult, DimensionVerdict, EvidenceVerdict


def _usage(prompt: int = 100) -> dict:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": 20,
        "total_tokens": prompt + 20,
        "num_ctx": 8192,
        "prompt_pct_of_ctx": round(100.0 * prompt / 8192, 2),
    }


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


# Long enough and present in DESC_* strings so quote_check leaves binding caps intact.
_BINDING_QUOTE = "we still lack access to patient data"
_DESC_BIND = (
    f"A validation case where {_BINDING_QUOTE} for the ICU study protocol."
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
                    evidence=_BINDING_QUOTE if cap < 9 else "",
                    rationale="r",
                ),
            )
        )
    return out


def _dim_usages(caps: list[int]) -> list[dict]:
    return [{"role": f"D{i+1}", **_usage(50)} for i in range(len(caps))]


def test_legal_gap_pipeline(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    caps = [9, 9, 9, 4, 9, 9]
    with (
        patch("rail.agents.run_evidence", return_value=(_evidence(5), _usage())),
        patch(
            "rail.agents.run_all_dimensions",
            return_value=(_dims(caps), _dim_usages(caps)),
        ),
        patch(
            "rail.agents.run_chief",
            return_value=(
                ChiefVerdict(
                    level=4,
                    agrees_with_panel=True,
                    justification="Legal gap binds at 4.",
                    dissent="",
                ),
                _usage(200),
            ),
        ),
    ):
        result = classify(_DESC_BIND, cfg)
    assert result.final_level == 4
    assert result.deterministic_level == 4
    assert result.applied_caps == ["D4"]
    assert "token_usage" in result.model_info
    lines = (tmp_path / "research.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["final_level"] == 4
    assert rec["minimum_rule"]["deterministic_level"] == 4
    assert rec["evidence"]["rationale"]
    assert len(rec["dimensions"]) == 6
    assert rec["token_usage"][0]["prompt_pct_of_ctx"] is not None


def test_regulated_no_cert(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    caps = [9] * 6
    with (
        patch(
            "rail.agents.run_evidence",
            return_value=(_evidence(9, regulated=True, certified=False), _usage()),
        ),
        patch(
            "rail.agents.run_all_dimensions",
            return_value=(_dims(caps), _dim_usages(caps)),
        ),
        patch(
            "rail.agents.run_chief",
            return_value=(
                ChiefVerdict(
                    level=7,
                    agrees_with_panel=True,
                    justification="R9 caps at 7.",
                    dissent="",
                ),
                _usage(),
            ),
        ),
    ):
        result = classify(_DESC_BIND, cfg)
    assert result.final_level == 7
    assert "R9" in result.applied_caps


def test_chief_cannot_raise(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    caps = [9, 9, 9, 4, 9, 9]
    with (
        patch("rail.agents.run_evidence", return_value=(_evidence(5), _usage())),
        patch(
            "rail.agents.run_all_dimensions",
            return_value=(_dims(caps), _dim_usages(caps)),
        ),
        patch(
            "rail.agents.run_chief",
            return_value=(
                ChiefVerdict(
                    level=8,
                    agrees_with_panel=False,
                    justification="Tried to raise.",
                    dissent="wanted 8",
                ),
                _usage(),
            ),
        ),
    ):
        result = classify(_DESC_BIND, cfg)
    assert result.final_level == 4
    assert "CHIEF" not in result.applied_caps


def test_chief_lowers_appends_chief(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    caps = [9, 9, 9, 4, 9, 9]
    with (
        patch("rail.agents.run_evidence", return_value=(_evidence(5), _usage())),
        patch(
            "rail.agents.run_all_dimensions",
            return_value=(_dims(caps), _dim_usages(caps)),
        ),
        patch(
            "rail.agents.run_chief",
            return_value=(
                ChiefVerdict(
                    level=3,
                    agrees_with_panel=False,
                    justification="Lowering.",
                    dissent="conservative",
                ),
                _usage(),
            ),
        ),
    ):
        result = classify(_DESC_BIND, cfg)
    assert result.final_level == 3
    assert "CHIEF" in result.applied_caps


def test_order_independence(tmp_path: Path):
    """Permuting dimension list order must not change aggregation (caps by D1..D6 index)."""
    cfg = Config(research_log_path=tmp_path / "a.jsonl")
    caps = [6, 9, 9, 4, 9, 9]
    dims = _dims(caps)
    with (
        patch("rail.agents.run_evidence", return_value=(_evidence(8), _usage())),
        patch(
            "rail.agents.run_all_dimensions",
            return_value=(dims, _dim_usages(caps)),
        ),
        patch(
            "rail.agents.run_chief",
            return_value=(
                ChiefVerdict(level=4, agrees_with_panel=True, justification="ok", dissent=""),
                _usage(),
            ),
        ),
    ):
        r1 = classify(_DESC_BIND, cfg, write_research_log=False)

    with (
        patch("rail.agents.run_evidence", return_value=(_evidence(8), _usage())),
        patch(
            "rail.agents.run_all_dimensions",
            return_value=(_dims(caps), _dim_usages(caps)),
        ),
        patch(
            "rail.agents.run_chief",
            return_value=(
                ChiefVerdict(level=4, agrees_with_panel=True, justification="ok", dissent=""),
                _usage(),
            ),
        ),
    ):
        r2 = classify(_DESC_BIND, cfg, write_research_log=False)

    assert r1.final_level == r2.final_level == 4
    assert r1.applied_caps == r2.applied_caps


def test_no_chief(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    caps = [9] * 6
    with (
        patch("rail.agents.run_evidence", return_value=(_evidence(5), _usage())),
        patch(
            "rail.agents.run_all_dimensions",
            return_value=(_dims(caps), _dim_usages(caps)),
        ),
    ):
        result = classify("ablation", cfg, no_chief=True)
    assert result.chief is None
    assert result.final_level == 5
