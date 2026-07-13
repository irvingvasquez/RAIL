"""Parsing and fail-neutral tests (no Ollama)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from rail.client import fail_neutral_dimension, parse_and_validate
from rail.config import Config
from rail.schemas import DimensionVerdict, EvidenceVerdict


def test_parse_fenced_json():
    raw = '```json\n{"cap": 4, "evidence": "no approvals", "rationale": "legal gap"}\n```'
    data = parse_and_validate(raw, DimensionVerdict)
    assert data["cap"] == 4


def test_parse_noisy_json():
    raw = 'Here you go:\n{"cap": 6, "evidence": "partial", "rationale": "x"}\nThanks!'
    data = parse_and_validate(raw, DimensionVerdict)
    assert data["cap"] == 6


def test_bad_cap_coerced_to_9():
    data = parse_and_validate(
        {"cap": 5, "evidence": "", "rationale": "bad"},
        DimensionVerdict,
    )
    assert data["cap"] == 9


def test_evidence_strips_r9():
    data = parse_and_validate(
        {
            "provisional_level": 7,
            "environment": "pilot",
            "decisive_evidence": "field trial",
            "regulated_domain_flag": True,
            "certification_mentioned": False,
            "applied_rules": ["R2", "R9", "R3"],
            "rationale": "regulated pilot",
        },
        EvidenceVerdict,
    )
    assert data["applied_rules"] == ["R2", "R3"]


def test_fail_neutral_helper():
    d = fail_neutral_dimension("boom")
    assert d["cap"] == 9
    assert "fail-neutral" in d["rationale"]


def test_chat_dimension_fail_neutral():
    from rail import client as client_mod

    cfg = Config()
    mock_client = MagicMock()
    mock_client.chat.side_effect = ConnectionError("down")

    with patch("ollama.Client", return_value=mock_client):
        result, usage = client_mod.chat(
            "m",
            "sys",
            "user",
            DimensionVerdict,
            cfg,
            role="dimension",
        )
    assert result["cap"] == 9
    assert "fail-neutral" in result["rationale"]
    assert usage["num_ctx"] == cfg.num_ctx
    assert usage["prompt_pct_of_ctx"] is None


def test_chat_evidence_raises():
    from rail import client as client_mod

    cfg = Config()
    mock_client = MagicMock()
    mock_client.chat.side_effect = ConnectionError("down")

    with patch("ollama.Client", return_value=mock_client):
        with pytest.raises(RuntimeError, match="evidence agent failed"):
            client_mod.chat(
                "m",
                "sys",
                "user",
                EvidenceVerdict,
                cfg,
                role="evidence",
            )
