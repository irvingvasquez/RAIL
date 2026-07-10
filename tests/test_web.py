"""Web API and UI tests with mocked pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rail.config import Config
from rail.schemas import (
    ChiefVerdict,
    DimensionResult,
    DimensionVerdict,
    EvidenceVerdict,
    RailResult,
)
from rail.web import create_app


def _fake_result() -> RailResult:
    return RailResult(
        final_level=4,
        provisional_level=5,
        deterministic_level=4,
        applied_caps=["D4"],
        justification="Legal gap binds.",
        evidence=EvidenceVerdict(
            provisional_level=5,
            environment="lab",
            decisive_evidence="real data",
            regulated_domain_flag=False,
            certification_mentioned=False,
            applied_rules=["R2"],
            rationale="PoC on real data.",
        ),
        dimensions=[
            DimensionResult(
                key=f"D{i}",
                name=n,
                verdict=DimensionVerdict(
                    cap=4 if i == 4 else 9,
                    evidence="no approvals" if i == 4 else "",
                    rationale="r",
                ),
            )
            for i, n in enumerate(
                [
                    "Specification",
                    "Data existence",
                    "Data format & quality",
                    "Data legality",
                    "Expert knowledge",
                    "Algorithmic",
                ],
                start=1,
            )
        ],
        chief=ChiefVerdict(
            level=4,
            agrees_with_panel=True,
            justification="Legal gap binds.",
            dissent="",
        ),
        model_info={"seed": 7},
    )


def test_index_and_api_classify(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    app = create_app(cfg)
    client = TestClient(app)

    r = client.get("/")
    assert r.status_code == 200
    assert "RAIL" in r.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert "model" in health.json()

    with patch("rail.web.run_classify_service", return_value=_fake_result()) as mock_run:
        resp = client.post(
            "/api/classify",
            json={"description": "A system with unclear data legality."},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["final_level"] == 4
    assert body["applied_caps"] == ["D4"]
    mock_run.assert_called_once()


def test_html_classify(tmp_path: Path):
    cfg = Config(research_log_path=tmp_path / "research.jsonl")
    app = create_app(cfg)
    client = TestClient(app)

    with patch("rail.web.run_classify_service", return_value=_fake_result()):
        resp = client.post(
            "/classify",
            data={"description": "test description for form"},
        )
    assert resp.status_code == 200
    assert "AIRL 4" in resp.text
    assert "Data legality" in resp.text
