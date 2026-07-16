"""Unit tests for CR-1 quote-containment enforcement."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from rail.aggregate import finalize
from rail.config import Config
from rail.pipeline import classify
from rail.quote_check import enforce_quote_containment, normalize_for_quote
from rail.schemas import ChiefVerdict, DimensionResult, DimensionVerdict, EvidenceVerdict


def _dim(key: str, name: str, cap: int, evidence: str) -> DimensionResult:
    return DimensionResult(
        key=key,
        name=name,
        verdict=DimensionVerdict(cap=cap, evidence=evidence, rationale="r"),
    )


def test_normalize_preserves_accents_and_collapses_ws():
    s = "  Modelo\u00ad\n  de\tvisión  "
    assert normalize_for_quote(s) == "modelo de visión"


def test_empty_evidence_coerced():
    desc = "A CNN segments coastal vegetation in drone images with real data."
    dims = [_dim("D5", "Expert knowledge", 4, "")]
    out = enforce_quote_containment(desc, dims)
    assert out[0].verdict.cap == 9
    assert out[0].verdict.coerced is True
    assert out[0].verdict.original_cap == 4
    assert out[0].verdict.coercion_reason == "empty_evidence"


def test_meta_statement_not_in_text():
    desc = (
        "A CNN segments coastal vegetation in drone images; "
        "the dataset was annotated by the author."
    )
    meta = (
        "the text does not explicitly state that domain experts "
        "were involved in the annotation"
    )
    dims = [_dim("D5", "Expert knowledge", 4, meta)]
    out = enforce_quote_containment(desc, dims)
    assert out[0].verdict.cap == 9
    assert out[0].verdict.coercion_reason == "quote_not_in_text"
    assert out[0].verdict.evidence == meta  # preserved


def test_quote_too_short():
    desc = "We still lack access to patient data for the ICU use case."
    dims = [_dim("D2", "Data existence", 4, "data")]
    out = enforce_quote_containment(desc, dims)
    assert out[0].verdict.cap == 9
    assert out[0].verdict.coercion_reason == "quote_too_short"


def test_verbatim_quote_kept():
    desc = (
        "The model is designed for ICU vitals, but we still lack access "
        "to patient data for training."
    )
    quote = "we still lack access to patient data"
    dims = [_dim("D2", "Data existence", 4, quote)]
    out = enforce_quote_containment(desc, dims)
    assert out[0].verdict.cap == 4
    assert out[0].verdict.coerced is False
    assert out[0].verdict.coercion_reason == ""


def test_cap9_untouched():
    desc = "Silent on experts."
    dims = [_dim("D5", "Expert knowledge", 9, "")]
    out = enforce_quote_containment(desc, dims)
    assert out[0].verdict.cap == 9
    assert out[0].verdict.coerced is False


def test_coerced_cap_not_in_applied_caps():
    """After coercion to 9, minimum_rule must not list the dimension as binding."""
    caps = [9, 9, 9, 9, 9, 9]  # as if D5 was coerced from 4 → 9
    final, l_star, applied = finalize(7, caps, False, False, 7)
    assert l_star == 7
    assert applied == []
    assert "D5" not in applied


def test_pipeline_quote_check_on(tmp_path):
    cfg = Config(
        research_log_path=tmp_path / "r.jsonl",
        quote_check=True,
        expert_prompts_path=Path("prompts/rail_experts.json"),
    )
    desc = "A CNN on real coastal images deployed in a Docker demo."
    evidence = EvidenceVerdict(
        provisional_level=5,
        environment="lab",
        decisive_evidence="real coastal images",
        regulated_domain_flag=False,
        certification_mentioned=False,
        applied_rules=[],
        rationale="real data",
    )
    dims = [
        _dim(f"D{i}", n, 9 if i != 5 else 4, "" if i == 5 else "")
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
    ]
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 1,
        "total_tokens": 11,
        "num_ctx": 8192,
        "prompt_pct_of_ctx": 0.1,
    }
    dim_usages = [{"role": d.key, **usage} for d in dims]
    chief = ChiefVerdict(
        level=5, agrees_with_panel=True, justification="ok", dissent=""
    )

    with (
        patch("rail.agents.run_evidence", return_value=(evidence, usage)),
        patch(
            "rail.agents.run_all_dimensions",
            return_value=(dims, dim_usages),
        ),
        patch("rail.agents.run_chief", return_value=(chief, usage)),
    ):
        result = classify(desc, cfg, write_research_log=False)

    d5 = next(d for d in result.dimensions if d.key == "D5")
    assert d5.verdict.cap == 9
    assert d5.verdict.coerced is True
    assert "D5" not in result.applied_caps
    assert result.model_info["quote_check"] is True
    assert result.final_level == 5


def test_pipeline_quote_check_off_ablation(tmp_path):
    cfg = Config(
        research_log_path=tmp_path / "r.jsonl",
        quote_check=False,
        expert_prompts_path=Path("prompts/rail_experts.json"),
    )
    desc = "A CNN on real coastal images."
    evidence = EvidenceVerdict(
        provisional_level=5,
        environment="lab",
        decisive_evidence="real coastal images",
        regulated_domain_flag=False,
        certification_mentioned=False,
        applied_rules=[],
        rationale="real data",
    )
    dims = [
        _dim(f"D{i}", n, 9 if i != 5 else 4, "")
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
    ]
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 1,
        "total_tokens": 11,
        "num_ctx": 8192,
        "prompt_pct_of_ctx": 0.1,
    }
    dim_usages = [{"role": d.key, **usage} for d in dims]
    chief = ChiefVerdict(
        level=4,
        agrees_with_panel=True,
        justification="D5 binds",
        dissent="",
    )

    with (
        patch("rail.agents.run_evidence", return_value=(evidence, usage)),
        patch(
            "rail.agents.run_all_dimensions",
            return_value=(dims, dim_usages),
        ),
        patch("rail.agents.run_chief", return_value=(chief, usage)),
    ):
        result = classify(desc, cfg, write_research_log=False)

    d5 = next(d for d in result.dimensions if d.key == "D5")
    assert d5.verdict.cap == 4
    assert d5.verdict.coerced is False
    assert result.applied_caps == ["D5"]
    assert result.model_info["quote_check"] is False
    assert result.final_level == 4
