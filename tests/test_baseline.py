"""Tests for the single-shot baseline classifier (offline)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from rail.baseline import (
    BaselineVerdict,
    classify_baseline,
    compose_query,
    load_text_file,
)
from rail.client import token_usage_from_response
from rail.config import Config


def test_compose_with_placeholder():
    system, user = compose_query(
        "Instructions.\n\nWork:\n{description}\n\nJSON only.",
        "Toy experiment.",
    )
    assert "Toy experiment." in user
    assert "{description}" not in user
    assert "JSON" in system or "JSON" in user


def test_compose_without_placeholder():
    system, user = compose_query("You are the classifier.", "Real-data PoC.")
    assert system == "You are the classifier."
    assert "Real-data PoC." in user


def test_default_prompt_file_exists_and_has_placeholder():
    path = Path("prompts/baseline_general.txt")
    assert path.is_file()
    text = load_text_file(path)
    assert "{description}" in text
    assert "AIRL 1" in text
    assert "R9" in text


def test_token_usage_pct():
    usage = token_usage_from_response(
        {"prompt_eval_count": 2048, "eval_count": 64},
        num_ctx=8192,
    )
    assert usage["prompt_tokens"] == 2048
    assert usage["completion_tokens"] == 64
    assert usage["prompt_pct_of_ctx"] == 25.0
    assert usage["num_ctx"] == 8192


def test_classify_baseline_from_template_mocked():
    cfg = Config()
    fake = {
        "level": 3,
        "environment": "benchmark",
        "decisive_evidence": "CIFAR-10",
        "justification": "Public benchmark validation.",
        "applied_rules": ["R2"],
    }
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 50,
        "total_tokens": 1050,
        "num_ctx": 8192,
        "prompt_pct_of_ctx": 12.21,
    }
    with patch("rail.baseline.chat", return_value=(fake, usage)) as mock_chat:
        v, u = classify_baseline(
            "Validated on CIFAR-10 with baselines.",
            cfg,
            prompt_template="Classify:\n{description}",
        )
    assert isinstance(v, BaselineVerdict)
    assert v.level == 3
    assert u["prompt_pct_of_ctx"] == 12.21
    assert "CIFAR-10" in mock_chat.call_args[0][2]
