"""Live smoke tests — skipped unless RAIL_LIVE=1."""

from __future__ import annotations

import os

import pytest

from rail.config import load_config
from rail.pipeline import classify

pytestmark = pytest.mark.skipif(
    os.environ.get("RAIL_LIVE") != "1",
    reason="Set RAIL_LIVE=1 with Ollama + model to run",
)

CASES = [
    (
        "theory",
        1,
        "We propose a novel loss function derived from information theory. "
        "No experiments or datasets yet; literature review only.",
    ),
    (
        "benchmark",
        3,
        "We validated a CNN on CIFAR-10 and ImageNet subsets with standard metrics "
        "and baseline comparisons in a simulated testbed.",
    ),
    (
        "real-data-poc",
        5,
        "End-to-end prototype trained and validated on real, representative hospital "
        "imaging data with application-oriented metrics in a relevant lab environment. "
        "Legal approvals obtained; domain experts involved.",
    ),
    (
        "pilot",
        7,
        "The system runs as a shadow deployment pilot on live operational traffic "
        "in the production environment with field-trial monitoring.",
    ),
    (
        "monitored-production",
        9,
        "The model has been in sustained production for two years with drift monitoring, "
        "defined retraining processes, and full certification where required.",
    ),
]


def test_live_bands_within_one():
    cfg = load_config()
    ok_first = 0
    for name, expected, text in CASES:
        result = classify(text, cfg)
        assert 1 <= result.final_level <= 9
        assert abs(result.final_level - expected) <= 1, (
            f"{name}: got {result.final_level}, expected ~{expected}"
        )
        ok_first += 1
    assert ok_first >= 4


def test_live_determinism():
    cfg = load_config()
    text = CASES[1][2]
    a = classify(text, cfg)
    b = classify(text, cfg)
    assert a.final_level == b.final_level
    assert a.deterministic_level == b.deterministic_level
