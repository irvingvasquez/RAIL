"""Tests for baseline batch over a data folder (mocked classify)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from rail.baseline import BaselineVerdict
from rail.baseline_batch import list_description_files, run_baseline_batch


def test_list_skips_readme(tmp_path: Path):
    (tmp_path / "README.md").write_text("ignore", encoding="utf-8")
    (tmp_path / "a.txt").write_text("work a", encoding="utf-8")
    (tmp_path / "b.txt").write_text("work b", encoding="utf-8")
    names = [p.name for p in list_description_files(tmp_path)]
    assert names == ["a.txt", "b.txt"]


def test_run_baseline_batch_writes_json(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "one.txt").write_text("Description one.", encoding="utf-8")
    (data / "two.txt").write_text("Description two.", encoding="utf-8")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Classify:\n{description}", encoding="utf-8")
    out = tmp_path / "out.json"

    fake_verdict = BaselineVerdict(
        level=3,
        environment="lab",
        decisive_evidence="x",
        justification="ok",
        applied_rules=[],
    )
    fake_usage = {
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "total_tokens": 110,
        "num_ctx": 8192,
        "prompt_pct_of_ctx": 1.22,
    }

    with patch(
        "rail.baseline_batch.classify_baseline",
        return_value=(fake_verdict, fake_usage),
    ):
        payload = run_baseline_batch(
            data,
            prompt,
            out,
            write_line_log=False,
        )

    assert out.is_file()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["count"] == 2
    assert loaded["error_count"] == 0
    assert len(loaded["results"]) == 2
    assert loaded["results"][0]["verdict"]["level"] == 3
    assert payload["prompt_path"] == str(prompt)
