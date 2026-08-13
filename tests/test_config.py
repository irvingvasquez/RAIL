"""Repo-root defaults for prompts and logs (CWD-independent)."""

from __future__ import annotations

from pathlib import Path

from rail.config import (
    default_expert_prompts_path,
    default_research_log_path,
    load_config,
    repo_root,
)


def test_repo_root_contains_package_and_prompts():
    root = repo_root()
    assert (root / "rail" / "config.py").is_file()
    assert (root / "prompts" / "rail_experts_claude_v6.json").is_file()


def test_default_paths_are_under_repo_root():
    root = repo_root()
    prompts = default_expert_prompts_path()
    log = default_research_log_path()
    assert prompts.is_file()
    assert prompts.is_relative_to(root)
    assert log.parent == root / "logs"


def test_load_config_defaults_ignore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg.expert_prompts_path.is_file()
    assert cfg.expert_prompts_path == default_expert_prompts_path()
    assert cfg.research_log_path == default_research_log_path()


def test_env_overrides_are_user_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAIL_EXPERT_PROMPTS", "custom.json")
    monkeypatch.setenv("RAIL_RESEARCH_LOG", "out/research.jsonl")
    cfg = load_config()
    assert cfg.expert_prompts_path == Path("custom.json")
    assert cfg.research_log_path == Path("out/research.jsonl")
