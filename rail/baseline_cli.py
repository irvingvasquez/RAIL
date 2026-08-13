"""CLI: rail-baseline — single-shot AIRL classifier for comparison with RAIL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rail.baseline import (
    DEFAULT_LOG_PATH,
    DEFAULT_PROMPT_PATH,
    append_baseline_log,
    classify_baseline,
    load_text_file,
)
from rail.config import load_config


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="rail-baseline",
        description=(
            "Single-shot AIRL baseline: read a prompt file and a description file, "
            "compose one Ollama query. For comparison with the RAIL panel method."
        ),
    )
    p.add_argument(
        "--prompt",
        "-p",
        default=str(DEFAULT_PROMPT_PATH),
        help=f"Prompt template file (default: {DEFAULT_PROMPT_PATH})",
    )
    p.add_argument(
        "--description",
        "-d",
        dest="description",
        default=None,
        help="Work-description text file",
    )
    p.add_argument(
        "description_positional",
        nargs="?",
        default=None,
        help="Work-description text file (positional alternative to -d)",
    )
    p.add_argument("--model", default=None, help="Ollama model (default: RAIL_MODEL / qwen3:32b)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--json", action="store_true", help="Print full JSON verdict")
    p.add_argument(
        "--log",
        default=str(DEFAULT_LOG_PATH),
        help=f"Append comparison log JSONL (default: {DEFAULT_LOG_PATH})",
    )
    p.add_argument("--no-log", action="store_true", help="Do not write comparison log")
    args = p.parse_args(argv)

    desc_arg = args.description or args.description_positional
    if not desc_arg:
        p.error("provide a description file via --description/-d or positional path")

    prompt_path = Path(args.prompt)
    desc_path = Path(desc_arg)

    if not prompt_path.is_file():
        print(f"rail-baseline: prompt file not found: {prompt_path}", file=sys.stderr)
        raise SystemExit(2)
    if not desc_path.is_file():
        print(f"rail-baseline: description file not found: {desc_path}", file=sys.stderr)
        raise SystemExit(2)

    try:
        prompt_template = load_text_file(prompt_path)
        description = load_text_file(desc_path)
    except ValueError as e:
        print(f"rail-baseline: {e}", file=sys.stderr)
        raise SystemExit(2) from e

    overrides: dict = {}
    if args.model:
        overrides["model"] = args.model
    if args.seed is not None:
        overrides["seed"] = args.seed
    cfg = load_config(**overrides)

    try:
        verdict, token_usage = classify_baseline(
            description,
            cfg,
            prompt_template=prompt_template,
        )
    except Exception as e:  # noqa: BLE001
        print(f"rail-baseline: {e}", file=sys.stderr)
        raise SystemExit(1) from e

    if not args.no_log:
        append_baseline_log(
            Path(args.log),
            str(desc_path),
            description,
            verdict,
            cfg,
            prompt_path=str(prompt_path),
            token_usage=token_usage,
        )

    if args.json:
        out = verdict.model_dump()
        out["token_usage"] = token_usage
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"Level: {verdict.level}")
        if verdict.environment:
            print(f"Environment: {verdict.environment}")
        if verdict.decisive_evidence:
            print(f"Evidence: {verdict.decisive_evidence}")
        print(f"Justification: {verdict.justification}")
        pct = token_usage.get("prompt_pct_of_ctx")
        prompt_tok = token_usage.get("prompt_tokens")
        num_ctx = token_usage.get("num_ctx")
        if pct is not None and prompt_tok is not None:
            print(f"Context: {prompt_tok}/{num_ctx} tokens ({pct}% of num_ctx)")


if __name__ == "__main__":
    main()
