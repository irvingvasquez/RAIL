"""Batch-run baseline classifier over all description files in a data folder."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from rail.baseline import (
    DEFAULT_LOG_PATH,
    DEFAULT_PROMPT_PATH,
    append_baseline_log,
    classify_baseline,
    load_text_file,
)
from rail.config import load_config

SKIP_NAMES = {"readme.md", "readme.txt", ".gitkeep"}
TEXT_SUFFIXES = {".txt", ".md"}


def list_description_files(data_dir: Path) -> list[Path]:
    files = []
    for path in sorted(data_dir.iterdir()):
        if not path.is_file():
            continue
        if path.name.lower() in SKIP_NAMES:
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        files.append(path)
    return files


def run_baseline_batch(
    data_dir: Path,
    prompt_path: Path,
    out_path: Path,
    *,
    model: str | None = None,
    seed: int | None = None,
    write_line_log: bool = True,
    line_log_path: Path | None = None,
) -> dict:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory not found: {data_dir}")
    if not prompt_path.is_file():
        raise FileNotFoundError(f"prompt file not found: {prompt_path}")

    overrides: dict = {}
    if model:
        overrides["model"] = model
    if seed is not None:
        overrides["seed"] = seed
    cfg = load_config(**overrides)

    prompt_template = load_text_file(prompt_path)
    files = list_description_files(data_dir)
    if not files:
        raise FileNotFoundError(
            f"no description files ({', '.join(sorted(TEXT_SUFFIXES))}) in {data_dir}"
        )

    results: list[dict] = []
    errors: list[dict] = []
    started = datetime.now(timezone.utc).isoformat()

    for i, desc_path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {desc_path.name} …", file=sys.stderr, flush=True)
        try:
            description = load_text_file(desc_path)
            verdict, token_usage = classify_baseline(
                description,
                cfg,
                prompt_template=prompt_template,
            )
            record = {
                "file": str(desc_path),
                "name": desc_path.name,
                "description": description,
                "verdict": verdict.model_dump(),
                "token_usage": token_usage,
            }
            results.append(record)
            if write_line_log:
                append_baseline_log(
                    line_log_path or DEFAULT_LOG_PATH,
                    str(desc_path),
                    description,
                    verdict,
                    cfg,
                    prompt_path=str(prompt_path),
                    token_usage=token_usage,
                )
            print(
                f"  Level: {verdict.level}"
                + (
                    f"  ({token_usage.get('prompt_pct_of_ctx')}% ctx)"
                    if token_usage.get("prompt_pct_of_ctx") is not None
                    else ""
                ),
                file=sys.stderr,
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR: {e}", file=sys.stderr, flush=True)
            errors.append({"file": str(desc_path), "name": desc_path.name, "error": str(e)})

    payload = {
        "created_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "method": "baseline_single_shot",
        "prompt_path": str(prompt_path),
        "data_dir": str(data_dir),
        "model": cfg.model,
        "seed": cfg.seed,
        "num_ctx": cfg.num_ctx,
        "count": len(results),
        "error_count": len(errors),
        "results": results,
        "errors": errors,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="rail-baseline-batch",
        description=(
            "Run the baseline classifier on every text file in a data folder "
            "and write a single JSON results file."
        ),
    )
    p.add_argument(
        "--data",
        "-d",
        default="data",
        help="Folder with description .txt/.md files (default: data)",
    )
    p.add_argument(
        "--prompt",
        "-p",
        default=str(DEFAULT_PROMPT_PATH),
        help=f"Prompt template file (default: {DEFAULT_PROMPT_PATH})",
    )
    p.add_argument(
        "--out",
        "-o",
        default="logs/baseline_batch_results.json",
        help="Output JSON path (default: logs/baseline_batch_results.json)",
    )
    p.add_argument("--model", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--no-line-log",
        action="store_true",
        help="Do not also append per-file lines to logs/rail_baseline.jsonl",
    )
    args = p.parse_args(argv)

    try:
        payload = run_baseline_batch(
            Path(args.data),
            Path(args.prompt),
            Path(args.out),
            model=args.model,
            seed=args.seed,
            write_line_log=not args.no_line_log,
        )
    except Exception as e:  # noqa: BLE001
        print(f"rail-baseline-batch: {e}", file=sys.stderr)
        raise SystemExit(1) from e

    print(
        f"Wrote {payload['count']} result(s), {payload['error_count']} error(s) → {args.out}",
        file=sys.stderr,
    )
    if payload["error_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
