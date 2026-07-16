"""Batch-run the full RAIL panel over all description files in a data folder."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from rail.baseline import load_text_file
from rail.baseline_batch import list_description_files
from rail.config import load_config
from rail.pipeline import classify


def run_rail_batch(
    data_dir: Path,
    out_path: Path,
    *,
    model: str | None = None,
    seed: int | None = None,
    profile: str | None = None,
    prompts_path: Path | None = None,
    no_chief: bool = False,
    write_research_log: bool = True,
    quote_check: bool | None = None,
) -> dict:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory not found: {data_dir}")

    overrides: dict = {}
    if model:
        overrides["model"] = model
    if seed is not None:
        overrides["seed"] = seed
    if profile:
        overrides["profile"] = profile
    if prompts_path is not None:
        overrides["expert_prompts_path"] = prompts_path
    if quote_check is not None:
        overrides["quote_check"] = quote_check
    cfg = load_config(**overrides)

    if not cfg.expert_prompts_path.is_file():
        raise FileNotFoundError(f"expert prompts JSON not found: {cfg.expert_prompts_path}")

    files = list_description_files(data_dir)
    if not files:
        raise FileNotFoundError(f"no description files in {data_dir}")

    results: list[dict] = []
    errors: list[dict] = []
    started = datetime.now(timezone.utc).isoformat()

    for i, desc_path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {desc_path.name} …", file=sys.stderr, flush=True)
        try:
            description = load_text_file(desc_path)
            result = classify(
                description,
                cfg,
                no_chief=no_chief,
                write_research_log=write_research_log,
            )
            record = {
                "file": str(desc_path),
                "name": desc_path.name,
                "description": description,
                "result": result.model_dump(),
            }
            results.append(record)
            caps = ", ".join(result.applied_caps) if result.applied_caps else "—"
            print(
                f"  AIRL: {result.final_level}  ℓ*: {result.deterministic_level}  "
                f"caps: {caps}",
                file=sys.stderr,
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR: {e}", file=sys.stderr, flush=True)
            errors.append({"file": str(desc_path), "name": desc_path.name, "error": str(e)})

    payload = {
        "created_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "method": "rail_panel",
        "data_dir": str(data_dir),
        "expert_prompts_path": str(cfg.expert_prompts_path),
        "model": cfg.model,
        "profile": cfg.profile,
        "seed": cfg.seed,
        "num_ctx": cfg.num_ctx,
        "no_chief": no_chief,
        "quote_check": cfg.quote_check,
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
        prog="rail-batch",
        description=(
            "Run the full RAIL panel on every text file in a data folder "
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
        "--out",
        "-o",
        default="logs/rail_batch_results.json",
        help="Output JSON path (default: logs/rail_batch_results.json)",
    )
    p.add_argument("--model", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--profile", choices=["single", "hetero"], default=None)
    p.add_argument(
        "--prompts",
        default=None,
        help="Expert prompts JSON (default: prompts/rail_experts_claude_v6.json)",
    )
    p.add_argument("--no-chief", action="store_true", help="Stop at ℓ* (ablation)")
    p.add_argument(
        "--no-quote-check",
        action="store_true",
        help="Disable CR-1 quote-containment coercion (ablation / reproduce round-1)",
    )
    p.add_argument(
        "--no-research-log",
        action="store_true",
        help="Do not append to logs/rail_research.jsonl",
    )
    args = p.parse_args(argv)

    try:
        payload = run_rail_batch(
            Path(args.data),
            Path(args.out),
            model=args.model,
            seed=args.seed,
            profile=args.profile,
            prompts_path=Path(args.prompts) if args.prompts else None,
            no_chief=args.no_chief,
            write_research_log=not args.no_research_log,
            quote_check=False if args.no_quote_check else None,
        )
    except Exception as e:  # noqa: BLE001
        print(f"rail-batch: {e}", file=sys.stderr)
        raise SystemExit(1) from e

    print(
        f"Wrote {payload['count']} result(s), {payload['error_count']} error(s) → {args.out}",
        file=sys.stderr,
    )
    if payload["error_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
