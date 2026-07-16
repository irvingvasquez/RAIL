"""CLI for classify, batch, doctor, and serve."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rail.config import Config, load_config
from rail.pipeline import batch, classify
from rail.schemas import RailResult


def format_human(result: RailResult) -> str:
    caps = ", ".join(result.applied_caps) if result.applied_caps else "—"
    if result.chief is None:
        chief_line = "Chief: (skipped)"
    else:
        if result.final_level < result.deterministic_level:
            agrees = "lowers"
        else:
            agrees = "confirms"
        dissent = result.chief.dissent.strip() or "—"
        chief_line = f"Chief: {agrees}  |  dissent: {dissent}"
    return "\n".join(
        [
            f"AIRL: {result.final_level}",
            f"Panel recommendation ℓ*: {result.deterministic_level}   "
            f"(evidence level was {result.provisional_level})",
            f"Caps applied: {caps}",
            chief_line,
            f"Justification: {result.justification}",
        ]
    )


def _config_from_args(args: argparse.Namespace) -> Config:
    overrides: dict = {}
    if getattr(args, "model", None):
        overrides["model"] = args.model
    if getattr(args, "profile", None):
        overrides["profile"] = args.profile
    if getattr(args, "seed", None) is not None:
        overrides["seed"] = args.seed
    if getattr(args, "audit", None):
        overrides["audit_path"] = Path(args.audit)
    if getattr(args, "research_log", None):
        overrides["research_log_path"] = Path(args.research_log)
    if getattr(args, "prompts", None):
        overrides["expert_prompts_path"] = Path(args.prompts)
    if getattr(args, "no_quote_check", False):
        overrides["quote_check"] = False
    if getattr(args, "host", None) and args.command == "serve":
        overrides["web_host"] = args.host
    if getattr(args, "port", None) is not None and args.command == "serve":
        overrides["web_port"] = args.port
    return load_config(**overrides)


def cmd_classify(args: argparse.Namespace) -> int:
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        print("rail classify: provide text, --file, or stdin", file=sys.stderr)
        return 2
    text = text.strip()
    if not text:
        print("rail classify: empty description", file=sys.stderr)
        return 2

    cfg = _config_from_args(args)
    result = classify(text, cfg, no_chief=args.no_chief)
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(format_human(result))
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    n = batch(
        args.input,
        args.text_col,
        args.out,
        cfg,
        resume=args.resume,
    )
    print(f"Wrote {n} result(s) to {args.out}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    print(f"Ollama host: {cfg.host}")
    print(f"Profile: {cfg.profile}")
    print(f"Model: {cfg.model}")
    if cfg.profile == "hetero":
        print(f"Dim model: {cfg.dim_model}")
    print(f"num_ctx: {cfg.num_ctx}")
    print(f"seed: {cfg.seed} (fixed)")
    print(f"temperature: 0 (fixed)")
    print(f"research_log: {cfg.research_log_path}")
    print(f"expert_prompts: {cfg.expert_prompts_path}")
    print(f"quote_check: {cfg.quote_check}")

    try:
        import ollama

        client = ollama.Client(host=cfg.host)
        tags = client.list()
        names = []
        models = getattr(tags, "models", None) or tags.get("models", [])  # type: ignore[union-attr]
        for m in models:
            name = getattr(m, "model", None) or getattr(m, "name", None)
            if name is None and isinstance(m, dict):
                name = m.get("model") or m.get("name")
            if name:
                names.append(name)
        print(f"Ollama reachable: yes ({len(names)} model(s))")
        needed = {cfg.model}
        if cfg.profile == "hetero":
            needed.add(cfg.dim_model)
        for n in sorted(needed):
            ok = any(n == x or x.startswith(n + ":") or n in x for x in names)
            print(f"  model {n}: {'pulled' if ok else 'MISSING — run: ollama pull ' + n}")
        try:
            ps = client.ps()
            procs = getattr(ps, "models", None) or (ps.get("models") if isinstance(ps, dict) else [])
            if procs:
                for p in procs:
                    name = getattr(p, "model", None) or (p.get("model") if isinstance(p, dict) else "?")
                    size_vram = getattr(p, "size_vram", None)
                    if size_vram is None and isinstance(p, dict):
                        size_vram = p.get("size_vram")
                    print(f"  loaded: {name} size_vram={size_vram}")
            else:
                print("  ollama ps: no models currently loaded (run a classify to check GPU residency)")
        except Exception as e:  # noqa: BLE001
            print(f"  ollama ps: {e}")
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"Ollama reachable: NO ({e})")
        return 1


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    import uvicorn

    from rail.web import create_app

    app = create_app(cfg)
    print(
        f"RAIL web/API on http://{cfg.web_host}:{cfg.web_port} "
        f"(LAN-accessible; no auth). Docs: /docs",
        file=sys.stderr,
    )
    uvicorn.run(app, host=cfg.web_host, port=cfg.web_port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rail", description="RAIL AIRL classifier (local Ollama)")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--model", default=None, help="Ollama model tag (RAIL_MODEL)")
        sp.add_argument("--profile", choices=["single", "hetero"], default=None)
        sp.add_argument("--seed", type=int, default=None)
        sp.add_argument("--audit", default=None, help="JSONL path for LLM I/O audit")
        sp.add_argument("--research-log", default=None, help="Research JSONL path")
        sp.add_argument(
            "--prompts",
            default=None,
            help="Expert prompts JSON (default: prompts/rail_experts_claude_v6.json)",
        )
        sp.add_argument(
            "--no-quote-check",
            action="store_true",
            help="Disable CR-1 quote-containment coercion (ablation / reproduce round-1)",
        )

    c = sub.add_parser("classify", help="Classify one description")
    c.add_argument("text", nargs="?", default=None)
    c.add_argument("--file", "-f", default=None)
    c.add_argument("--json", action="store_true")
    c.add_argument("--no-chief", action="store_true")
    add_common(c)
    c.set_defaults(func=cmd_classify)

    b = sub.add_parser("batch", help="Classify CSV rows to JSONL")
    b.add_argument("input")
    b.add_argument("--text-col", default="description")
    b.add_argument("--out", required=True)
    b.add_argument("--resume", action="store_true")
    add_common(b)
    b.set_defaults(func=cmd_batch)

    d = sub.add_parser("doctor", help="Check Ollama and model readiness")
    add_common(d)
    d.set_defaults(func=cmd_doctor)

    s = sub.add_parser("serve", help="Start API + web UI (binds 0.0.0.0 by default)")
    s.add_argument("--host", default=None, help="Bind host (default 0.0.0.0)")
    s.add_argument("--port", type=int, default=None)
    add_common(s)
    s.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    code = args.func(args)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
