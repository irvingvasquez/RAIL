"""RAIL classification pipeline: classify + batch."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from rail import agents
from rail.aggregate import finalize
from rail.config import Config
from rail.quote_check import enforce_quote_containment
from rail.research_log import append_research_log
from rail.schemas import ChiefVerdict, DimensionResult, EvidenceVerdict, RailResult


def _composite_justification(
    evidence: EvidenceVerdict,
    l_star: int,
    binding: list[str],
) -> str:
    caps = ", ".join(binding) if binding else "none"
    return (
        f"Deterministic AIRL {l_star} from evidence level {evidence.provisional_level} "
        f"with binding caps [{caps}]. Decisive evidence: {evidence.decisive_evidence}"
    )


def classify(
    description: str,
    cfg: Config | None = None,
    *,
    no_chief: bool = False,
    write_research_log: bool = True,
) -> RailResult:
    """Run the full RAIL panel and return a RailResult."""
    if cfg is None:
        from rail.config import load_config

        cfg = load_config()

    started = datetime.now(timezone.utc).isoformat()
    evidence, ev_usage = agents.run_evidence(description, cfg)
    dimensions, dim_usages = agents.run_all_dimensions(description, cfg)
    if cfg.quote_check:
        dimensions = enforce_quote_containment(description, dimensions)
    caps = [d.verdict.cap for d in dimensions]

    token_calls: list[dict[str, Any]] = [{"role": "evidence", **ev_usage}, *dim_usages]

    chief: ChiefVerdict | None = None
    if no_chief:
        final, l_star, applied = finalize(
            evidence.provisional_level,
            caps,
            evidence.regulated_domain_flag,
            evidence.certification_mentioned,
            None,
        )
        justification = _composite_justification(evidence, l_star, applied)
    else:
        # Need l_star before chief for the panel report
        from rail.aggregate import minimum_rule

        l_star_pre, binding_pre = minimum_rule(
            evidence.provisional_level,
            caps,
            evidence.regulated_domain_flag,
            evidence.certification_mentioned,
        )
        try:
            chief, chief_usage = agents.run_chief(
                description, evidence, dimensions, l_star_pre, binding_pre, cfg
            )
            token_calls.append({"role": "chief", **chief_usage})
            chief_level = chief.level
        except Exception:  # noqa: BLE001
            chief = ChiefVerdict(
                level=l_star_pre,
                agrees_with_panel=True,
                justification=_composite_justification(evidence, l_star_pre, binding_pre),
                dissent="chief unavailable",
            )
            chief_level = l_star_pre

        final, l_star, applied = finalize(
            evidence.provisional_level,
            caps,
            evidence.regulated_domain_flag,
            evidence.certification_mentioned,
            chief_level,
        )
        # Enforce hard clamp on stored chief level display consistency
        if chief.level != final:
            chief = chief.model_copy(update={"level": final})
        justification = chief.justification or _composite_justification(evidence, l_star, applied)

    ended = datetime.now(timezone.utc).isoformat()
    result = RailResult(
        final_level=final,
        provisional_level=evidence.provisional_level,
        deterministic_level=l_star,
        applied_caps=applied,
        justification=justification,
        evidence=evidence,
        dimensions=dimensions,
        chief=None if no_chief else chief,
        model_info={
            "profile": cfg.profile,
            "model": cfg.model,
            "dim_model": cfg.dim_model if cfg.profile == "hetero" else cfg.model,
            "seed": cfg.seed,
            "num_ctx": cfg.num_ctx,
            "temperature": 0,
            "started": started,
            "ended": ended,
            "expert_prompts_path": str(cfg.expert_prompts_path),
            "quote_check": cfg.quote_check,
            "token_usage": token_calls,
        },
    )
    if write_research_log:
        append_research_log(cfg.research_log_path, description, result)
    return result


def _load_done_row_ids(out_path: Path) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    with out_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                rid = obj.get("row_id")
                if rid is not None:
                    done.add(str(rid))
            except json.JSONDecodeError:
                continue
    return done


def _iter_csv_rows(path: Path, text_col: str) -> Iterator[tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if text_col not in (reader.fieldnames or []):
            raise ValueError(f"column {text_col!r} not in CSV; have {reader.fieldnames}")
        for i, row in enumerate(reader):
            yield str(i), row[text_col] or ""


def batch(
    csv_path: Path | str,
    text_col: str,
    out_jsonl: Path | str,
    cfg: Config,
    *,
    resume: bool = False,
) -> int:
    """Classify CSV rows; write one RailResult JSON (+ row_id) per line. Returns count written."""
    csv_path = Path(csv_path)
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done_row_ids(out_jsonl) if resume else set()

    rows = list(_iter_csv_rows(csv_path, text_col))
    written = 0

    if cfg.profile == "hetero":
        # Phase-batch: dimensions first (small model), then evidence+chief (large)
        pending = [(rid, text) for rid, text in rows if rid not in done]
        dim_cache: dict[str, list[DimensionResult]] = {}
        dim_usage_cache: dict[str, list[dict[str, Any]]] = {}
        for rid, text in pending:
            dims, usages = agents.run_all_dimensions(text, cfg)
            dim_cache[rid] = dims
            dim_usage_cache[rid] = usages

        for rid, text in pending:
            result = _classify_with_dims(
                text, dim_cache[rid], cfg, dim_usages=dim_usage_cache[rid]
            )
            _append_batch_line(out_jsonl, rid, text, result, cfg)
            written += 1
    else:
        for rid, text in rows:
            if rid in done:
                continue
            result = classify(text, cfg)
            _append_batch_line(out_jsonl, rid, text, result, cfg, already_logged=True)
            written += 1

    return written


def _classify_with_dims(
    description: str,
    dimensions: list[DimensionResult],
    cfg: Config,
    *,
    dim_usages: list[dict[str, Any]] | None = None,
) -> RailResult:
    """Classify using precomputed dimension results (hetero phase-batch)."""
    started = datetime.now(timezone.utc).isoformat()
    evidence, ev_usage = agents.run_evidence(description, cfg)
    if cfg.quote_check:
        dimensions = enforce_quote_containment(description, dimensions)
    caps = [d.verdict.cap for d in dimensions]
    token_calls: list[dict[str, Any]] = [
        {"role": "evidence", **ev_usage},
        *(dim_usages or []),
    ]
    from rail.aggregate import minimum_rule

    l_star_pre, binding_pre = minimum_rule(
        evidence.provisional_level,
        caps,
        evidence.regulated_domain_flag,
        evidence.certification_mentioned,
    )
    try:
        chief, chief_usage = agents.run_chief(
            description, evidence, dimensions, l_star_pre, binding_pre, cfg
        )
        token_calls.append({"role": "chief", **chief_usage})
        chief_level = chief.level
    except Exception:  # noqa: BLE001
        chief = ChiefVerdict(
            level=l_star_pre,
            agrees_with_panel=True,
            justification=_composite_justification(evidence, l_star_pre, binding_pre),
            dissent="chief unavailable",
        )
        chief_level = l_star_pre

    final, l_star, applied = finalize(
        evidence.provisional_level,
        caps,
        evidence.regulated_domain_flag,
        evidence.certification_mentioned,
        chief_level,
    )
    if chief.level != final:
        chief = chief.model_copy(update={"level": final})
    ended = datetime.now(timezone.utc).isoformat()
    result = RailResult(
        final_level=final,
        provisional_level=evidence.provisional_level,
        deterministic_level=l_star,
        applied_caps=applied,
        justification=chief.justification,
        evidence=evidence,
        dimensions=dimensions,
        chief=chief,
        model_info={
            "profile": cfg.profile,
            "model": cfg.model,
            "dim_model": cfg.dim_model,
            "seed": cfg.seed,
            "num_ctx": cfg.num_ctx,
            "temperature": 0,
            "started": started,
            "ended": ended,
            "phase_batched": True,
            "quote_check": cfg.quote_check,
            "token_usage": token_calls,
        },
    )
    append_research_log(cfg.research_log_path, description, result)
    return result


def _append_batch_line(
    out_jsonl: Path,
    row_id: str,
    description: str,
    result: RailResult,
    cfg: Config,
    *,
    already_logged: bool = False,
) -> None:
    if not already_logged:
        # research log already written inside classify / _classify_with_dims
        pass
    record: dict[str, Any] = result.model_dump()
    record["row_id"] = row_id
    record["description"] = description
    with out_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
