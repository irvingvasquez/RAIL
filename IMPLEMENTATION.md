# RAIL — Implementation Description

This document describes the **as-built** system in this repository. For install and quick commands, see [README.md](README.md). The original design brief is [RAIL_implementation_spec.md](RAIL_implementation_spec.md).

---

## 1. Overview

**RAIL** (*Readiness Assessment via Independent LLM-experts*) assigns a readiness level to a natural-language description of an AI/ML work. The primary method is a **panel of eight LLM calls** plus deterministic aggregation:

- One **Evidence Expert** proposes a provisional level \(\ell \in \{1..9\}\) and regulated-domain flags.
- Six **Dimension Experts** (D1–D6) each return a cap in \(\{9, 6, 4\}\) (9 = silent / neutral).
- Python computes \(\ell^* = \min(\ell, c_1..c_6, \rho)\) (see [§4](#4-aggregation)).
- A **Chief Expert** may confirm or lower \(\ell^*\); Python **hard-clamps** so the chief cannot raise the level.

A separate **baseline** path makes a **single** Ollama call with a monolithic prompt (ladder + rules + dimensions in one file). It exists for **comparison experiments**, not as a replacement for the panel.

Everything runs locally via **Ollama** (default model `qwen3:32b`, `num_ctx=8192`, `temperature=0`, fixed `seed`).

---

## 2. Architecture

```mermaid
flowchart TD
  desc[description]
  desc --> ev[EvidenceExpert]
  desc --> d1[D1_to_D6]
  ev --> agg[aggregate.minimum_rule]
  d1 --> agg
  agg --> lstar["l_star and binding caps"]
  lstar --> chief[ChiefExpert]
  chief --> clampFn["clamp: final = min v, l_star"]
  clampFn --> result[RailResult]
  result --> rlog[research JSONL]
  result --> cli[CLI_API_Web]
```

### Invariants (enforced in code)

1. **Independence** — Stage-1 agents never see each other’s outputs ([`rail/pipeline.py`](rail/pipeline.py) / [`rail/agents.py`](rail/agents.py)).
2. **Silence is neutral** — Dimension caps default to 9 on silence or parse failure ([`rail/client.py`](rail/client.py) fail-neutral for dimensions).
3. **Hard clamp** — `final = min(v, ℓ*)` in Python via [`rail/aggregate.py`](rail/aggregate.py) `clamp` / `finalize`, regardless of chief output.
4. **Determinism knobs** — `temperature` is always `0`; `seed` is fixed (default `7`) in [`rail/config.py`](rail/config.py) / [`rail/client.py`](rail/client.py).
5. **Auditability** — `RailResult` keeps evidence, dimensions, caps, chief, and `model_info`; optional LLM I/O audit JSONL.

### Profiles

| Profile | Behavior |
|---------|----------|
| `single` (default) | One model for all eight calls |
| `hetero` | Large model for Evidence + Chief; smaller for D1–D6 (`RAIL_DIM_MODEL`). Folder/CSV batch can phase-batch dimensions first to reduce model swaps |

---

## 3. Repository layout

```
RAIL/
├── rail/                    # Python package
│   ├── config.py            # Config + env loading
│   ├── rulebook.py          # Ladder, rules, DIMENSIONS metadata
│   ├── schemas.py           # Pydantic verdicts + RailResult
│   ├── aggregate.py         # rho, minimum_rule, clamp, finalize
│   ├── client.py            # Ollama chat, retries, token_usage
│   ├── prompts.py           # Load panel prompts from JSON
│   ├── agents.py            # run_evidence / run_dimension / run_chief
│   ├── pipeline.py          # classify() + CSV batch()
│   ├── research_log.py      # Panel research JSONL
│   ├── cli.py               # `rail` CLI
│   ├── web.py               # FastAPI + Jinja UI
│   ├── baseline.py          # Single-shot classify
│   ├── baseline_cli.py      # `rail-baseline`
│   ├── baseline_batch.py    # `rail-baseline-batch` over data/
│   └── rail_batch.py        # `rail-batch` panel over data/
├── prompts/                 # Editable prompt templates
├── data/                    # Evaluation descriptions (.txt / .md)
├── tests/                   # Offline + optional live tests
├── pyproject.toml           # Package + console scripts
├── README.md
├── RAIL_implementation_spec.md
└── IMPLEMENTATION.md        # This file
```

### Console entry points ([`pyproject.toml`](pyproject.toml))

| Command | Module | Role |
|---------|--------|------|
| `rail` | [`rail.cli:main`](rail/cli.py) | classify, CSV batch, doctor, serve |
| `rail-baseline` | [`rail.baseline_cli:main`](rail/baseline_cli.py) | one description + one prompt file |
| `rail-baseline-batch` | [`rail.baseline_batch:main`](rail/baseline_batch.py) | all files in `data/` → one JSON |
| `rail-batch` | [`rail.rail_batch:main`](rail/rail_batch.py) | full panel on all files in `data/` → one JSON |

---

## 4. Aggregation

Implemented in [`rail/aggregate.py`](rail/aggregate.py).

| Function | Behavior |
|----------|----------|
| `rho(regulated, certified)` | Returns `7` if regulated and not certified, else `9` (R9) |
| `minimum_rule(ℓ, caps, …)` | \(\ell^* = \min\) of evidence level, D1–D6 caps, and `rho`. Binding keys are those at \(\ell^*\) with value **&lt; 9** (neutral 9 never listed). Evidence is excluded from `applied_caps` |
| `clamp(v, ℓ*)` | `max(1, min(v, ℓ*))` |
| `finalize(…)` | Returns `(final, ℓ*, applied_caps)`. Appends `"CHIEF"` only when the chief’s level is lower than \(\ell^*\) after clamp |

Pipeline call path: [`classify`](rail/pipeline.py) → agents → optional quote check → `finalize` → `RailResult` → optional [`append_research_log`](rail/research_log.py).

### Quote containment (CR-1)

After D1–D6 return, if `quote_check` is on (default), [`enforce_quote_containment`](rail/quote_check.py) coerces any cap &lt; 9 whose evidence is empty, too short (&lt;15 chars or &lt;3 words), or not a normalized substring of the description to cap 9 (`empty_evidence` | `quote_too_short` | `quote_not_in_text`). Cap 9 and the Evidence Expert are untouched. Coerced verdicts keep the model’s evidence text and set `coerced` / `original_cap` / `coercion_reason` for the chief panel report.

Disable with `--no-quote-check` or `RAIL_QUOTE_CHECK=0` (ablation / reproduce round-1).

---

## 5. Prompts

### Panel (JSON)

Default path: [`prompts/rail_experts_claude_v6.json`](prompts/rail_experts_claude_v6.json). Older files (`rail_experts.json`, `rail_experts_claude_v5.json`, …) stay under [`prompts/`](prompts/) for ablation.

Loaded by [`rail/prompts.py`](rail/prompts.py). Required keys: `evidence`, `D1` … `D6`, `chief`. Each entry has `system` and `user`.

| Placeholder | Where |
|-------------|--------|
| `{description}` | User templates |
| `{panel_report}` | Chief user (assembled in Python) |
| `{l_star}` / `{binding}` | Chief user |

Override with `--prompts path.json` or `RAIL_EXPERT_PROMPTS`. To reproduce an older run:

```bash
rail classify ... --no-quote-check --prompts prompts/rail_experts.json
# or --prompts prompts/rail_experts_claude_v5.json
```

Rulebook strings (ladder, assignment rules, dimension table metadata) remain in [`rail/rulebook.py`](rail/rulebook.py) for schema/docs; **runtime expert wording** for the panel comes from the JSON file.

### Baseline (text templates)

[`rail-baseline`](rail/baseline.py) reads a `.txt` prompt and a description file. If the template contains `{description}`, that placeholder is substituted; otherwise the template is system text and the description is the user message.

Default template path: `prompts/baseline_general.txt` (other monolithic variants may exist under `prompts/`).

---

## 6. Data and batch analysis

### Data folder

[`data/`](data/) holds evaluation descriptions. Batch tools scan `*.txt` / `*.md` and **skip** names like `README.md`.

### Folder batch (recommended for corpus runs)

```bash
# Full RAIL panel → logs/rail_batch_results.json
rail-batch -d data -o logs/rail_batch_results.json

# Single-shot baseline → logs/baseline_batch_results.json
rail-baseline-batch -d data -p prompts/airl_monolitic_claude.txt -o logs/baseline_batch_results.json
```

Typical output shape (both batches):

- Metadata: `created_at`, `finished_at`, `method`, `model`, `seed`, `num_ctx`, paths
- `results[]`: per file (`file`, `name`, `description`, plus `result` for panel or `verdict` + `token_usage` for baseline)
- `errors[]`: per-file failures

### CSV batch (panel)

`rail batch input.csv --text-col description --out labels.jsonl [--resume]` writes one `RailResult` JSON object per line ([`pipeline.batch`](rail/pipeline.py)).

---

## 7. Logging and token usage

| Log | Default path | Contents |
|-----|----------------|----------|
| Research (panel) | `logs/rail_research.jsonl` | Description, evidence, dimensions, minimum_rule, chief, final level, `token_usage` per call |
| Baseline line log | `logs/rail_baseline.jsonl` | Description paths, verdict, `token_usage` |
| LLM audit (optional) | `--audit path.jsonl` | Full system/user request + raw response (+ usage) |
| Batch summary JSON | `logs/*_batch_results.json` | Aggregated corpus run |

### Token percentages

[`rail/client.py`](rail/client.py) reads Ollama’s `prompt_eval_count` / `eval_count` and computes:

- `prompt_pct_of_ctx` = `prompt_tokens / num_ctx * 100`

Here **`num_ctx` is the configured request window** (default **8192** via `RAIL_NUM_CTX`), **not** the model’s native maximum. For example, `qwen3:32b` may report `context_length: 40960` from `ollama show`; that native max is **not** stored in RAIL config today. Percentage in logs is always relative to the configured `num_ctx`.

---

## 8. API and web UI

[`rail serve`](rail/cli.py) runs FastAPI from [`rail/web.py`](rail/web.py) (default bind `0.0.0.0:8000`).

| Route | Purpose |
|-------|---------|
| `GET /` | HTML form |
| `POST /classify` | HTML result (same classify path as API) |
| `POST /api/classify` | JSON → full `RailResult` |
| `GET /api/health` | Ollama reachability + config snapshot |
| `GET /docs` | OpenAPI |

HTML and API share [`run_classify_service`](rail/web.py) → [`pipeline.classify`](rail/pipeline.py). No auth in v1 (LAN research use).

---

## 9. Configuration

Loaded by [`load_config()`](rail/config.py):

| Variable | Default | Meaning |
|----------|---------|---------|
| `OLLAMA_HOST` / `RAIL_OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `RAIL_MODEL` | `qwen3:32b` | Primary model |
| `RAIL_DIM_MODEL` | `qwen3:14b` | Dimension model when `hetero` |
| `RAIL_PROFILE` | `single` | `single` \| `hetero` |
| `RAIL_NUM_CTX` | `8192` | Context window passed to Ollama |
| `RAIL_SEED` | `7` | Sampling seed |
| `RAIL_RESEARCH_LOG` | `<repo>/logs/rail_research.jsonl` | Panel research JSONL (repo root unless overridden) |
| `RAIL_AUDIT` | unset | Optional LLM I/O audit JSONL |
| `RAIL_EXPERT_PROMPTS` | `<repo>/prompts/rail_experts_claude_v6.json` | Panel prompts JSON |
| `RAIL_QUOTE_CHECK` | `true` | CR-1 quote containment (`0`/`false`/`off`/`no` disables) |
| `RAIL_WEB_HOST` / `RAIL_WEB_PORT` | `0.0.0.0` / `8000` | Serve bind |

Temperature is always `0` in code (not overridable to non-zero).

---

## 10. Schemas (panel result)

Pydantic models in [`rail/schemas.py`](rail/schemas.py):

- `EvidenceVerdict` — provisional level, flags, rules, rationale (R9 **not** in `applied_rules`; flags + aggregator)
- `DimensionVerdict` / `DimensionResult` — cap ∈ {4,6,9}, quote, key/name; optional `coerced` / `original_cap` / `coercion_reason`
- `ChiefVerdict` — proposed level, justification, dissent
- `RailResult` — `final_level`, `deterministic_level` (\(\ell^*\)), `applied_caps`, nested expert outputs, `model_info`

Baseline returns a smaller `BaselineVerdict` (`level`, justification, …); CLI prints `Level:` (scheme-agnostic label).

---

## 11. Tests

Under [`tests/`](tests/):

| Area | Files (examples) |
|------|------------------|
| Aggregation | `test_aggregate.py` |
| Parsing / fail-neutral | `test_parsing.py` |
| Pipeline (mocked) | `test_pipeline.py` |
| Prompts JSON | `test_prompts_json.py` |
| Baseline / batches | `test_baseline*.py`, `test_rail_batch.py` |
| Web API | `test_web.py` |
| Live Ollama | `test_live.py` (skipped unless `RAIL_LIVE=1`) |

```bash
pytest                 # offline
RAIL_LIVE=1 pytest     # requires Ollama + pulled model
```

---

## 12. End-to-end call flow (panel)

1. CLI / web / `rail-batch` builds a [`Config`](rail/config.py).
2. [`classify(description, cfg)`](rail/pipeline.py) calls Evidence + D1–D6 via [`agents`](rail/agents.py) and [`client.chat`](rail/client.py) (JSON schema from Pydantic).
3. Caps and flags feed [`finalize`](rail/aggregate.py) → \(\ell^*\).
4. Unless `--no-chief`, Chief runs; level clamped; `"CHIEF"` may be appended to `applied_caps`.
5. `RailResult` is returned; research log appends; batch writers serialize to JSON/JSONL.

That is the complete as-built panel path used for research comparisons against the single-shot baseline.
