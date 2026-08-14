# RAIL — Readiness Assessment via Independent LLM-experts

RAIL is a panel-of-experts classifier that assigns a **Unified AI Readiness Level (AIRL, 1–9)** from a natural-language description of an AI/ML work. AIRL unifies heterogeneous readiness frameworks into a nine-level ordinal scale (environmental evidence ladder, dimensional caps, and assignment rules). RAIL operationalizes that scale with independent LLM experts, a deterministic minimum rule, and a chief that may confirm or lower—but never raise—the panel recommendation.

For the full motivation, method, and evaluation, please see our paper:

**Juan Irving Vasquez, Juan Terven, and Laura-Ivoone Garay-Jimenez.** *RAIL: An Automatic Classifier of the Artificial Intelligence Readiness Level.* arXiv:2608.13428, 2026. <https://arxiv.org/abs/2608.13428>

```bibtex
@misc{vasquez2026railautomaticclassifierartificial,
      title={RAIL: An Automatic Classifier of the Artificial Intelligence Readiness Level},
      author={Juan Irving Vasquez and Juan Terven and Laura-Ivoone Garay-Jimenez},
      year={2026},
      eprint={2608.13428},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2608.13428},
}
```

This repository runs fully on [Ollama](https://ollama.com). It is designed for a **24 GB GPU** (for example an RTX 4090) at Q4 with 8k context; smaller models work on less VRAM.

**See also:** [IMPLEMENTATION.md](IMPLEMENTATION.md) (as-built architecture and modules) · [RAIL_implementation_spec.md](RAIL_implementation_spec.md) (original design spec)

## Install

```bash
git clone https://github.com/irvingvasquez/RAIL.git
cd RAIL

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Ollama ≥ 0.5 running locally
ollama serve

# Primary recommendation (~20 GB VRAM at Q4, num_ctx=8192)
ollama pull qwen3:32b
# Optional smaller dimension model for the hetero profile
ollama pull qwen3:14b
```

Smaller GPU: `ollama pull qwen3:14b` and `export RAIL_MODEL=qwen3:14b`. If `ollama ps` shows CPU spill, lower `RAIL_NUM_CTX` or use a 14B/27B model. Temperature is always `0` with a fixed seed (default `7`).

Default prompt and log files resolve from the **repository root** (the clone that contains `rail/` and `prompts/`), so `rail classify` works from any working directory after install.

```bash
rail doctor
rail classify --file data/example.txt
```

Environment overrides: `RAIL_MODEL`, `RAIL_DIM_MODEL`, `RAIL_PROFILE` (`single`|`hetero`), `RAIL_SEED`, `OLLAMA_HOST`, `RAIL_RESEARCH_LOG`, `RAIL_EXPERT_PROMPTS`.

## Profiles

| Profile | Behavior |
|---------|----------|
| `single` (default) | One model for all 8 calls |
| `hetero` | Large model for Evidence + Chief; smaller for D1–D6. Batch mode phase-batches to avoid load thrash. |

## CLI

```bash
rail doctor
rail classify "Your AI/ML project description…"
rail classify --file desc.txt --json
rail classify --no-chief "…"          # stop at ℓ*
rail batch input.csv --text-col description --out labels.jsonl --resume
rail-batch -d data -o logs/rail_batch_results.json
rail serve --host 0.0.0.0 --port 8000
```

## Data

Put evaluation descriptions in [`data/`](data/). Prompt templates live in [`prompts/`](prompts/):

- Panel experts (Evidence, D1–D6, Chief): [`prompts/rail_experts_claude_v6.json`](prompts/rail_experts_claude_v6.json) (default; older JSONs kept for ablation)
- Baseline single-shot: [`prompts/baseline_general.txt`](prompts/baseline_general.txt)

```bash
rail classify --file data/example.txt
rail-baseline -p prompts/baseline_general.txt -d data/example.txt
rail batch data/descriptions.csv --text-col description --out labels.jsonl
```

## Baseline (comparison method)

Single Ollama call. Reads a **prompt file** and a **description file**, then queries the LLM.
Templates live in [`prompts/`](prompts/) — edit or add variants (e.g. `baseline_conservative.txt`).

```bash
rail-baseline -p prompts/baseline_general.txt -d data/example.txt
rail-baseline --prompt prompts/baseline_general.txt --description data/example.txt --json
rail-baseline -p prompts/baseline_general.txt -d data/example.txt --model qwen3:32b
```

Use `{description}` inside the prompt file as a placeholder for the work text. Logs to `logs/rail_baseline.jsonl` by default (`--no-log` to skip).

Batch over everything in `data/`:

```bash
rail-baseline-batch -d data -p prompts/baseline_general.txt -o logs/baseline_batch_results.json
```

## API + web app

`rail serve` starts one FastAPI process (default bind **`0.0.0.0:8000`** — reachable on your LAN; **no auth in v1**).

| Endpoint | Purpose |
|----------|---------|
| `GET /` | Web form (description → verdict page) |
| `POST /classify` | HTML result (same pipeline as API) |
| `POST /api/classify` | JSON body `{ "description": "…" }` → full `RailResult` |
| `GET /api/health` | Ollama reachability + model config |
| `GET /docs` | OpenAPI |

Example:

```bash
curl -s http://127.0.0.1:8000/api/classify \
  -H 'Content-Type: application/json' \
  -d '{"description":"Validated CNN on real clinical data with ethics approval."}'
```

### Deploying later

v1 is LAN/research. The same `/api/*` contract is meant for public deploy later: put TLS and auth in a reverse proxy, add rate limits, and (for cloud timeouts) an async job/poll API—without rewriting the classifier. A container can run `uvicorn rail.web:app --host 0.0.0.0` with Ollama as a sibling service.

## Research log

Every successful classify (CLI, API, or web) appends one JSONL record to `logs/rail_research.jsonl` (override with `--research-log` / `RAIL_RESEARCH_LOG`):

- `description`, `evidence` (incl. rationale), each dimension’s cap/quote/rationale
- `minimum_rule` (`deterministic_level`, `applied_caps`, `rho`)
- `chief`, `final_level`, `justification`, `model_info`

Optional LLM I/O audit: `--audit path.jsonl`.

## Tests

```bash
pytest                 # offline (no GPU)
RAIL_LIVE=1 pytest     # smoke against real Ollama
```

## Architecture

Seven independent Stage-1 agents (Evidence + D1–D6) → deterministic `ℓ* = min(ℓ, caps, ρ)` → Chief may confirm or lower → hard clamp `AIRL = min(v, ℓ*)` in Python.
