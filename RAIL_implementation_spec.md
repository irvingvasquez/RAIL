# RAIL — Local Implementation Specification (Ollama / RTX 4090)

**Document type:** Implementation specification for an expert engineer (or Claude Desktop / Claude Code).
**Goal:** Implement **RAIL** (*Readiness Assessment via Independent LLM-experts*), the panel-of-experts classifier that assigns a **Unified AI Readiness Level (AIRL, 1–9)** to a natural-language description of an AI/ML work, running **fully locally** on Ollama with models that fit a single **RTX 4090 (24 GB VRAM)**.

This spec is self-contained: everything needed (architecture, prompts content, JSON contracts, aggregation math, model choices, tests, acceptance criteria) is in this document.

---

## 1. Architecture (what to build)

RAIL is a three-stage pipeline. Stages 1 and 3 are LLM calls; Stage 2 is pure Python.

```
description ──┬─► [Evidence Expert]        ─► ℓ ∈ {1..9}, flags r,z, rules, evidence
              ├─► [D1 Specification]       ─► c1 ∈ {9,6,4} + quoted evidence
              ├─► [D2 Data existence]      ─► c2
              ├─► [D3 Data quality]        ─► c3
              ├─► [D4 Data legality]       ─► c4
              ├─► [D5 Expert knowledge]    ─► c5
              └─► [D6 Algorithmic]         ─► c6
                                │
                  Stage 2 (deterministic, no LLM):
                     ℓ* = min(ℓ, c1..c6, ρ)
                     ρ = 7 if (r=1 and z=0) else 9
                                │
              [Chief Expert] receives full panel report + ℓ*
                     proposes v, writes final justification, records dissent
                                │
                  Hard clamp:  AIRL = min(v, ℓ*)     ← chief may confirm or
                                                        lower, NEVER raise
```

**Invariants (must hold in code, not only in prompts):**

1. **Independence:** the seven Stage-1 agents never see each other's outputs.
2. **Silence is neutral:** a dimension agent may cap only on affirmative quoted evidence; a malformed/unparsable response defaults to cap = 9 (fail-neutral), never to a penalty.
3. **Hard clamp:** `final = min(v, ℓ*)` is enforced in Python regardless of what the chief expert returns.
4. **Determinism knobs:** all LLM calls use `temperature = 0` and a fixed `seed`.
5. **Auditability:** the output object preserves every agent verdict, quotes, binding caps, applied rules, and chief dissent.

---

## 2. Runtime environment and model selection

### 2.1 Prerequisites

- Ollama ≥ 0.5 installed and running (`ollama serve`, default `http://localhost:11434`).
- Python ≥ 3.10. Dependencies: `ollama` (official client) — or plain `httpx`/`requests`; `pydantic` v2 for schema validation. No other hard dependencies.
- NVIDIA driver + CUDA runtime working with Ollama (verify with `ollama ps` showing GPU).

### 2.2 Model choices for 24 GB VRAM

Use the **largest instruct model that fits fully in VRAM at Q4 quantization with an 8k context**. Recommended, in order of preference (pull with `ollama pull <tag>`):

| Role | Primary | Fallbacks |
|---|---|---|
| Evidence Expert & Chief Expert | `qwen3:32b` (Q4_K_M, ≈20 GB) | `qwen2.5:32b-instruct`, `gemma3:27b`, `mistral-small3.1` |
| Dimension Experts (D1–D6) | same 32B model (single-model setup) | `qwen3:14b` or `llama3.1:8b-instruct-q8_0` (heterogeneous setup, see §2.3) |

Notes for the implementer:

- Verify actual VRAM fit at runtime: after the first call run `ollama ps` and assert the model is `100% GPU`. If it spills to CPU, drop `num_ctx` to 8192 or switch to the 27B/24B fallback.
- Set `num_ctx = 8192` (descriptions + rulebook prompt fit comfortably; raise only if descriptions exceed ~5k tokens).
- **Structured output:** Ollama supports constrained JSON via the `format` parameter accepting a JSON Schema. **Use it for every agent call** — pass the Pydantic-generated schema (`Model.model_json_schema()`). This removes most parsing failures. Keep the fail-neutral parser anyway as a second line of defense.
- Model tags drift; treat the model name as a config value (`RAIL_MODEL` env var), not a constant.

### 2.3 Two deployment profiles (implement both, switch by config)

- **Profile A — `single`** (default): one 32B model serves all 8 calls. Simplest; best quality; ~8 sequential generations per classification.
- **Profile B — `hetero`**: 32B for Evidence + Chief (the judgment-heavy roles), 8–14B for the six dimension agents (narrow gap-spotting tasks). Faster batch labeling. Caveat: Ollama keeps one model resident per GPU comfortably; alternating two models triggers load/unload swaps. Mitigate by **phase-batching**: in batch mode, run all dimension-agent calls for all descriptions first (small model resident), then all evidence+chief calls (large model resident). For a single `classify` under `hetero`, expect model load/unload between the dimension phase and the evidence+chief phase; phase-batching applies to `rail batch` only.

### 2.4 Concurrency

Ollama parallelism is controlled by `OLLAMA_NUM_PARALLEL`. With a 32B model at 24 GB there is little headroom for parallel KV caches: **default to sequential calls** (parallel=1) and expose `--parallel N` for users with smaller models. The architecture remains logically parallel (agents independent); execution order must not matter and tests must verify this.

---

## 3. Project layout

```
rail/
├── rail/
│   ├── __init__.py
│   ├── config.py        # model names, host, num_ctx, temperature, seed, profile
│   ├── schemas.py       # Pydantic models: EvidenceVerdict, DimensionVerdict,
│   │                    #   DimensionResult, ChiefVerdict, RailResult
│   ├── rulebook.py      # LEVEL_LADDER, ASSIGNMENT_RULES, DIMENSIONS (data below)
│   ├── prompts.py       # builders: evidence, dimension(spec), chief(report)
│   ├── client.py        # thin Ollama wrapper: chat(model, system, user, schema)
│   │                    #   -> dict; retries; fail-neutral fallback
│   ├── agents.py        # run_evidence, run_dimension, run_chief
│   ├── aggregate.py     # min rule + rho + clamp (pure functions)
│   ├── pipeline.py      # classify(description) -> RailResult; batch(csv/jsonl)
│   └── cli.py           # `rail classify`, `rail batch`, `rail doctor`
├── tests/
│   ├── test_aggregate.py    # offline: rulebook examples, no Ollama
│   ├── test_parsing.py      # fail-neutral, fenced/noisy JSON
│   └── test_live.py         # smoke tests, skipped unless RAIL_LIVE=1
├── pyproject.toml
└── README.md
```

---

## 4. Rulebook content to embed (verbatim data for `rulebook.py`)

### 4.1 Environmental ladder (goes into every agent's system prompt)

```
AIRL 1  Basic principles/idea. Theory, math, literature only. No experiment, no dataset.
AIRL 2  Concept formulated. Exploratory experiments on sample/toy/synthetic data
        probing model properties; use case speculative.
AIRL 3  Proof of principle. Validation in testbeds: public benchmarks or simulated
        data, defined metrics, baseline comparisons.
AIRL 4  Components integrated in the lab. End-to-end pipeline working in a controlled
        environment; prototype-caliber code; full representative datasets.
AIRL 5  Validated on real, representative data of the target use case in a relevant
        environment; application-oriented metrics in addition to ML metrics.
AIRL 6  Capability demonstrated within a larger workflow; stakeholders beyond the
        research team; product requirements with V&V drafted (R&D→product handoff).
AIRL 7  System prototype in the OPERATIONAL environment: pilot, field trial, beta,
        shadow deployment on live data.
AIRL 8  System complete and qualified: requirements verified, deployment tests done,
        certification obtained where applicable; ready to launch.
AIRL 9  Sustained production operation with monitoring for data/concept drift and
        defined maintenance/retraining processes.
```

### 4.2 Assignment rules (Evidence Expert + Chief Expert prompts)

```
R1 System = minimum of essential components.
R2 Evidence over claims: "will be deployed", "aims to" count for nothing.
R3 Conservative tie-breaking: between two adjacent levels, return the LOWER.
R5 No inherited maturity from pretrained/off-the-shelf components.
R6 Generality anchoring: classify at the generality the description CLAIMS;
   narrow evidence for a broad claim -> the level the evidence supports broadly.
R7 Switchbacks: a deployed system under rework is classified at the current
   state of the reworked component.
R9 Regulated domains (healthcare, finance, transport, aviation, ...):
   deployment language without stated certification -> flag; aggregator caps at 7.
```

R4 and R8 are intentionally absent (paper numbering). Do not invent them in prompts or schemas.

### 4.3 Dimension table (one entry per dimension agent)

For each dimension: `key`, `name`, `question`, `cap4` (explicit evidence that caps at ≤4), `cap6` (explicit evidence that caps at ≤6).

| Key | Name | Question | cap = 4 iff text explicitly shows… | cap = 6 iff text explicitly shows… |
|---|---|---|---|---|
| D1 | Specification | Use case & success criteria defined? | no concrete learning target/success criteria exist | criteria defined but not validated with stakeholders |
| D2 | Data existence | Required data exists & access secured? | data doesn't exist / access not secured | data usable for experiments but pipeline not productionized |
| D3 | Data format & quality | Format understood, quality/bias/imbalance measured & handled? | quality unknown or severe bias/imbalance unaddressed | issues measured but only partially mitigated |
| D4 | Data legality | Legal to use the data (GDPR, consent, licensing, FTO)? | legality unclear/disputed or approvals not obtained | legal analysis done but approvals/licenses pending |
| D5 | Expert knowledge | Required domain knowledge captured? | domain clearly needs expertise, none identified/involved | experts engaged but knowledge not machine-usable yet |
| D6 | Algorithmic | Algorithm selected, evaluated on real data, tuned? | no algorithmic approach identified | evaluated on real data but not tuned/hardened for production |

---

## 5. JSON contracts (Pydantic models; also passed as Ollama `format` schemas)

```python
class EvidenceVerdict(BaseModel):
    provisional_level: int          # 1..9  (validate & clamp)
    environment: str                # short label, e.g. "operational pilot"
    decisive_evidence: str          # quote or close paraphrase
    regulated_domain_flag: bool
    certification_mentioned: bool
    applied_rules: list[str]        # subset of {"R1","R2","R3","R5","R6","R7"}
                                    # R9 is NOT listed here — see flags + aggregator rho
    rationale: str                  # 2-3 sentences

class DimensionVerdict(BaseModel):
    cap: int                        # exactly one of {9, 6, 4}; else coerce to 9
    evidence: str                   # verbatim quote, "" if silent
    rationale: str

class DimensionResult(BaseModel):
    key: str                        # e.g. "D4" — filled by code, not the LLM
    name: str                       # e.g. "Data legality" — filled by code
    verdict: DimensionVerdict

class ChiefVerdict(BaseModel):
    level: int                      # 1..9; code clamps to min(level, l_star)
    agrees_with_panel: bool
    justification: str              # 1-2 sentences, dataset-label quality
    dissent: str                    # "" if full agreement

class RailResult(BaseModel):
    final_level: int
    provisional_level: int
    deterministic_level: int        # ℓ*
    applied_caps: list[str]         # e.g. ["D4"], ["R9"], ["D4","CHIEF"]
    justification: str              # chief's, else deterministic composite
    evidence: EvidenceVerdict
    dimensions: list[DimensionResult]
    chief: ChiefVerdict | None
    model_info: dict                # models used, seed, timestamps (audit)
```

---

## 6. Prompt requirements (content, not verbatim strings)

All prompts end with: *"Respond ONLY with a single JSON object matching the schema. No prose, no markdown fences."* (Belt and suspenders on top of `format`.)

**Evidence Expert (system):** role = Evidence Expert on the RAIL panel; include §4.1 ladder + §4.2 rules; explicitly forbid evaluating the six dimensions ("other panel members do that"); require the JSON fields of `EvidenceVerdict`; instruct R3 (ambiguity → lower level); R9 is expressed only via `regulated_domain_flag` / `certification_mentioned` (aggregator applies `rho`) — do **not** put `"R9"` in `applied_rules`. **User:** the description, fenced in `"""`.

**Dimension Expert Di (system):** role = specialist for exactly one dimension; include its question and the two cap criteria verbatim from §4.3; state the cap policy in caps: *SILENCE IS NEUTRAL — if the text says nothing about your dimension, cap = 9; do NOT infer gaps from absence*; require a verbatim quote for any cap < 9. **User:** the description only.

**Chief Expert (system):** role = presiding Chief Expert; include ladder + rules; verdict policy: *the caps and minimum rule are HARD; you may CONFIRM or LOWER ℓ\*, NEVER raise; if a cap seems too strict, note it in `dissent` but it still binds*; the justification must be 1–2 sentences citing decisive evidence and any binding cap. **User:** the description **plus** a structured panel report: evidence verdict (level, environment, evidence, rules, flags, rationale), each dimension's cap with its quote or "(silent)", and the deterministic recommendation ℓ\*.

---

## 7. Deterministic core (`aggregate.py`) — pure functions, no I/O

```python
def rho(regulated: bool, certified: bool) -> int:
    return 7 if (regulated and not certified) else 9

def minimum_rule(l: int, caps: list[int], regulated: bool, certified: bool) -> tuple[int, list[str]]:
    candidates = {"evidence": l, "R9": rho(regulated, certified)}
    candidates |= {f"D{i+1}": c for i, c in enumerate(caps)}
    l_star = min(candidates.values())
    # Neutral 9 never "applies": drop R9=9 and silent dimension caps of 9
    binding = sorted(
        k for k, v in candidates.items()
        if v == l_star and k != "evidence" and v < 9
    )
    return l_star, binding

def clamp(v: int, l_star: int) -> int:
    return max(1, min(v, l_star))
```

Edge cases to honor: caps equal to 9 are never binding; a cap numerically above ℓ\* is **not** binding; multiple equal minima that are `< 9` are all reported; `CHIEF` is appended to `applied_caps` only when the chief lowers below ℓ\*.

---

## 8. Client behavior (`client.py`)

- One function: `chat(model, system, user, schema, cfg) -> dict`.
- Call Ollama `/api/chat` with `options={"temperature": 0, "seed": cfg.seed, "num_ctx": cfg.num_ctx}` and `format=schema`.
- **Retries:** up to 2 retries on connection errors or invalid JSON (re-ask with the parse error appended). After retries fail: for dimension agents → return the neutral verdict `{"cap": 9, "evidence": "", "rationale": "fail-neutral: <err>"}`; for the evidence agent → raise (there is no safe neutral level); for the chief → fall back to the deterministic result (`v = ℓ*`, `dissent = "chief unavailable"`).
- **Parsing fallback:** strip code fences, extract outermost `{...}`, `json.loads`; validate with Pydantic; coerce out-of-range values (`cap ∉ {9,6,4} → 9`; levels clamped to 1..9).
- Log every request/response pair to a JSONL audit file when `--audit path` is set.

---

## 9. CLI

```
rail classify "text..."            # or --file f.txt, or stdin
     [--json]                      # full RailResult
     [--no-chief]                  # stop at ℓ* (ablation mode)
     [--model qwen3:32b] [--profile single|hetero] [--seed 7]

rail batch input.csv --text-col description --out labels.jsonl
     [--resume]                    # skip rows already in out file (idempotent)
     # writes one RailResult per line -> training data with rationales

rail doctor                        # checks: ollama reachable, model pulled,
                                   # 100% GPU residency, num_ctx fits, seed fixed
```

Human-readable output of `classify`:

```
AIRL: 4
Panel recommendation ℓ*: 4   (evidence level was 5)
Caps applied: D4
Chief: confirms  |  dissent: —
Justification: <one–two sentences>
```

---

## 10. Tests and acceptance criteria

### 10.1 Offline unit tests (no Ollama; mock `client.chat`)

Must reproduce these rulebook examples exactly:

| Case | Mocked panel | Expected |
|---|---|---|
| Real-data PoC | ℓ=5, all caps 9 | AIRL 5, no caps |
| Legal gap | ℓ=5, D4 cap=4 | AIRL 4, caps=[D4] |
| Regulated, no cert | ℓ=9, r=1, z=0, caps 9 | AIRL 7, caps=[R9] |
| Monitored production | ℓ=9, r=0 | AIRL 9 |
| Two caps | ℓ=8, D1=6, D4=4 | AIRL 4, caps=[D4] |
| Non-binding cap | ℓ=3, D2=6 | AIRL 3, caps=[] |
| Chief confirms | ℓ*=4, v=4 | AIRL 4 |
| Chief lowers | ℓ*=4, v=3 | AIRL 3, caps include CHIEF |
| Chief cannot raise | ℓ*=4, v=8 | AIRL 4 (clamped) |
| Fail-neutral | dimension returns garbage | cap treated as 9 |
| Order independence | permute agent execution order | identical RailResult |

### 10.2 Live smoke tests (`RAIL_LIVE=1`, real Ollama)

Classify 5 short canonical descriptions (one per band: theory / benchmark / real-data PoC / pilot / monitored production) and assert the result lands within ±1 of the expected level, with valid JSON on the first attempt for ≥ 4 of 5. These are smoke tests, not benchmarks — local models will disagree with the rulebook more than frontier models; the point is wiring, schema conformance, and determinism (same seed → same output, run twice).

### 10.3 Acceptance checklist

- [ ] `rail doctor` passes on a clean machine with only Ollama + pulled model.
- [ ] All offline tests green without a GPU or network.
- [ ] Invariants 1–5 in §1 enforced in code (grep-able: clamp, fail-neutral, temperature=0).
- [ ] `rail batch` is resumable and emits one valid `RailResult` JSON per line.
- [ ] Full audit trail reproducible: same input + seed + model ⇒ identical output.
- [ ] README documents model pull commands, VRAM expectations, and both profiles.

---

## 11. Out of scope (do not build now)

Self-consistency voting (k runs per agent, majority cap), a web UI, distillation of the labeled outputs into a single fine-tuned classifier, and support for cloud APIs. Design the `client.py` interface so a cloud backend could be added later behind the same `chat()` signature, but implement only Ollama.
