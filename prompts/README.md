# Prompts

Editable templates for RAIL and comparison baselines.

| File | Used by |
|------|---------|
| [`rail_experts_claude_v6.json`](rail_experts_claude_v6.json) | **Default** panel prompts (`rail classify` / `rail-batch`) |
| [`rail_experts_claude_v5.json`](rail_experts_claude_v5.json) | Older Claude-calibrated panel (ablation / reproduction) |
| [`rail_experts.json`](rail_experts.json) | Original panel JSON (ablation / reproduction) |
| [`baseline_general.txt`](baseline_general.txt) | `rail-baseline` (default) |

## Panel experts (JSON)

One JSON file holds every expert prompt, keyed by role:

- `evidence`
- `D1` … `D6`
- `chief`

Each entry has `system` and `user`. Placeholders:

- `{description}` — work description
- `{panel_report}` — assembled panel summary (chief)
- `{l_star}` / `{binding}` — deterministic recommendation (chief)

Default: `prompts/rail_experts_claude_v6.json` (argument-from-absence rules on D1–D6, D5 negative calibration, Evidence demo-endpoint ≠ operational). Quote containment (CR-1) is enforced in Python by default; see below.

```bash
rail classify --file data/example.txt
# or: export RAIL_EXPERT_PROMPTS=prompts/my_variant.json
```

### Reproduce older (pre–CR-1 / pre-v6) runs

```bash
rail classify --file data/example.txt \
  --no-quote-check \
  --prompts prompts/rail_experts.json
# or: --prompts prompts/rail_experts_claude_v5.json
```

## Baseline

```bash
rail-baseline -p prompts/baseline_general.txt -d data/example.txt
```

Use `{description}` inside the baseline prompt file when you want the work text inlined.
