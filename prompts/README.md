# Prompts

Editable templates for RAIL and comparison baselines.

| File | Used by |
|------|---------|
| [`rail_experts.json`](rail_experts.json) | `rail classify` / panel (all experts in one JSON) |
| [`baseline_general.txt`](baseline_general.txt) | `rail-baseline` (default) |

## Panel experts (`rail_experts.json`)

One JSON file holds every expert prompt, keyed by role:

- `evidence`
- `D1` … `D6`
- `chief`

Each entry has `system` and `user`. Placeholders:

- `{description}` — work description
- `{panel_report}` — assembled panel summary (chief)
- `{l_star}` / `{binding}` — deterministic recommendation (chief)

```bash
rail classify --file data/example.txt --prompts prompts/rail_experts.json
# or: export RAIL_EXPERT_PROMPTS=prompts/my_variant.json
```

## Baseline

```bash
rail-baseline -p prompts/baseline_general.txt -d data/example.txt
```

Use `{description}` inside the baseline prompt file when you want the work text inlined.
