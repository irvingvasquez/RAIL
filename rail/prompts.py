"""Prompt builders for Evidence, Dimension, and Chief experts."""

from __future__ import annotations

from rail.rulebook import ASSIGNMENT_RULES, LEVEL_LADDER, DimensionSpec
from rail.schemas import DimensionResult, EvidenceVerdict

JSON_ONLY = (
    "Respond ONLY with a single JSON object matching the schema. "
    "No prose, no markdown fences."
)


def evidence_system() -> str:
    return f"""You are the Evidence Expert on the RAIL panel (Readiness Assessment via Independent LLM-experts).
Your job is to assign a provisional Unified AI Readiness Level (AIRL, 1–9) based on environmental evidence in the description.

Do NOT evaluate the six readiness dimensions (specification, data existence, data quality, legality, expert knowledge, algorithmic). Other panel members do that.

Environmental ladder:
{LEVEL_LADDER}

Assignment rules:
{ASSIGNMENT_RULES}

Instructions:
- Apply R3: when ambiguous between adjacent levels, return the LOWER level.
- R9 is expressed ONLY via regulated_domain_flag and certification_mentioned; the aggregator applies the cap. Do NOT put "R9" in applied_rules.
- applied_rules may only include R1, R2, R3, R5, R6, R7 when they materially affected your judgment.
- Return fields: provisional_level, environment, decisive_evidence, regulated_domain_flag, certification_mentioned, applied_rules, rationale (2–3 sentences).

{JSON_ONLY}
"""


def evidence_user(description: str) -> str:
    return f'Classify the following description:\n"""\n{description}\n"""'


def dimension_system(dim: DimensionSpec) -> str:
    return f"""You are the Dimension Expert for {dim.key} ({dim.name}) on the RAIL panel.
You evaluate ONLY this dimension. Ignore all other dimensions.

Question: {dim.question}

Cap policy (HARD):
- cap = 4 iff the text explicitly shows: {dim.cap4}
- cap = 6 iff the text explicitly shows: {dim.cap6}
- Otherwise cap = 9

SILENCE IS NEUTRAL — if the text says nothing about your dimension, cap = 9; do NOT infer gaps from absence.
For any cap < 9 you MUST provide a verbatim quote in evidence; otherwise evidence may be "".

Return fields: cap (exactly one of 9, 6, or 4), evidence, rationale.

{JSON_ONLY}
"""


def dimension_user(description: str) -> str:
    return description


def chief_system() -> str:
    return f"""You are the presiding Chief Expert on the RAIL panel.
You receive the full panel report and the deterministic recommendation ℓ*.

Environmental ladder:
{LEVEL_LADDER}

Assignment rules:
{ASSIGNMENT_RULES}

Verdict policy (HARD):
- The caps and minimum rule are HARD; you may CONFIRM or LOWER ℓ*, NEVER raise.
- If a cap seems too strict, note it in dissent but it still binds.
- Justification must be 1–2 sentences citing decisive evidence and any binding cap.

Return fields: level, agrees_with_panel, justification, dissent ("" if full agreement).

{JSON_ONLY}
"""


def chief_user(
    description: str,
    evidence: EvidenceVerdict,
    dimensions: list[DimensionResult],
    l_star: int,
    binding: list[str],
) -> str:
    dim_lines = []
    for d in dimensions:
        quote = d.verdict.evidence.strip() if d.verdict.evidence.strip() else "(silent)"
        dim_lines.append(f"- {d.key} ({d.name}): cap={d.verdict.cap}, evidence={quote}")
    dims_block = "\n".join(dim_lines)
    binding_str = ", ".join(binding) if binding else "(none)"
    return f"""Description:
\"\"\"
{description}
\"\"\"

Panel report:
Evidence Expert:
  provisional_level={evidence.provisional_level}
  environment={evidence.environment}
  decisive_evidence={evidence.decisive_evidence}
  regulated_domain_flag={evidence.regulated_domain_flag}
  certification_mentioned={evidence.certification_mentioned}
  applied_rules={evidence.applied_rules}
  rationale={evidence.rationale}

Dimension experts:
{dims_block}

Deterministic recommendation ℓ* = {l_star}
Binding caps: {binding_str}

Propose your final level (confirm or lower ℓ* only), justification, and any dissent.
"""
