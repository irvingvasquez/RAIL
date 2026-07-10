"""Deterministic aggregation: rho, minimum rule, clamp."""

from __future__ import annotations


def rho(regulated: bool, certified: bool) -> int:
    return 7 if (regulated and not certified) else 9


def minimum_rule(
    l: int,
    caps: list[int],
    regulated: bool,
    certified: bool,
) -> tuple[int, list[str]]:
    candidates: dict[str, int] = {"evidence": l, "R9": rho(regulated, certified)}
    candidates |= {f"D{i + 1}": c for i, c in enumerate(caps)}
    l_star = min(candidates.values())
    # Neutral 9 never "applies": drop R9=9 and silent dimension caps of 9
    binding = sorted(
        k for k, v in candidates.items() if v == l_star and k != "evidence" and v < 9
    )
    return l_star, binding


def clamp(v: int, l_star: int) -> int:
    return max(1, min(v, l_star))


def finalize(
    provisional_level: int,
    caps: list[int],
    regulated: bool,
    certified: bool,
    chief_level: int | None,
) -> tuple[int, int, list[str]]:
    """Return (final_level, l_star, applied_caps). Appends CHIEF when chief lowers."""
    l_star, binding = minimum_rule(provisional_level, caps, regulated, certified)
    applied = list(binding)
    if chief_level is None:
        return l_star, l_star, applied
    final = clamp(chief_level, l_star)
    if final < l_star:
        applied = applied + ["CHIEF"]
    return final, l_star, applied
