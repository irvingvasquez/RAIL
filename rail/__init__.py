"""RAIL — Readiness Assessment via Independent LLM-experts."""

from rail.pipeline import classify
from rail.schemas import RailResult

__all__ = ["classify", "RailResult"]
__version__ = "0.1.0"
