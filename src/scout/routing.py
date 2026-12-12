"""Pure conditional routing functions for the Talent Market Scout graph.

Purpose: Evaluates state fields to decide graph transitions without calling any LLM.
Inputs: Read-only `ScoutState` dictionary.
Outputs: Route key strings consumed by `StateGraph.add_conditional_edges`.
Why it exists: Keeps branching decisions deterministic, transparent, and testable
without mocking an LLM.
"""

from __future__ import annotations

from typing import Literal

from scout.config import SUPPORTED_ADZUNA_COUNTRIES
from scout.state import ScoutState

MAX_CLARIFICATION_ROUNDS = 2


def route_clarity(state: ScoutState) -> Literal["ask_user", "clear"]:
    """Route to `ask_user` when the request is unclear and rounds remain, else `clear`.

    Enforces both operational clarity (role family + supported Adzuna country) and
    the hard cap of `MAX_CLARIFICATION_ROUNDS` (2) so vague answers cannot loop forever.
    """
    assessment = state.get("assessment")
    clarification_round = state.get("clarification_round", 0)

    if (
        assessment is not None
        and assessment.is_clear
        and assessment.resolved is not None
        and assessment.resolved.country.lower() in SUPPORTED_ADZUNA_COUNTRIES
    ):
        return "clear"

    if clarification_round >= MAX_CLARIFICATION_ROUNDS:
        return "clear"

    return "ask_user"
