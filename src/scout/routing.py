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
MIN_RELEVANT_POSTINGS = 30
MAX_BROADEN_RETRIES = 2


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


def route_enough(state: ScoutState) -> Literal["broaden", "enough"]:
    """Route to `broaden` if relevant postings < 30 and retries < 2, else `enough`.

    Depends strictly on `(relevant_count, retry_count)` with zero LLM involvement.
    """
    relevant_count = len(state.get("relevant_ids", []))
    retry_count = state.get("retry_count", 0)

    if relevant_count < MIN_RELEVANT_POSTINGS and retry_count < MAX_BROADEN_RETRIES:
        return "broaden"

    return "enough"
