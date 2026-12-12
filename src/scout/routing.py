"""Pure conditional routing functions for the Talent Market Scout graph.

Purpose: Evaluates state fields to decide graph transitions without calling any LLM.
Inputs: Read-only `ScoutState` dictionary.
Outputs: Route key strings or `Send` dispatches consumed by `StateGraph`.
Why it exists: Keeps branching decisions deterministic, transparent, and testable
without mocking an LLM.
"""

from __future__ import annotations

import math
from typing import Literal

from langgraph.types import Send

from scout.config import SUPPORTED_ADZUNA_COUNTRIES
from scout.state import ScoutState

MAX_CLARIFICATION_ROUNDS = 2
MIN_RELEVANT_POSTINGS = 30
MAX_BROADEN_RETRIES = 2
EXTRACT_BATCH_SIZE = 40
MAX_BRIEF_VERIFY_RETRIES = 1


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


def fan_out_batches(
    state: ScoutState,
    *,
    batch_size: int = EXTRACT_BATCH_SIZE,
) -> list[Send] | Literal["aggregate"]:
    """Dispatch relevant postings in uniform batches via `Send`, or skip to `aggregate`."""
    raw_postings = state.get("raw_postings", {})
    relevant_ids = state.get("relevant_ids", [])
    postings = [raw_postings[pid] for pid in relevant_ids if pid in raw_postings]

    if not postings:
        return "aggregate"

    resolved = state.get("resolved_request")
    role_family = resolved.role_family if resolved is not None else state["request"].role
    step = max(1, batch_size)
    num_batches = math.ceil(len(postings) / step)

    return [
        Send(
            "extract_batch",
            {
                "batch_index": idx,
                "postings": postings[idx * step : (idx + 1) * step],
                "role_family": role_family,
            },
        )
        for idx in range(num_batches)
    ]


def route_brief_valid(state: ScoutState) -> Literal["rewrite", "render"]:
    """Route to `rewrite` at most once when verification finds ungrounded numbers."""
    feedback = state.get("brief_verify_feedback")
    attempts = state.get("brief_verify_attempts", 0)
    if feedback and attempts <= MAX_BRIEF_VERIFY_RETRIES:
        return "rewrite"
    return "render"
