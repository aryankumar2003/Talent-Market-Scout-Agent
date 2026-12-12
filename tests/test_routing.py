"""Pure unit tests for graph conditional routing functions.

Purpose: Verifies `route_clarity` decisions across clear, unclear, unsupported-country,
and max-clarification-round states without invoking any LLM.
Inputs: Synthetic `ScoutState` dictionaries.
Outputs: Pytest pass/fail assertions.
Why it exists: Keeps routing rules deterministic and isolated from prompt behavior.
"""

from __future__ import annotations

import pytest
from langgraph.types import Send

from scout.routing import (
    EXTRACT_BATCH_SIZE,
    MAX_BRIEF_VERIFY_RETRIES,
    MAX_BROADEN_RETRIES,
    MAX_CLARIFICATION_ROUNDS,
    MIN_RELEVANT_POSTINGS,
    fan_out_batches,
    route_brief_valid,
    route_clarity,
    route_enough,
)
from scout.schemas import HiringRequest, IntakeAssessment, Posting, ResolvedRequest
from scout.state import ScoutState


def _resolved(country: str = "in", where: str = "Bangalore") -> ResolvedRequest:
    return ResolvedRequest(
        role_family="Data Analyst",
        title_variants=["Data Analyst"],
        country=country,
        where=where,
        currency="INR" if country == "in" else "USD",
    )


@pytest.mark.parametrize(
    ("is_clear", "country", "clarification_round", "expected"),
    [
        (True, "in", 0, "clear"),
        (True, "us", 1, "clear"),
        (False, "us", 0, "ask_user"),
        (False, "us", 1, "ask_user"),
        (False, "us", MAX_CLARIFICATION_ROUNDS, "clear"),
        # Unsupported Adzuna country must not pass clarity until round cap is reached.
        (True, "jp", 0, "ask_user"),
        (True, "xx", 1, "ask_user"),
        (True, "jp", MAX_CLARIFICATION_ROUNDS, "clear"),
    ],
)
def test_route_clarity(
    is_clear: bool,
    country: str,
    clarification_round: int,
    expected: str,
) -> None:
    assessment = IntakeAssessment(
        is_clear=is_clear,
        ambiguities=[] if is_clear else ["Ambiguous request"],
        questions=[] if is_clear else ["Which role?"],
        resolved=_resolved(country=country) if is_clear else None,
    )
    state: ScoutState = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "assessment": assessment,
        "clarification_round": clarification_round,
    }
    assert route_clarity(state) == expected


def test_route_clarity_handles_missing_assessment() -> None:
    state: ScoutState = {
        "request": HiringRequest(role="Engineer", location="Texas"),
        "clarification_round": 0,
    }
    assert route_clarity(state) == "ask_user"


@pytest.mark.parametrize(
    ("relevant_count", "retry_count", "expected"),
    [
        (0, 0, "broaden"),
        (MIN_RELEVANT_POSTINGS - 1, 0, "broaden"),
        (MIN_RELEVANT_POSTINGS - 1, 1, "broaden"),
        (MIN_RELEVANT_POSTINGS - 1, MAX_BROADEN_RETRIES, "enough"),
        (MIN_RELEVANT_POSTINGS, 0, "enough"),
        (45, 1, "enough"),
    ],
)
def test_route_enough(
    relevant_count: int,
    retry_count: int,
    expected: str,
) -> None:
    state: ScoutState = {
        "relevant_ids": [f"id-{i}" for i in range(relevant_count)],
        "retry_count": retry_count,
    }
    assert route_enough(state) == expected


def test_fan_out_batches_routes_empty_to_aggregate_and_splits_above_200() -> None:
    empty_state: ScoutState = {
        "request": HiringRequest(role="Data Analyst", location="Austin, TX"),
        "raw_postings": {},
        "relevant_ids": [],
    }
    assert fan_out_batches(empty_state) == "aggregate"

    postings = {f"p-{i}": Posting(id=f"p-{i}", title="Data Analyst") for i in range(210)}
    full_state: ScoutState = {
        "request": HiringRequest(role="Data Analyst", location="Austin, TX"),
        "resolved_request": _resolved(country="us", where="Austin, TX"),
        "raw_postings": postings,
        "relevant_ids": list(postings.keys()),
    }
    sends = fan_out_batches(full_state, batch_size=EXTRACT_BATCH_SIZE)
    assert isinstance(sends, list)
    assert all(isinstance(item, Send) and item.node == "extract_batch" for item in sends)
    batch_sizes = [len(item.arg["postings"]) for item in sends]
    assert batch_sizes == [40, 40, 40, 40, 40, 10]


@pytest.mark.parametrize(
    ("feedback", "attempts", "expected"),
    [
        (None, 0, "render"),
        ("Mismatch found", 1, "rewrite"),
        ("Still mismatched", MAX_BRIEF_VERIFY_RETRIES + 1, "render"),
    ],
)
def test_route_brief_valid(
    feedback: str | None,
    attempts: int,
    expected: str,
) -> None:
    state: ScoutState = {
        "brief_verify_feedback": feedback,
        "brief_verify_attempts": attempts,
    }
    assert route_brief_valid(state) == expected
