"""Pure unit tests for graph conditional routing functions.

Purpose: Verifies `route_clarity` decisions across clear, unclear, unsupported-country,
and max-clarification-round states without invoking any LLM.
Inputs: Synthetic `ScoutState` dictionaries.
Outputs: Pytest pass/fail assertions.
Why it exists: Keeps routing rules deterministic and isolated from prompt behavior.
"""

from __future__ import annotations

import pytest

from scout.routing import (
    MAX_BROADEN_RETRIES,
    MAX_CLARIFICATION_ROUNDS,
    MIN_RELEVANT_POSTINGS,
    route_clarity,
    route_enough,
)
from scout.schemas import HiringRequest, IntakeAssessment, ResolvedRequest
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
