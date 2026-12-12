"""Intake and human-in-the-loop clarification graph nodes.

Purpose: Normalizes initial hiring requests, assesses operational clarity, pauses
for user input via `interrupt()`, and merges answers back into state.
Inputs: `ScoutState` and injected strong-tier chat models (except `ask_user_node`).
Outputs: Partial state updates (`assessment`, `resolved_request`, `pending_questions`,
`clarifications`, `assumptions`, `trace`).
Why it exists: Separates LLM reasoning (`assess_request`, `merge_answers`) from the
pure `interrupt()` pause (`ask_user`) because LangGraph replays the interrupted node
from its first line upon resume.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from scout.config import DEFAULT_ADZUNA_COUNTRY, SUPPORTED_ADZUNA_COUNTRIES
from scout.llm import invoke_structured
from scout.prompts.assess_request import build_assess_request_messages
from scout.prompts.merge_answers import build_merge_answers_messages
from scout.routing import MAX_CLARIFICATION_ROUNDS
from scout.schemas import (
    COUNTRY_TO_CURRENCY,
    ClarificationQA,
    HiringRequest,
    IntakeAssessment,
    MergedRequestUpdate,
    ResolvedRequest,
)
from scout.state import ScoutState


def intake_node(state: ScoutState) -> dict[str, Any]:
    """Normalize initial HiringRequest inputs and initialize loop counters."""
    raw = state["request"]
    normalized = HiringRequest(
        role=raw.role.strip(),
        location=raw.location.strip(),
        seniority=raw.seniority.strip() if raw.seniority else None,
        remote_preference=raw.remote_preference,
        currency=raw.currency.strip().upper() if raw.currency else None,
    )
    return {
        "request": normalized,
        "clarification_round": state.get("clarification_round", 0),
        "retry_count": state.get("retry_count", 0),
        "brief_verify_attempts": state.get("brief_verify_attempts", 0),
        "trace": ["node:intake"],
    }


def _apply_country_guard(assessment: IntakeAssessment) -> IntakeAssessment:
    """Reject unsupported Adzuna countries deterministically even if an LLM returned clear."""
    if assessment.resolved is None:
        return assessment

    country = assessment.resolved.country.lower().strip()
    if country in SUPPORTED_ADZUNA_COUNTRIES:
        local_currency = COUNTRY_TO_CURRENCY.get(country, assessment.resolved.currency)
        updated_resolved = assessment.resolved.model_copy(
            update={"country": country, "currency": local_currency}
        )
        return assessment.model_copy(update={"resolved": updated_resolved})

    supported_sample = ", ".join(sorted(SUPPORTED_ADZUNA_COUNTRIES))
    return IntakeAssessment(
        is_clear=False,
        ambiguities=[
            *assessment.ambiguities,
            f"Country code '{country}' is not supported by the Adzuna API.",
        ],
        questions=[
            f"Adzuna does not support '{country}'. Which supported country should I search "
            f"({supported_sample})?"
        ],
        resolved=None,
    )


def _fallback_resolved_request(
    request: HiringRequest,
    *,
    default_country: str = DEFAULT_ADZUNA_COUNTRY,
) -> ResolvedRequest:
    """Construct a best-effort ResolvedRequest when clarification reaches the round cap."""
    country = default_country if default_country in SUPPORTED_ADZUNA_COUNTRIES else "us"
    return ResolvedRequest(
        role_family=request.role,
        title_variants=[request.role],
        country=country,
        where=request.location,
        currency=COUNTRY_TO_CURRENCY[country],
        requested_currency=request.currency,
        seniority=request.seniority,
        remote_preference=request.remote_preference,
    )


def assess_request_node(
    state: ScoutState,
    *,
    llm: Any,
    fallback_llm: Any | None = None,
) -> dict[str, Any]:
    """Assess whether the hiring request is operationally clear or requires user input."""
    request = state["request"]
    clarifications = state.get("clarifications", [])
    clarification_round = state.get("clarification_round", 0)
    at_cap = clarification_round >= MAX_CLARIFICATION_ROUNDS

    raw_assessment = invoke_structured(
        llm,
        IntakeAssessment,
        build_assess_request_messages(request, clarifications, force_resolve=at_cap),
        fallback_model=fallback_llm,
    )
    assessment = _apply_country_guard(raw_assessment)
    new_assumptions: list[str] = []

    if assessment.is_clear and assessment.resolved is not None:
        resolved = assessment.resolved
        if (
            request.currency
            and request.currency.upper() != resolved.currency.upper()
        ):
            new_assumptions.append(
                f"Requested currency {request.currency.upper()} was not converted; "
                f"compensation is reported in local {resolved.currency.upper()}."
            )
        return {
            "assessment": assessment,
            "resolved_request": resolved,
            "pending_questions": [],
            "assumptions": new_assumptions,
            "trace": [
                f"node:assess_request:clear=True:round={clarification_round}"
            ],
        }

    if at_cap:
        resolved = assessment.resolved or _fallback_resolved_request(request)
        reason = "; ".join(assessment.ambiguities) if assessment.ambiguities else "unresolved input"
        new_assumptions.append(
            f"Reached max clarification rounds ({MAX_CLARIFICATION_ROUNDS}); proceeded with "
            f"best-effort scope ({resolved.role_family} in {resolved.where}, "
            f"country={resolved.country}) despite remaining ambiguity: {reason}."
        )
        if (
            request.currency
            and request.currency.upper() != resolved.currency.upper()
        ):
            new_assumptions.append(
                f"Requested currency {request.currency.upper()} was not converted; "
                f"compensation is reported in local {resolved.currency.upper()}."
            )
        forced_assessment = IntakeAssessment(
            is_clear=True,
            ambiguities=assessment.ambiguities,
            questions=[],
            resolved=resolved,
        )
        return {
            "assessment": forced_assessment,
            "resolved_request": resolved,
            "pending_questions": [],
            "assumptions": new_assumptions,
            "trace": [
                f"node:assess_request:cap_reached:round={clarification_round}"
            ],
        }

    questions = list(assessment.questions[:3])
    if not questions:
        questions = [
            f"Please clarify the target job specialization and specific city/country for "
            f"'{request.role}' in '{request.location}'."
        ]
        assessment = assessment.model_copy(update={"questions": questions})

    return {
        "assessment": assessment,
        "resolved_request": None,
        "pending_questions": questions,
        "assumptions": new_assumptions,
        "trace": [
            f"node:assess_request:clear=False:round={clarification_round}:questions={len(questions)}"
        ],
    }


def ask_user_node(state: ScoutState) -> dict[str, Any]:
    """Pause graph execution using `interrupt()` to collect answers to pending questions.

    Contains zero LLM calls because LangGraph restarts the interrupted node from the
    beginning upon resume.
    """
    questions = state.get("pending_questions", [])
    next_round = state.get("clarification_round", 0) + 1
    answers = interrupt({"questions": questions, "round": next_round})
    return {
        "pending_answers": answers,
        "clarification_round": next_round,
        "trace": [f"node:ask_user:round={next_round}"],
    }


def _pair_questions_and_answers(
    questions: list[str],
    raw_answers: list[str] | str | None,
) -> list[ClarificationQA]:
    """Pair asked questions with the user's resume payload cleanly."""
    if not questions:
        text = raw_answers if isinstance(raw_answers, str) else " ".join(raw_answers or [])
        return [ClarificationQA(question="Clarification", answer=text.strip())]

    if isinstance(raw_answers, list):
        cleaned = [str(ans).strip() for ans in raw_answers]
        paired: list[ClarificationQA] = []
        for idx, question in enumerate(questions):
            answer = cleaned[idx] if idx < len(cleaned) else ""
            paired.append(ClarificationQA(question=question, answer=answer))
        return paired

    single = str(raw_answers or "").strip()
    return [ClarificationQA(question=q, answer=single) for q in questions]


def merge_answers_node(
    state: ScoutState,
    *,
    llm: Any,
    fallback_llm: Any | None = None,
) -> dict[str, Any]:
    """Record clarification Q&A history and fold answers into the hiring request."""
    questions = state.get("pending_questions", [])
    raw_answers = state.get("pending_answers")
    new_qa = _pair_questions_and_answers(questions, raw_answers)

    merged = invoke_structured(
        llm,
        MergedRequestUpdate,
        build_merge_answers_messages(state["request"], new_qa),
        fallback_model=fallback_llm,
    )
    return {
        "request": merged.updated_request,
        "clarifications": new_qa,
        "assumptions": merged.assumptions,
        "pending_questions": [],
        "pending_answers": None,
        "trace": ["node:merge_answers"],
    }
