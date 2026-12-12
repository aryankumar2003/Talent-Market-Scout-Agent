"""Tests for HITL intake assessment, interrupt/resume, and CLI clarification loop.

Purpose: Verifies clear requests skip the pause, ambiguous requests pause at
`ask_user` and resume via `Command(resume=...)` on the same thread, vague answers
stop after 2 clarification rounds with a recorded assumption, and structured-output
fallback works on malformed responses.
Inputs: Stubbed structured-output LLMs and `MemorySaver`-compiled `StateGraph`.
Outputs: Offline pytest pass/fail assertions.
Why it exists: Proves LangGraph interrupt/resume semantics and edge-case bounds work
deterministically before adding search and analysis nodes.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel

from scout.cli import run_session
from scout.config import Settings
from scout.graph import build_graph
from scout.llm import create_chat_model, invoke_structured
from scout.schemas import (
    BatchExtractionOutput,
    BriefDraft,
    HiringOutlook,
    HiringRequest,
    Insight,
    IntakeAssessment,
    MergedRequestUpdate,
    PostingFacts,
    Recommendation,
    RelevanceBatchOutput,
    ResolvedRequest,
    SearchPlanDraft,
    SkillClusterMap,
)
from tests.fake_jobs import FakeJobsClient


class StubChatModel:
    """Minimal chat-model stub supporting `.with_structured_output()` and `.bind_tools()`."""

    def __init__(self, handler: Callable[[type[BaseModel], list[Any]], Any]) -> None:
        self._handler = handler
        self.calls: list[type[BaseModel]] = []

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
        def _invoke(messages: list[Any]) -> Any:
            self.calls.append(schema)
            if schema is SearchPlanDraft:
                return SearchPlanDraft(
                    title_variants=["Target Role"],
                    max_days_old=30,
                    target_postings=60,
                )
            if schema is RelevanceBatchOutput:
                text = str(messages[-1].content)
                marker = "Candidate postings:\n"
                rows = json.loads(text.split(marker, maxsplit=1)[1])
                return RelevanceBatchOutput(relevant_ids=[r["id"] for r in rows])
            if schema is BatchExtractionOutput:
                text = str(messages[-1].content)
                marker = "Postings:\n"
                rows = json.loads(text.split(marker, maxsplit=1)[1])
                return BatchExtractionOutput(
                    items=[
                        PostingFacts(
                            id=r["id"],
                            relevant=True,
                            raw_skills=["SQL", "Python"],
                            seniority="mid",
                            remote_flag="hybrid",
                        )
                        for r in rows
                    ]
                )
            if schema is SkillClusterMap:
                return SkillClusterMap(clusters=[])
            if schema is BriefDraft:
                raw = str(messages[-1].content).split("Computed Facts Sheet:\n", 1)[1]
                sheet = json.loads(raw.split("\n\nPREVIOUS", 1)[0])
                st = sheet["stats"]
                return BriefDraft(
                    summary=f"{st['relevant_count']} relevant postings found.",
                    insights=[
                        Insight(
                            metric_key="demand_volume",
                            claim=f"{st['relevant_count']} relevant postings analysed.",
                            confidence=st["metric_confidence"]["demand_volume"],
                            n_postings=st["metric_n"]["demand_volume"],
                            evidence_ids=st["metric_evidence"]["demand_volume"][:3],
                        )
                    ],
                    recommendations=Recommendation(
                        suggested_job_title=sheet["role"],
                        salary_band=f"{st['currency']} {round(st['salary_median']):,}"
                        if st.get("salary_median")
                        else "Not disclosed",
                        top_skills=[s["name"] for s in st["top_skills"][:3]],
                    ),
                    hiring_outlook=HiringOutlook(
                        label="Competitive",
                        reason=(
                            f"{st['relevant_count']} postings across "
                            f"{st['distinct_employers']} employers."
                        ),
                    ),
                )
            return self._handler(schema, messages)

        return RunnableLambda(_invoke)

    def bind_tools(self, tools: list[Any]) -> RunnableLambda:
        def _invoke(messages: list[Any]) -> AIMessage:
            if any(isinstance(m, ToolMessage) for m in messages):
                return AIMessage(content="Done.")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "stub-search-1",
                        "name": "search_jobs",
                        "args": {"what": "Target Role", "page": 1, "max_days_old": 30},
                    }
                ],
            )

        return RunnableLambda(_invoke)


def test_clear_request_skips_pause() -> None:
    def handler(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
        assert schema is IntakeAssessment
        return IntakeAssessment(
            is_clear=True,
            ambiguities=[],
            questions=[],
            resolved=ResolvedRequest(
                role_family="Data Analyst",
                title_variants=["Data Analyst", "Business Data Analyst"],
                country="in",
                where="Bangalore",
                currency="INR",
            ),
        )

    stub = StubChatModel(handler)
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("500_plus"),
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "clear-run"}}

    result = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Bangalore")},
        config=config,
    )

    assert "__interrupt__" not in result
    assert result["clarification_round"] == 0
    assert result["resolved_request"].country == "in"
    assert result["resolved_request"].where == "Bangalore"
    assert stub.calls.count(IntakeAssessment) == 1


def test_ambiguous_request_pauses_and_resumes_from_ask_user() -> None:
    assess_invocations = 0

    def handler(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
        nonlocal assess_invocations
        if schema is IntakeAssessment:
            assess_invocations += 1
            if assess_invocations == 1:
                return IntakeAssessment(
                    is_clear=False,
                    ambiguities=["Role 'Engineer' is broad.", "State 'Texas' is broad."],
                    questions=[
                        "Which engineering discipline (e.g., software, civil, mechanical)?",
                        "Which city in Texas (or statewide)?",
                    ],
                    resolved=None,
                )
            return IntakeAssessment(
                is_clear=True,
                ambiguities=[],
                questions=[],
                resolved=ResolvedRequest(
                    role_family="Software Engineer",
                    title_variants=["Software Engineer", "Backend Engineer"],
                    country="us",
                    where="Austin, TX",
                    currency="USD",
                ),
            )

        assert schema is MergedRequestUpdate
        return MergedRequestUpdate(
            updated_request=HiringRequest(
                role="Software Engineer",
                location="Austin, TX",
            ),
            assumptions=[],
        )

    stub = StubChatModel(handler)
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("500_plus"),
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "ambiguous-run"}}

    paused = graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Texas")},
        config=config,
    )

    assert "__interrupt__" in paused
    interrupt_payload = paused["__interrupt__"][0].value
    assert len(interrupt_payload["questions"]) == 2
    assert graph.get_state(config).next == ("ask_user",)
    assert assess_invocations == 1

    resumed = graph.invoke(
        Command(resume=["Software Engineer", "Austin, TX"]),
        config=config,
    )

    assert "__interrupt__" not in resumed
    assert assess_invocations == 2
    assert resumed["clarification_round"] == 1
    assert resumed["resolved_request"].role_family == "Software Engineer"
    assert resumed["resolved_request"].where == "Austin, TX"
    assert len(resumed["clarifications"]) == 2
    assert resumed["clarifications"][0].answer == "Software Engineer"
    assert resumed["clarifications"][1].answer == "Austin, TX"


def test_vague_answers_cap_at_two_rounds_and_record_assumption() -> None:
    def handler(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
        if schema is IntakeAssessment:
            return IntakeAssessment(
                is_clear=False,
                ambiguities=["Role remains vague."],
                questions=["Which specific engineering role?"],
                resolved=None,
            )
        return MergedRequestUpdate(
            updated_request=HiringRequest(role="Engineer", location="Texas"),
            assumptions=["User left engineering specialization open."],
        )

    stub = StubChatModel(handler)
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("500_plus"),
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "vague-loop"}}

    state = graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Texas")},
        config=config,
    )
    assert "__interrupt__" in state

    # Round 1 vague answer
    state = graph.invoke(Command(resume=["any engineering"]), config=config)
    assert "__interrupt__" in state
    assert state["clarification_round"] == 1

    # Round 2 vague answer -> cap reached, must proceed without round 3
    state = graph.invoke(Command(resume=["still not sure"]), config=config)
    assert "__interrupt__" not in state
    assert state["clarification_round"] == 2
    assert state["resolved_request"] is not None
    assert any("max clarification rounds (2)" in a for a in state["assumptions"])


def test_unsupported_country_guard_forces_clarification() -> None:
    calls = 0

    def handler(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
        nonlocal calls
        if schema is IntakeAssessment:
            calls += 1
            if calls == 1:
                # Simulate an LLM erroneously returning an unsupported country ("jp").
                return IntakeAssessment(
                    is_clear=True,
                    ambiguities=[],
                    questions=[],
                    resolved=ResolvedRequest(
                        role_family="Data Analyst",
                        title_variants=["Data Analyst"],
                        country="jp",
                        where="Tokyo",
                        currency="JPY",
                    ),
                )
            return IntakeAssessment(
                is_clear=True,
                ambiguities=[],
                questions=[],
                resolved=ResolvedRequest(
                    role_family="Data Analyst",
                    title_variants=["Data Analyst"],
                    country="sg",
                    where="Singapore",
                    currency="SGD",
                ),
            )
        return MergedRequestUpdate(
            updated_request=HiringRequest(role="Data Analyst", location="Singapore"),
            assumptions=[],
        )

    stub = StubChatModel(handler)
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("500_plus"),
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "country-guard"}}

    paused = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Tokyo")},
        config=config,
    )
    assert "__interrupt__" in paused
    assert "does not support 'jp'" in paused["__interrupt__"][0].value["questions"][0]

    resumed = graph.invoke(Command(resume=["Singapore"]), config=config)
    assert "__interrupt__" not in resumed
    assert resumed["resolved_request"].country == "sg"


def test_cli_run_session_resumes_interrupt_on_same_thread() -> None:
    round_seen = 0

    def handler(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
        nonlocal round_seen
        if schema is IntakeAssessment:
            round_seen += 1
            if round_seen == 1:
                return IntakeAssessment(
                    is_clear=False,
                    ambiguities=["Ambiguous role"],
                    questions=["Which specialization?"],
                    resolved=None,
                )
            return IntakeAssessment(
                is_clear=True,
                ambiguities=[],
                questions=[],
                resolved=ResolvedRequest(
                    role_family="Civil Engineer",
                    title_variants=["Civil Engineer"],
                    country="us",
                    where="Dallas, TX",
                    currency="USD",
                ),
            )
        return MergedRequestUpdate(
            updated_request=HiringRequest(role="Civil Engineer", location="Dallas, TX"),
        )

    stub = StubChatModel(handler)
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("500_plus"),
        checkpointer=MemorySaver(),
    )
    printed: list[str] = []
    answers = iter(["Civil Engineer in Dallas"])

    result = run_session(
        graph,
        HiringRequest(role="Engineer", location="Texas"),
        thread_id="cli-test-thread",
        input_fn=lambda _: next(answers),
        output_fn=printed.append,
        verbose=True,
    )

    assert result["resolved_request"].role_family == "Civil Engineer"
    assert any("Clarification needed" in line for line in printed)
    assert any("[node]" in line for line in printed)
    assert any("[route]" in line for line in printed)


def test_invoke_structured_uses_fallback_on_malformed_output() -> None:
    def bad_handler(schema: type[BaseModel], messages: list[Any]) -> dict[str, Any]:
        return {"bad": "payload"}

    def good_handler(schema: type[BaseModel], messages: list[Any]) -> IntakeAssessment:
        return IntakeAssessment(
            is_clear=True,
            ambiguities=[],
            questions=[],
            resolved=ResolvedRequest(
                role_family="Data Analyst",
                title_variants=["Data Analyst"],
                country="us",
                where="Austin, TX",
                currency="USD",
            ),
        )

    out = invoke_structured(
        StubChatModel(bad_handler),
        IntakeAssessment,
        [("human", "Data Analyst in Austin, TX")],
        fallback_model=StubChatModel(good_handler),
        max_attempts=1,
    )
    assert out.is_clear is True
    assert out.resolved is not None and out.resolved.country == "us"


def test_create_chat_model_supports_anthropic_and_validates_key(tmp_path: Path) -> None:
    cfg = Settings(
        llm_provider="anthropic",
        model_fast="claude-haiku-test",
        model_strong="claude-sonnet-test",
        anthropic_api_key="test-anthropic-key",
        google_api_key=None,
        adzuna_app_id=None,
        adzuna_app_key=None,
        adzuna_default_country="us",
        cache_dir=tmp_path,
        output_dir=tmp_path,
    )
    fast = create_chat_model("fast", settings=cfg)
    strong = create_chat_model("strong", settings=cfg)
    assert isinstance(fast, ChatAnthropic)
    assert isinstance(strong, ChatAnthropic)
    assert fast.model == "claude-haiku-test"
    assert strong.model == "claude-sonnet-test"

    missing_key_cfg = Settings(
        llm_provider="anthropic",
        model_fast="claude-haiku-test",
        model_strong="claude-sonnet-test",
        anthropic_api_key=None,
        google_api_key=None,
        adzuna_app_id=None,
        adzuna_app_key=None,
        adzuna_default_country="us",
        cache_dir=tmp_path,
        output_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        create_chat_model("fast", settings=missing_key_cfg)
