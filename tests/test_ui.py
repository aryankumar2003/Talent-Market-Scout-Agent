"""Offline tests for the non-blocking `step_graph` runner and Streamlit UI.

Purpose: Verifies `step_graph` start -> interrupt -> `Command(resume=...)` transitions
and exercises `src/scout/app.py` through Streamlit's `AppTest` harness with stubbed
LLMs and `FakeJobsClient`.
Inputs: `FakeJobsClient`, `EdgeCaseStubLLM`, and `streamlit.testing.v1.AppTest`.
Outputs: Offline pytest pass/fail assertions without live API calls.
Why it exists: Confirms `MemorySaver` checkpoints survive Streamlit reruns and the
clarification form resumes on the same `thread_id`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel
from streamlit.testing.v1 import AppTest

import scout.graph as scout_graph
from scout.cli import step_graph
from scout.graph import build_graph
from scout.schemas import (
    HiringRequest,
    IntakeAssessment,
    MergedRequestUpdate,
    ResolvedRequest,
)
from tests.fake_jobs import FakeJobsClient
from tests.test_edge_cases import EdgeCaseStubLLM


class TwoStageAmbiguousLLM(EdgeCaseStubLLM):
    """Stub LLM that asks 1 question on first assessment, then resolves clearly."""

    def __init__(self) -> None:
        super().__init__()
        self.assess_calls = 0

    def with_structured_output(self, schema: type[BaseModel]) -> Any:
        parent = super().with_structured_output(schema)
        if schema is not IntakeAssessment and schema is not MergedRequestUpdate:
            return parent

        from langchain_core.runnables import RunnableLambda

        def _invoke(messages: list[Any]) -> BaseModel:
            if schema is IntakeAssessment:
                self.assess_calls += 1
                if self.assess_calls == 1:
                    return IntakeAssessment(
                        is_clear=False,
                        ambiguities=["Role 'Engineer' is broad."],
                        questions=["Which engineering specialization?"],
                        resolved=None,
                    )
                return IntakeAssessment(
                    is_clear=True,
                    ambiguities=[],
                    questions=[],
                    resolved=ResolvedRequest(
                        role_family="Software Engineer",
                        title_variants=["Software Engineer"],
                        country="us",
                        where="Austin, TX",
                        currency="USD",
                    ),
                )
            return MergedRequestUpdate(
                updated_request=HiringRequest(role="Software Engineer", location="Austin, TX")
            )

        return RunnableLambda(_invoke)


def test_step_graph_pauses_and_resumes_non_blocking() -> None:
    stub = TwoStageAmbiguousLLM()
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("500_plus"),
        checkpointer=MemorySaver(),
    )
    tid = "ui-step-thread"
    events_log: list[str] = []

    final_state, pending, events1 = step_graph(
        graph,
        {"request": HiringRequest(role="Engineer", location="Texas")},
        thread_id=tid,
        on_event=events_log.append,
    )
    assert final_state is None
    assert pending is not None
    assert "interrupt:ask_user" in events1

    resumed_state, pending2, events2 = step_graph(
        graph,
        Command(resume=["Software Engineer"]),
        thread_id=tid,
        on_event=events_log.append,
    )
    assert pending2 is None
    assert resumed_state is not None
    assert resumed_state["brief"].status == "ok"
    assert resumed_state["clarifications"][0].answer == "Software Engineer"
    assert any("node:render" in e for e in events2)


APP_PATH = Path(__file__).resolve().parent.parent / "src" / "scout" / "app.py"


def test_streamlit_app_clear_request_renders_brief(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = EdgeCaseStubLLM()
    cached = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("500_plus"),
        checkpointer=MemorySaver(),
    )
    st.cache_resource.clear()
    monkeypatch.setattr(scout_graph, "build_graph", lambda **kwargs: cached)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Sidebar request form: set form inputs and submit in one run.
    at.sidebar.text_input[0].input("Data Analyst")
    at.sidebar.text_input[1].input("Austin, TX")
    at.sidebar.button[0].click().run()

    assert not at.exception
    assert at.session_state["pending_interrupt"] is None
    result = at.session_state["result"]
    assert result is not None
    assert result["brief"].status == "ok"
    assert any("Summary" in sub.value for sub in at.subheader)


def test_streamlit_app_ambiguous_request_pauses_and_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = TwoStageAmbiguousLLM()
    cached = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("500_plus"),
        checkpointer=MemorySaver(),
    )
    st.cache_resource.clear()
    monkeypatch.setattr(scout_graph, "build_graph", lambda **kwargs: cached)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    at.sidebar.text_input[0].input("Engineer")
    at.sidebar.text_input[1].input("Texas")
    at.sidebar.button[0].click().run()

    assert not at.exception
    assert at.session_state["pending_interrupt"] is not None
    assert any("Clarification needed" in info.value for info in at.info)

    # Answer the clarification form and submit on the same thread_id.
    main_clarify_inputs = [
        ti for ti in at.text_input if ti.key and ti.key.startswith("clarify_q_")
    ]
    assert len(main_clarify_inputs) == 1
    main_clarify_inputs[0].input("Software Engineer")
    submit_btns = [b for b in at.button if b.label == "Submit Answers"]
    assert len(submit_btns) == 1
    submit_btns[0].click().run()

    assert not at.exception
    assert at.session_state["pending_interrupt"] is None
    result = at.session_state["result"]
    assert result is not None
    assert result["brief"].status == "ok"
    assert result["clarifications"][0].answer == "Software Engineer"
