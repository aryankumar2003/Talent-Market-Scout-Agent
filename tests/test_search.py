"""Tests for search planning, bounded tool fetching, relevance filter, and broadening.

Purpose: Exercises `plan_search`, `fetch`, `collect_dedupe`, `filter_relevance`,
and `broaden` against `FakeJobsClient` scenarios and stubbed LLMs.
Inputs: `FakeJobsClient` (`500_plus`, `niche`, `persistent_failure`) and stub LLMs.
Outputs: Offline pytest pass/fail assertions.
Why it exists: Verifies bounded search loops, ID validation, and the 2-step broaden
ladder before adding Phase 6 parallel extraction.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from scout.graph import build_graph
from scout.nodes.search import MAX_TOOL_CALLS_PER_ROUND, fetch_node, filter_relevance_node
from scout.schemas import (
    BatchExtractionOutput,
    BriefDraft,
    BroadenLocationProposal,
    BroadenTitlesProposal,
    HiringOutlook,
    HiringRequest,
    Insight,
    IntakeAssessment,
    Posting,
    PostingFacts,
    Recommendation,
    RelevanceBatchOutput,
    ResolvedRequest,
    SearchPlan,
    SearchPlanDraft,
    SkillClusterMap,
)
from scout.state import ScoutState
from tests.fake_jobs import FakeJobsClient


class SearchStubLLM:
    """Stub LLM supporting both `.with_structured_output()` and `.bind_tools()`."""

    def __init__(
        self,
        structured_handler: Callable[[type[BaseModel], list[Any]], Any] | None = None,
        tool_handler: Callable[[list[Any]], AIMessage] | None = None,
    ) -> None:
        self._structured_handler = structured_handler
        self._tool_handler = tool_handler
        self.tool_turns = 0

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
        assert self._structured_handler is not None
        handler = self._structured_handler
        return RunnableLambda(lambda msgs: handler(schema, msgs))

    def bind_tools(self, tools: list[Any]) -> RunnableLambda:
        def _invoke(messages: list[Any]) -> AIMessage:
            self.tool_turns += 1
            if self._tool_handler is not None:
                return self._tool_handler(messages)
            has_tool_msg = any(isinstance(m, ToolMessage) for m in messages)
            if not has_tool_msg:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"call-p1-{self.tool_turns}",
                            "name": "search_jobs",
                            "args": {"what": "Data Analyst", "page": 1, "max_days_old": 30},
                        }
                    ],
                )
            return AIMessage(content="Search complete.")

        return RunnableLambda(_invoke)


def _clear_resolved(where: str = "Austin, TX", country: str = "us") -> ResolvedRequest:
    return ResolvedRequest(
        role_family="Data Analyst",
        title_variants=["Data Analyst"],
        country=country,
        where=where,
        currency="USD" if country == "us" else "INR",
    )


def _make_structured_handler(
    *,
    where: str = "Austin, TX",
    country: str = "us",
) -> Callable[[type[BaseModel], list[Any]], BaseModel]:
    def _handler(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
        if schema is IntakeAssessment:
            return IntakeAssessment(
                is_clear=True,
                ambiguities=[],
                questions=[],
                resolved=_clear_resolved(where=where, country=country),
            )
        if schema is SearchPlanDraft:
            return SearchPlanDraft(
                title_variants=["Data Analyst", "BI Analyst"],
                max_days_old=30,
                target_postings=60,
            )
        if schema is RelevanceBatchOutput:
            # Parse candidate JSON array from prompt so IDs match real postings.
            text = str(messages[-1].content)
            marker = "Candidate postings:\n"
            rows = json.loads(text.split(marker, maxsplit=1)[1])
            return RelevanceBatchOutput(relevant_ids=[r["id"] for r in rows])
        if schema is BroadenTitlesProposal:
            return BroadenTitlesProposal(
                extra_title_variants=["Business Intelligence Analyst", "Reporting Analyst"]
            )
        if schema is BroadenLocationProposal:
            return BroadenLocationProposal(wider_where="Texas", rationale="City -> State")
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
                        remote_flag="remote",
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
                summary=f"{st['relevant_count']} relevant postings analysed.",
                insights=[
                    Insight(
                        metric_key="demand_volume",
                        claim=f"{st['relevant_count']} relevant postings found.",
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
                    label="Hard to fill" if st["relevant_count"] < 10 else "Competitive",
                    reason=(
                        f"Thin evidence with {st['relevant_count']} postings and "
                        f"{st['distinct_employers']} employers."
                    ),
                ),
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    return _handler


def test_enough_postings_goes_straight_without_broadening() -> None:
    stub = SearchStubLLM(structured_handler=_make_structured_handler())
    fake_client = FakeJobsClient("500_plus")
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=fake_client,
        checkpointer=MemorySaver(),
    )

    result = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Austin, TX")},
        config={"configurable": {"thread_id": "search-enough"}},
    )

    assert result["retry_count"] == 0
    assert len(result["raw_postings"]) == 50
    assert len(result["relevant_ids"]) == 50
    assert result.get("assumptions", []) == []


def test_niche_postings_trigger_at_most_two_broadenings_and_record_assumptions() -> None:
    stub = SearchStubLLM(structured_handler=_make_structured_handler())
    fake_client = FakeJobsClient("niche", niche_count=3)
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=fake_client,
        checkpointer=MemorySaver(),
    )

    result = graph.invoke(
        {
            "request": HiringRequest(
                role="Quantitative Archeologist",
                location="Austin, TX",
                seniority="senior",
            )
        },
        config={"configurable": {"thread_id": "search-niche"}},
    )

    assert result["retry_count"] == 2
    assert len(result["relevant_ids"]) == 3
    assumptions = result["assumptions"]
    assert len(assumptions) == 2
    assert "Broaden retry 1" in assumptions[0]
    assert "Broaden retry 2" in assumptions[1]
    assert "Texas" in assumptions[1]
    assert result["search_plan"].seniority is None
    assert result["search_plan"].where == "Texas"


def test_persistent_api_failure_records_errors_without_crashing() -> None:
    stub = SearchStubLLM(structured_handler=_make_structured_handler())
    fake_client = FakeJobsClient("persistent_failure")
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=fake_client,
        checkpointer=MemorySaver(),
    )

    result = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Austin, TX")},
        config={"configurable": {"thread_id": "search-fail"}},
    )

    assert result["retry_count"] == 2
    assert result.get("raw_postings", {}) == {}
    assert result["relevant_ids"] == []
    # One error per fetch round (initial + 2 broaden retries = 3), never duplicated.
    assert len(result["errors"]) == 3


def test_fetch_node_enforces_eight_tool_call_cap() -> None:
    counter = 0

    def always_call_tool(messages: list[Any]) -> AIMessage:
        nonlocal counter
        counter += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"cap-{counter}",
                    "name": "search_jobs",
                    "args": {"what": "Data Analyst", "page": counter},
                }
            ],
        )

    fake_client = FakeJobsClient("500_plus")
    stub = SearchStubLLM(tool_handler=always_call_tool)
    state: ScoutState = {
        "search_plan": SearchPlan(
            title_variants=["Data Analyst"],
            country="us",
            where="Austin, TX",
            max_days_old=30,
            target_postings=500,
        ),
        "raw_postings": {},
        "retry_count": 0,
    }

    out = fetch_node(state, llm=stub, jobs_client=fake_client)
    assert len(fake_client.calls) == MAX_TOOL_CALLS_PER_ROUND
    assert any("tool_calls=8" in entry for entry in out["trace"])


def test_filter_relevance_drops_hallucinated_ids() -> None:
    def hallucinating_filter(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
        return RelevanceBatchOutput(relevant_ids=["real-1", "invented-999"])

    state: ScoutState = {
        "request": HiringRequest(role="Data Analyst", location="Austin, TX"),
        "resolved_request": _clear_resolved(),
        "raw_postings": {
            "real-1": Posting(id="real-1", title="Data Analyst"),
            "real-2": Posting(id="real-2", title="Chef"),
        },
    }

    out = filter_relevance_node(state, llm=SearchStubLLM(structured_handler=hallucinating_filter))
    assert out["relevant_ids"] == ["real-1"]
