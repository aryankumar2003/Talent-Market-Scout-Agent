"""Tests for parallel Send extraction, ID re-queue, skill clustering, and Stats aggregation.

Purpose: Verifies `extract_batch_node` ID validation and re-queuing, `aggregate_node`
skill clustering and deterministic `Stats` computation, and the >200 postings `Send`
fan-out/fan-in pipeline.
Inputs: Synthetic postings, `FakeJobsClient("500_plus")`, and stub LLMs.
Outputs: Offline pytest pass/fail assertions.
Why it exists: Proves parallel batch extraction and deterministic aggregation scale
past 200 postings without dropping IDs or corrupting counts.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from scout.graph import build_graph
from scout.nodes.analysis import aggregate_node, extract_batch_node
from scout.schemas import (
    BatchExtractionOutput,
    BriefDraft,
    HiringOutlook,
    HiringRequest,
    Insight,
    IntakeAssessment,
    Posting,
    PostingFacts,
    Recommendation,
    RelevanceBatchOutput,
    ResolvedRequest,
    SearchPlanDraft,
    SkillClusterEntry,
    SkillClusterMap,
)
from scout.state import ScoutState
from tests.fake_jobs import FakeJobsClient


class AnalysisStubLLM:
    """Stub LLM supporting structured outputs and multi-page tool calls."""

    def __init__(
        self,
        structured_handler: Callable[[type[BaseModel], list[Any]], Any],
        *,
        pages_to_fetch: int = 1,
    ) -> None:
        self._structured_handler = structured_handler
        self._pages_to_fetch = pages_to_fetch

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
        return RunnableLambda(lambda msgs: self._structured_handler(schema, msgs))

    def bind_tools(self, tools: list[Any]) -> RunnableLambda:
        def _invoke(messages: list[Any]) -> AIMessage:
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            next_page = len(tool_msgs) + 1
            if next_page <= self._pages_to_fetch:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"fetch-page-{next_page}",
                            "name": "search_jobs",
                            "args": {
                                "what": "Data Analyst",
                                "page": next_page,
                                "max_days_old": 30,
                            },
                        }
                    ],
                )
            return AIMessage(content="Fetched all requested pages.")

        return RunnableLambda(_invoke)


def test_extract_batch_validates_ids_and_requeues_missing() -> None:
    calls = 0

    def handler(schema: type[BaseModel], messages: list[Any]) -> BatchExtractionOutput:
        nonlocal calls
        calls += 1
        assert schema is BatchExtractionOutput
        if calls == 1:
            # Omits p2 and hallucinates ghost-99.
            return BatchExtractionOutput(
                items=[
                    PostingFacts(id="p1", relevant=True, raw_skills=["SQL"]),
                    PostingFacts(id="ghost-99", relevant=True, raw_skills=["Fake"]),
                ]
            )
        # Re-queue pass receives only missing [p2] and returns it cleanly.
        text = str(messages[-1].content)
        rows = json.loads(text.split("Postings:\n", maxsplit=1)[1])
        assert [r["id"] for r in rows] == ["p2"]
        return BatchExtractionOutput(
            items=[PostingFacts(id="p2", relevant=True, raw_skills=["Python"])]
        )

    out = extract_batch_node(
        {
            "batch_index": 0,
            "postings": [
                Posting(id="p1", title="Data Analyst"),
                Posting(id="p2", title="Senior Data Analyst"),
            ],
            "role_family": "Data Analyst",
        },
        llm=AnalysisStubLLM(handler),
    )

    assert calls == 2
    assert [f.id for f in out["posting_facts"]] == ["p1", "p2"]
    assert out["errors"] == []
    assert any("requeued=1" in entry for entry in out["trace"])


def test_extract_batch_adds_fallback_if_still_missing_after_requeue() -> None:
    def always_empty(schema: type[BaseModel], messages: list[Any]) -> BatchExtractionOutput:
        return BatchExtractionOutput(items=[])

    out = extract_batch_node(
        {
            "batch_index": 1,
            "postings": [Posting(id="p1", title="Data Analyst")],
            "role_family": "Data Analyst",
        },
        llm=AnalysisStubLLM(always_empty),
    )

    assert [f.id for f in out["posting_facts"]] == ["p1"]
    assert len(out["errors"]) == 1
    assert "remained unextracted" in out["errors"][0]


def test_aggregate_node_clusters_skills_and_computes_stats() -> None:
    ref_time = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    cluster_calls = 0

    def handler(schema: type[BaseModel], messages: list[Any]) -> SkillClusterMap:
        nonlocal cluster_calls
        cluster_calls += 1
        assert schema is SkillClusterMap
        # Verify the single clustering call receives normalized candidate skills.
        assert "pg" in str(messages[-1].content)
        return SkillClusterMap(
            clusters=[SkillClusterEntry(raw="pg", canonical="postgresql")]
        )

    postings = {
        "1": Posting(
            id="1",
            title="Data Analyst",
            company="Alpha",
            created=ref_time - timedelta(days=3),
            salary_min=90_000,
            salary_max=110_000,
        ),
        "2": Posting(
            id="2",
            title="Data Analyst",
            company="Beta",
            created=ref_time - timedelta(days=10),
            salary_min=45,  # hourly -> excluded
            salary_max=55,
        ),
        "3": Posting(
            id="3",
            title="Business Operations Manager",
            company="Gamma",
            created=ref_time - timedelta(days=2),
            salary_min=200_000,
            salary_max=220_000,
        ),
    }

    state: ScoutState = {
        "request": HiringRequest(role="Data Analyst", location="Austin, TX"),
        "resolved_request": ResolvedRequest(
            role_family="Data Analyst",
            title_variants=["Data Analyst"],
            country="us",
            where="Austin, TX",
            currency="USD",
        ),
        "raw_postings": postings,
        "relevant_ids": ["1", "2", "3"],
        "posting_facts": [
            PostingFacts(
                id="1",
                relevant=True,
                raw_skills=["Postgres", "SQL"],
                seniority="senior",
                remote_flag="remote",
            ),
            PostingFacts(
                id="2",
                relevant=True,
                raw_skills=["pg", "SQL", "sql"],
                seniority="mid",
                remote_flag="onsite",
            ),
            # Marked irrelevant after reading description -> excluded from stats!
            PostingFacts(
                id="3",
                relevant=False,
                raw_skills=["Management"],
                seniority="lead",
                remote_flag="onsite",
            ),
        ],
    }

    out = aggregate_node(state, llm=AnalysisStubLLM(handler), reference_time=ref_time)
    stats = out["stats"]

    assert cluster_calls == 1
    assert out["canonical_skills_map"] == {"pg": "postgresql"}
    assert stats.total_fetched == 3
    assert stats.relevant_count == 2
    assert stats.distinct_employers == 2
    assert stats.disclosed_count == 1
    assert stats.excluded_non_annual_count == 1
    assert stats.salary_median == 100_000.0
    assert stats.median_posting_age_days == 6.5
    assert stats.recency_counts == {"last_7_days": 1, "last_14_days": 2, "last_30_days": 2}
    assert stats.senior_share == 0.5
    assert stats.remote_share == 0.5
    skills_map = {s.name: s.count for s in stats.top_skills}
    assert skills_map == {"postgresql": 2, "sql": 2}
    assert stats.metric_evidence["compensation"] == ["1"]
    assert any("Excluded 1 non-annual" in a for a in out["assumptions"])


def test_over_200_postings_fan_out_and_aggregate_end_to_end() -> None:
    batch_sizes_seen: list[int] = []
    cluster_calls = 0

    def handler(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
        nonlocal cluster_calls
        if schema is IntakeAssessment:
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
        if schema is SearchPlanDraft:
            return SearchPlanDraft(
                title_variants=["Data Analyst"],
                max_days_old=30,
                target_postings=250,
            )
        if schema is RelevanceBatchOutput:
            text = str(messages[-1].content)
            rows = json.loads(text.split("Candidate postings:\n", maxsplit=1)[1])
            return RelevanceBatchOutput(relevant_ids=[r["id"] for r in rows])
        if schema is BatchExtractionOutput:
            text = str(messages[-1].content)
            rows = json.loads(text.split("Postings:\n", maxsplit=1)[1])
            batch_sizes_seen.append(len(rows))
            return BatchExtractionOutput(
                items=[
                    PostingFacts(
                        id=r["id"],
                        relevant=True,
                        raw_skills=["SQL", "Python", "Postgres"],
                        seniority="senior" if int(r["id"].split("-")[-1]) % 4 == 0 else "mid",
                        remote_flag="remote" if int(r["id"].split("-")[-1]) % 3 == 0 else "onsite",
                    )
                    for r in rows
                ]
            )
        if schema is SkillClusterMap:
            cluster_calls += 1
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
                    salary_band=f"{st['currency']} {round(st['salary_median']):,}",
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
        raise AssertionError(f"Unexpected schema: {schema}")

    stub = AnalysisStubLLM(handler, pages_to_fetch=5)
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("500_plus"),
        checkpointer=MemorySaver(),
    )

    result = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Austin, TX")},
        config={"configurable": {"thread_id": "over-200"}},
    )

    stats = result["stats"]
    assert stats.total_fetched == 250
    assert stats.relevant_count == 250
    assert stats.analysed_count == 250
    # 250 postings split into 40-item Send batches -> 6 batches of 40 + 1 batch of 10.
    assert sorted(batch_sizes_seen) == [10, 40, 40, 40, 40, 40, 40]
    assert cluster_calls == 1
    assert stats.demand_confidence == "High"
    assert stats.salary_confidence == "High"
    assert stats.skills_confidence == "High"
    assert stats.top_skills[0].name in {"postgresql", "python", "sql"}
    assert stats.top_skills[0].count == 250
