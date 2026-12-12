"""Unit tests for state reducers and Pydantic domain schemas.

Purpose: Verifies `merge_postings` deduplication, LangGraph `add` reducers inside a
compiled `StateGraph`, and `Brief` contract validation.
Inputs: Synthetic `Posting`, `PostingFacts`, `ClarificationQA`, and `Brief` fixtures.
Outputs: Pass/fail assertions under pytest without external API calls.
Why it exists: Guarantees state merge behavior and schema invariants before building nodes.
"""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from scout.schemas import (
    Brief,
    ClarificationQA,
    HiringOutlook,
    HiringRequest,
    Insight,
    Posting,
    PostingFacts,
    Recommendation,
    RunNotes,
)
from scout.state import ScoutState, merge_postings


def _make_posting(
    pid: str,
    title: str = "Data Analyst",
    company: str | None = "Acme Corp",
    location: str | None = "Bangalore, India",
) -> Posting:
    return Posting(id=pid, title=title, company=company, location=location)


def test_merge_postings_handles_none_and_empty() -> None:
    p1 = _make_posting("1")
    assert merge_postings(None, None) == {}
    assert merge_postings({}, {"1": p1}) == {"1": p1}
    assert merge_postings({"1": p1}, None) == {"1": p1}


def test_merge_postings_dedupes_by_id_and_normalized_signature() -> None:
    p1 = _make_posting("101", "Senior Data Analyst", "Acme Corp.", "Bengaluru, KA")
    p_same_id = _make_posting("101", "Different Title", "Other Co", "Delhi")
    p_repost = _make_posting("202", "  senior   data-analyst ", "acme corp", "bengaluru ka")
    p_distinct_company = _make_posting("303", "Senior Data Analyst", "Beta Inc", "Bengaluru, KA")
    p_distinct_location = _make_posting("404", "Senior Data Analyst", "Acme Corp", "Mumbai")

    merged = merge_postings(
        {"101": p1},
        [p_same_id, p_repost, p_distinct_company, p_distinct_location],
    )

    assert list(merged.keys()) == ["101", "303", "404"]
    assert merged["101"].title == "Senior Data Analyst"


def test_merge_postings_keeps_anonymous_postings_without_company_or_location() -> None:
    p1 = _make_posting("1", "Software Engineer", company=None, location=None)
    p2 = _make_posting("2", "Software Engineer", company=None, location=None)

    merged = merge_postings({"1": p1}, {"2": p2})
    assert list(merged.keys()) == ["1", "2"]


def test_state_graph_accumulates_add_and_merge_reducers() -> None:
    def node_a(state: ScoutState) -> dict:
        return {
            "raw_postings": {"1": _make_posting("1", "Data Analyst", "Alpha", "Austin, TX")},
            "posting_facts": [PostingFacts(id="1", relevant=True, raw_skills=["SQL"])],
            "clarifications": [ClarificationQA(question="Which city?", answer="Austin")],
            "assumptions": ["Focused on Austin metro area."],
            "errors": ["Transient 429 retried."],
        }

    def node_b(state: ScoutState) -> dict:
        return {
            "raw_postings": {
                "2": _make_posting("2", "data analyst", "Alpha", "Austin TX"),  # duplicate
                "3": _make_posting("3", "BI Analyst", "Beta", "Austin, TX"),
            },
            "posting_facts": [PostingFacts(id="3", relevant=True, raw_skills=["Python"])],
            "assumptions": ["Reported salaries in USD."],
            "errors": [],
        }

    builder = StateGraph(ScoutState)
    builder.add_node("a", node_a)
    builder.add_node("b", node_b)
    builder.add_edge(START, "a")
    builder.add_edge("a", "b")
    builder.add_edge("b", END)
    graph = builder.compile(checkpointer=MemorySaver())

    result = graph.invoke(
        {"request": HiringRequest(role="Data Analyst", location="Austin, TX")},
        config={"configurable": {"thread_id": "test-reducers"}},
    )

    assert set(result["raw_postings"].keys()) == {"1", "3"}
    assert [f.id for f in result["posting_facts"]] == ["1", "3"]
    assert len(result["clarifications"]) == 1
    assert result["assumptions"] == [
        "Focused on Austin metro area.",
        "Reported salaries in USD.",
    ]
    assert result["errors"] == ["Transient 429 retried."]


def test_brief_validation_enforces_status_contracts() -> None:
    notes = RunNotes(postings_fetched=0, postings_relevant=0, postings_analysed=0)

    insufficient = Brief(
        status="insufficient_data",
        role="Underwater Basket Weaver",
        location="Antarctica",
        summary="No relevant postings were found after widening the search twice.",
        run_notes=notes,
    )
    assert insufficient.hiring_outlook is None

    with pytest.raises(ValidationError):
        Brief(
            status="insufficient_data",
            role="Underwater Basket Weaver",
            location="Antarctica",
            summary="No relevant postings were found.",
            hiring_outlook=HiringOutlook(label="Hard to fill", reason="Zero postings."),
            run_notes=notes,
        )

    ok_brief = Brief(
        status="ok",
        role="Data Analyst",
        location="Bangalore",
        summary="Strong demand across 45 postings in Bangalore.",
        insights=[
            Insight(
                metric_key="relevant_count",
                claim="45 relevant postings identified.",
                confidence="High",
                n_postings=45,
                evidence_ids=["1", "2"],
            )
        ],
        recommendations=Recommendation(
            suggested_job_title="Data Analyst",
            salary_band="INR 800,000 - 1,400,000",
            top_skills=["SQL", "Python"],
        ),
        hiring_outlook=HiringOutlook(
            label="Competitive",
            reason="45 postings across 28 distinct employers with 40% pay disclosure.",
        ),
        run_notes=RunNotes(postings_fetched=60, postings_relevant=45, postings_analysed=45),
    )
    assert ok_brief.status == "ok"
