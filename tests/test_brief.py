"""Tests for brief generation, numeric grounding verification, and rendering.

Purpose: Verifies `write_brief_node`, `verify_brief_node` (catching invented numbers,
retry with feedback, and deterministic template repair), `insufficient_data` and
thin-evidence handling, and JSON/Markdown rendering.
Inputs: Synthetic `Stats`, `ScoutState`, and stub LLMs.
Outputs: Offline pytest pass/fail assertions.
Why it exists: Proves no fabricated numbers or unverified outlook labels reach the
final brief output.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from scout.nodes.brief import (
    SUPPLY_NOT_MEASURED_NOTE,
    render_brief_json,
    render_brief_markdown,
    render_node,
    verify_brief_node,
    write_brief_node,
)
from scout.schemas import (
    Brief,
    BriefDraft,
    ClarificationQA,
    EmployerCount,
    HiringOutlook,
    HiringRequest,
    Insight,
    Recommendation,
    ResolvedRequest,
    RunNotes,
    SearchPlan,
    SkillCount,
    Stats,
)
from scout.state import ScoutState


class BriefStubLLM:
    """Minimal stub supporting `.with_structured_output(BriefDraft)`."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
        return RunnableLambda(lambda msgs: self._handler(schema, msgs))


def _sample_stats(*, relevant_count: int = 40) -> Stats:
    if relevant_count == 0:
        return Stats(
            total_fetched=10,
            relevant_count=0,
            analysed_count=0,
            currency="USD",
        )
    disclosed = min(relevant_count, 20) if relevant_count >= 10 else relevant_count
    conf = "High" if relevant_count >= 30 else ("Medium" if relevant_count >= 10 else "Low")
    sal_conf = "Medium" if disclosed >= 10 else "Low"
    return Stats(
        total_fetched=relevant_count + 5,
        relevant_count=relevant_count,
        analysed_count=relevant_count,
        distinct_employers=max(1, relevant_count // 2),
        top_employers=[EmployerCount(name="Acme", count=4)],
        top_5_employer_share=0.5,
        median_posting_age_days=8.0,
        recency_counts={"last_7_days": 5, "last_14_days": 10, "last_30_days": relevant_count},
        demand_confidence=conf,
        currency="USD",
        disclosed_count=disclosed,
        predicted_only_count=2,
        excluded_non_annual_count=1,
        disclosure_share=round(disclosed / relevant_count, 4),
        salary_p25=90_000.0,
        salary_median=105_000.0,
        salary_p75=120_000.0,
        salary_iqr_over_median=0.2857,
        salary_confidence=sal_conf,
        top_skills=[SkillCount(name="sql", count=relevant_count, share=1.0)],
        skills_confidence=conf,
        senior_share=0.25,
        remote_share=0.5,
        metric_n={
            "demand_volume": relevant_count,
            "compensation": disclosed,
            "top_skills": relevant_count,
        },
        metric_confidence={
            "demand_volume": conf,
            "compensation": sal_conf,
            "top_skills": conf,
        },
        metric_evidence={
            "demand_volume": ["id-1", "id-2"],
            "compensation": ["id-1"],
            "top_skills": ["id-1", "id-2"],
        },
    )


def _base_state(stats: Stats) -> ScoutState:
    return {
        "request": HiringRequest(role="Data Analyst", location="Austin, TX"),
        "resolved_request": ResolvedRequest(
            role_family="Data Analyst",
            title_variants=["Data Analyst"],
            country="us",
            where="Austin, TX",
            currency="USD",
        ),
        "search_plan": SearchPlan(
            title_variants=["Data Analyst"],
            country="us",
            where="Austin, TX",
            max_days_old=30,
            target_postings=60,
        ),
        "clarifications": [
            ClarificationQA(question="Which Texas city?", answer="Austin, TX")
        ],
        "retry_count": 0,
        "brief_verify_attempts": 0,
        "assumptions": [],
        "errors": [],
        "stats": stats,
    }


def test_verify_brief_catches_invented_number_and_retries_once() -> None:
    stats = _sample_stats(relevant_count=40)
    state = _base_state(stats)
    bad_brief = Brief(
        status="ok",
        role="Data Analyst",
        location="Austin, TX",
        # 999 is completely invented and not in Stats.
        summary="There are 999 Data Analyst openings in Austin paying $105,000.",
        insights=[
            Insight(
                metric_key="demand_volume",
                claim="40 relevant postings across 20 employers.",
                confidence="High",
                n_postings=40,
                evidence_ids=["id-1"],
            )
        ],
        recommendations=Recommendation(
            suggested_job_title="Data Analyst",
            salary_band="USD 90,000 - 120,000",
            top_skills=["sql"],
        ),
        hiring_outlook=HiringOutlook(
            label="Competitive",
            reason="40 postings across 20 employers with 50% pay disclosure.",
        ),
        run_notes=RunNotes(
            postings_fetched=45,
            postings_relevant=40,
            postings_analysed=40,
            assumptions=[SUPPLY_NOT_MEASURED_NOTE],
        ),
    )

    state["brief"] = bad_brief
    first_check = verify_brief_node(state)
    assert first_check["brief_verify_attempts"] == 1
    assert "999" in (first_check["brief_verify_feedback"] or "")

    # Simulate retry still failing -> verify_brief repairs only failing field (`summary`).
    state["brief_verify_attempts"] = first_check["brief_verify_attempts"]
    state["brief_verify_feedback"] = first_check["brief_verify_feedback"]
    second_check = verify_brief_node(state)
    assert second_check["brief_verify_feedback"] is None
    repaired_brief: Brief = second_check["brief"]
    assert "999" not in repaired_brief.summary
    assert "40" in repaired_brief.summary
    assert any(
        "deterministic facts-sheet templates" in a
        for a in repaired_brief.run_notes.assumptions
    )


def test_verify_brief_allows_formatted_grounded_numbers() -> None:
    stats = _sample_stats(relevant_count=40)
    state = _base_state(stats)
    state["brief"] = Brief(
        status="ok",
        role="Data Analyst",
        location="Austin, TX",
        summary=(
            "Across 40 relevant postings in the last 30 days, median annual pay is "
            "$105k (50% disclosed across top 5 employers)."
        ),
        insights=[
            Insight(
                metric_key="compensation",
                claim="Middle 50% pay spans $90,000 to $120,000 (median $105,000).",
                confidence="Medium",
                n_postings=20,
                evidence_ids=["id-1"],
            )
        ],
        recommendations=Recommendation(
            suggested_job_title="Data Analyst",
            salary_band="USD 90,000 - 120,000",
            top_skills=["sql"],
        ),
        hiring_outlook=HiringOutlook(
            label="Competitive",
            reason="40 postings across 20 employers with 25% senior mix and 50% pay disclosure.",
        ),
        run_notes=RunNotes(postings_fetched=45, postings_relevant=40, postings_analysed=40),
    )

    check = verify_brief_node(state)
    assert check["brief_verify_feedback"] is None
    assert "node:verify_brief:passed" in check["trace"]


def test_insufficient_data_sets_status_and_omits_outlook() -> None:
    stats = _sample_stats(relevant_count=0)
    state = _base_state(stats)
    state["errors"] = ["Adzuna transient HTTP 503."]

    def should_not_be_called(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
        raise AssertionError("LLM should not run when relevant_count == 0")

    out = write_brief_node(state, llm=BriefStubLLM(should_not_be_called))
    brief: Brief = out["brief"]

    assert brief.status == "insufficient_data"
    assert brief.hiring_outlook is None
    assert brief.recommendations is None
    assert SUPPLY_NOT_MEASURED_NOTE in brief.run_notes.assumptions
    assert "Adzuna transient HTTP 503." in brief.run_notes.errors

    rendered = render_node({**state, "brief": brief})
    assert "insufficient_data" in rendered["brief_markdown"]
    assert json.loads(rendered["brief_json"])["hiring_outlook"] is None


def test_low_volume_brief_and_markdown_json_rendering() -> None:
    stats = _sample_stats(relevant_count=4)
    state = _base_state(stats)

    def handler(schema: type[BaseModel], messages: list[Any]) -> BriefDraft:
        return BriefDraft(
            summary="Only 4 relevant Data Analyst postings were found in Austin, TX.",
            insights=[
                Insight(
                    metric_key="demand_volume",
                    claim="4 relevant postings found across 2 employers.",
                    confidence="Low",
                    n_postings=4,
                    evidence_ids=["id-1", "id-2"],
                )
            ],
            recommendations=Recommendation(
                suggested_job_title="Data Analyst",
                salary_band="USD 90,000 - 120,000",
                top_skills=["sql"],
            ),
            hiring_outlook=HiringOutlook(
                label="Hard to fill",
                reason="Thin evidence with 4 relevant postings and 2 employers.",
            ),
        )

    out = write_brief_node(state, llm=BriefStubLLM(handler))
    brief: Brief = out["brief"]
    check = verify_brief_node({**state, "brief": brief})
    assert check["brief_verify_feedback"] is None

    md = render_brief_markdown(brief)
    js = json.loads(render_brief_json(brief))
    headings = (
        "## Summary",
        "## Insights",
        "## Recommendations",
        "## Hiring Outlook",
        "## Run Notes",
    )
    for heading in headings:
        assert heading in md
    assert "Which Texas city?" in md
    assert js["status"] == "ok"
    assert js["run_notes"]["postings_relevant"] == 4


def test_write_brief_falls_back_to_template_when_llm_fails() -> None:
    stats = _sample_stats(relevant_count=15)
    state = _base_state(stats)

    def failing_handler(schema: type[BaseModel], messages: list[Any]) -> BriefDraft:
        raise ValueError("Malformed output")

    out = write_brief_node(state, llm=BriefStubLLM(failing_handler))
    brief: Brief = out["brief"]
    assert brief.status == "ok"
    assert brief.hiring_outlook is not None
    assert any("deterministic template fallback" in e for e in brief.run_notes.errors)
