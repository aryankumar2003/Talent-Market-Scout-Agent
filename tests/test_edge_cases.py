"""End-to-end edge-case matrix tests for the Talent Market Scout Agent.

Purpose: Exercises every Step 6 edge case end to end through the compiled `StateGraph`
and CLI `run_session` using `FakeJobsClient` and stubbed LLMs, plus `trace.md` and
`--verbose` output verification.
Inputs: `FakeJobsClient` scenarios, synthetic predicted-salary client, and stub LLMs.
Outputs: Offline pytest pass/fail assertions.
Why it exists: Confirms no edge case crashes the pipeline or emits ungrounded briefs.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from scout.cli import main as cli_main
from scout.cli import run_session
from scout.graph import build_graph
from scout.nodes.brief import verify_brief_node
from scout.schemas import (
    BatchExtractionOutput,
    Brief,
    BriefDraft,
    BroadenLocationProposal,
    BroadenTitlesProposal,
    HiringOutlook,
    HiringRequest,
    Insight,
    IntakeAssessment,
    MergedRequestUpdate,
    Posting,
    PostingFacts,
    Recommendation,
    RelevanceBatchOutput,
    ResolvedRequest,
    RunNotes,
    SearchPlanDraft,
    SkillClusterMap,
    Stats,
)
from scout.tools.adzuna import RESULTS_PER_PAGE, JobsSearchResult
from tests.fake_jobs import FakeJobsClient


class EdgeCaseStubLLM:
    """Configurable stub LLM for end-to-end edge-case matrix runs."""

    def __init__(
        self,
        *,
        always_unclear: bool = False,
        pages_to_fetch: int = 1,
        fail_relevance: bool = False,
        fail_extract: bool = False,
    ) -> None:
        self.always_unclear = always_unclear
        self.pages_to_fetch = pages_to_fetch
        self.fail_relevance = fail_relevance
        self.fail_extract = fail_extract
        self._tool_call_seq = 0

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
        def _invoke(messages: list[Any]) -> BaseModel:
            if schema is IntakeAssessment:
                if self.always_unclear:
                    return IntakeAssessment(
                        is_clear=False,
                        ambiguities=["Role and city remain broad."],
                        questions=["Which specialization?", "Which city?"],
                        resolved=None,
                    )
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
            if schema is MergedRequestUpdate:
                return MergedRequestUpdate(
                    updated_request=HiringRequest(role="Engineer", location="Texas"),
                    assumptions=["User provided broad clarification answers."],
                )
            if schema is SearchPlanDraft:
                return SearchPlanDraft(
                    title_variants=["Data Analyst"],
                    max_days_old=30,
                    target_postings=60,
                )
            if schema is RelevanceBatchOutput:
                if self.fail_relevance:
                    raise ValueError("Simulated relevance LLM outage")
                text = str(messages[-1].content)
                rows = json.loads(text.split("Candidate postings:\n", 1)[1])
                return RelevanceBatchOutput(relevant_ids=[r["id"] for r in rows])
            if schema is BroadenTitlesProposal:
                return BroadenTitlesProposal(extra_title_variants=["BI Analyst"])
            if schema is BroadenLocationProposal:
                return BroadenLocationProposal(wider_where="Texas")
            if schema is BatchExtractionOutput:
                if self.fail_extract:
                    raise ValueError("Simulated extraction LLM outage")
                text = str(messages[-1].content)
                rows = json.loads(text.split("Postings:\n", 1)[1])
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
                rel = st["relevant_count"]
                return BriefDraft(
                    summary=f"{rel} relevant postings analysed in {sheet['location']}.",
                    insights=[
                        Insight(
                            metric_key="demand_volume",
                            claim=(
                                f"{rel} relevant postings across "
                                f"{st['distinct_employers']} employers."
                            ),
                            confidence=st["metric_confidence"]["demand_volume"],
                            n_postings=st["metric_n"]["demand_volume"],
                            evidence_ids=st["metric_evidence"]["demand_volume"][:3],
                        )
                    ],
                    recommendations=Recommendation(
                        suggested_job_title=sheet["role"],
                        salary_band=(
                            f"{st['currency']} {round(st['salary_median']):,}"
                            if st.get("salary_median")
                            else f"Not disclosed in sampled {st['currency']} postings"
                        ),
                        top_skills=[s["name"] for s in st["top_skills"][:3]],
                    ),
                    hiring_outlook=HiringOutlook(
                        label="Hard to fill" if rel < 10 else "Competitive",
                        reason=(
                            f"Thin evidence with {rel} postings and "
                            f"{st['distinct_employers']} employers."
                            if rel < 10
                            else f"{rel} postings across {st['distinct_employers']} employers."
                        ),
                    ),
                )
            raise AssertionError(f"Unexpected schema: {schema}")

        return RunnableLambda(_invoke)

    def bind_tools(self, tools: list[Any]) -> RunnableLambda:
        def _invoke(messages: list[Any]) -> AIMessage:
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            next_page = len(tool_msgs) + 1
            if next_page <= self.pages_to_fetch:
                self._tool_call_seq += 1
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"edge-call-{self._tool_call_seq}",
                            "name": "search_jobs",
                            "args": {
                                "what": "Data Analyst",
                                "page": next_page,
                                "max_days_old": 30,
                            },
                        }
                    ],
                )
            return AIMessage(content="Finished fetching.")

        return RunnableLambda(_invoke)


class PredictedOnlyJobsClient:
    """Fake client returning postings with only predicted salaries (`salary_is_predicted=True`)."""

    def search(
        self,
        *,
        country: str,
        what: str,
        where: str | None = None,
        page: int = 1,
        max_days_old: int | None = None,
        results_per_page: int = RESULTS_PER_PAGE,
    ) -> JobsSearchResult:
        if page > 1:
            return JobsSearchResult(total_available=35, postings=[])
        postings = [
            Posting(
                id=f"pred-{i}",
                title=f"{what} {i}",
                company=f"Company {i % 6}",
                location=where or "Austin, TX",
                description="SQL and Python required.",
                created=datetime(2026, 12, 5, tzinfo=UTC),
                salary_min=95_000,
                salary_max=115_000,
                salary_is_predicted=True,
                currency="USD",
            )
            for i in range(35)
        ]
        return JobsSearchResult(total_available=35, postings=postings)


def _run_e2e(
    jobs_client: Any,
    *,
    llm: EdgeCaseStubLLM | None = None,
    request: HiringRequest | None = None,
    answers: list[str] | None = None,
    output_dir: Path | None = None,
    verbose: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    stub = llm or EdgeCaseStubLLM()
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=jobs_client,
        checkpointer=MemorySaver(),
    )
    printed: list[str] = []
    answer_iter = iter(answers or [])
    result = run_session(
        graph,
        request or HiringRequest(role="Data Analyst", location="Austin, TX"),
        thread_id="edge-case-thread",
        input_fn=lambda _: next(answer_iter, ""),
        output_fn=printed.append,
        verbose=verbose,
        output_dir=output_dir,
    )
    return result, printed


def test_edge_case_over_200_postings_end_to_end() -> None:
    result, _ = _run_e2e(
        FakeJobsClient("500_plus"),
        llm=EdgeCaseStubLLM(pages_to_fetch=5),
    )
    brief: Brief = result["brief"]
    assert brief.status == "ok"
    assert brief.run_notes.postings_analysed == 250
    assert result["stats"].demand_confidence == "High"


def test_edge_case_niche_and_zero_postings() -> None:
    niche_res, _ = _run_e2e(FakeJobsClient("niche", niche_count=3))
    niche_brief: Brief = niche_res["brief"]
    assert niche_brief.status == "ok"
    assert niche_brief.run_notes.broaden_retries == 2
    assert all(ins.confidence == "Low" for ins in niche_brief.insights)

    zero_res, _ = _run_e2e(FakeJobsClient("zero"))
    zero_brief: Brief = zero_res["brief"]
    assert zero_brief.status == "insufficient_data"
    assert zero_brief.hiring_outlook is None
    assert zero_brief.recommendations is None


def test_edge_case_vague_answers_cap_and_write_trace_md(tmp_path: Path) -> None:
    result, printed = _run_e2e(
        FakeJobsClient("niche", niche_count=4),
        llm=EdgeCaseStubLLM(always_unclear=True),
        request=HiringRequest(role="Engineer", location="Texas"),
        answers=["not sure", "any", "whatever", "still unsure"],
        output_dir=tmp_path,
        verbose=True,
    )
    brief: Brief = result["brief"]
    assert result["clarification_round"] == 2
    assert brief.status == "ok"
    assert any("max clarification rounds (2)" in a for a in brief.run_notes.assumptions)
    assert any("[route] route_clarity ->" in line for line in printed)
    assert any("[route] route_enough ->" in line for line in printed)

    trace_path = tmp_path / "trace.md"
    assert trace_path.exists()
    assert (tmp_path / "brief.json").exists()
    assert (tmp_path / "brief.md").exists()
    trace_text = trace_path.read_text(encoding="utf-8")
    assert "## Nodes Visited & Routes Taken" in trace_text
    assert "**Clarification rounds:** 2" in trace_text
    assert "**Search broaden retries:** 2" in trace_text


def test_edge_case_missing_hourly_and_predicted_salaries() -> None:
    no_sal_res, _ = _run_e2e(FakeJobsClient("no_salary"))
    assert no_sal_res["stats"].disclosed_count == 0
    assert no_sal_res["stats"].salary_confidence == "Low"

    hourly_res, _ = _run_e2e(FakeJobsClient("hourly_values"))
    assert hourly_res["stats"].disclosed_count == 0
    assert hourly_res["stats"].excluded_non_annual_count == 20
    assert any(
        "Excluded 20 non-annual" in a
        for a in hourly_res["brief"].run_notes.assumptions
    )

    pred_res, _ = _run_e2e(PredictedOnlyJobsClient())
    assert pred_res["stats"].disclosed_count == 0
    assert pred_res["stats"].predicted_only_count == 35
    assert pred_res["stats"].salary_confidence == "Low"


def test_edge_case_rate_limit_and_persistent_failure() -> None:
    recovered_res, _ = _run_e2e(
        FakeJobsClient("rate_limit_then_success", fail_attempts=2)
    )
    assert recovered_res["brief"].status == "ok"
    assert recovered_res["brief"].run_notes.postings_relevant == 5

    failed_res, _ = _run_e2e(FakeJobsClient("persistent_failure"))
    failed_brief: Brief = failed_res["brief"]
    assert failed_brief.status == "insufficient_data"
    assert failed_brief.hiring_outlook is None
    assert len(failed_res["errors"]) == 3
    assert failed_brief.run_notes.errors == ["Adzuna transient HTTP 503."]


def test_edge_case_batch_and_relevance_llm_outages_degrade_gracefully() -> None:
    res, _ = _run_e2e(
        FakeJobsClient("500_plus"),
        llm=EdgeCaseStubLLM(fail_relevance=True, fail_extract=True),
    )
    brief: Brief = res["brief"]
    assert brief.status == "ok"
    assert any("Relevance filter batch failed" in e for e in brief.run_notes.errors)
    assert any("extraction failed" in e for e in brief.run_notes.errors)


def test_verify_brief_rejects_fabricated_evidence_on_empty_metric_evidence() -> None:
    stats = Stats(
        total_fetched=5,
        relevant_count=5,
        analysed_count=5,
        distinct_employers=3,
        currency="USD",
        disclosed_count=0,
        metric_n={"compensation": 0},
        metric_confidence={"compensation": "Low"},
        metric_evidence={"compensation": []},
    )
    brief = Brief(
        status="ok",
        role="Data Analyst",
        location="Austin, TX",
        summary="5 postings analysed.",
        insights=[
            Insight(
                metric_key="compensation",
                claim="0 disclosed salaries.",
                confidence="Low",
                n_postings=0,
                evidence_ids=["invented-id"],
            )
        ],
        recommendations=Recommendation(
            suggested_job_title="Data Analyst",
            salary_band="Not disclosed",
            top_skills=[],
        ),
        hiring_outlook=HiringOutlook(
            label="Hard to fill",
            reason="Thin evidence with 5 postings and 3 employers.",
        ),
        run_notes=RunNotes(postings_fetched=5, postings_relevant=5, postings_analysed=5),
    )
    out = verify_brief_node(
        {
            "request": HiringRequest(role="Data Analyst", location="Austin, TX"),
            "raw_postings": {"real-1": Posting(id="real-1", title="Data Analyst")},
            "stats": stats,
            "brief": brief,
            "brief_verify_attempts": 0,
        }
    )
    assert out["brief_verify_attempts"] == 1
    assert "fabricated evidence_ids" in (out["brief_verify_feedback"] or "")


def test_cli_rejects_blank_role_or_location() -> None:
    exit_code = cli_main(["--role", "   ", "--location", "Austin, TX"])
    assert exit_code == 2


def test_save_sample_writes_request_clarifications_and_trimmed_postings(
    tmp_path: Path,
) -> None:
    stub = EdgeCaseStubLLM(always_unclear=True)
    graph = build_graph(
        strong_llm=stub,
        fast_llm=stub,
        jobs_client=FakeJobsClient("niche", niche_count=2),
        checkpointer=MemorySaver(),
    )
    answers = iter(["Software Engineer", "Austin, TX", "any", "any"])
    run_session(
        graph,
        HiringRequest(role="Engineer", location="Texas"),
        thread_id="sample-save-test",
        input_fn=lambda _: next(answers, ""),
        output_fn=lambda _: None,
        output_dir=tmp_path,
        save_sample=True,
    )

    assert (tmp_path / "request.json").exists()
    assert (tmp_path / "clarifications.json").exists()
    assert (tmp_path / "raw_postings.json").exists()
    req_data = json.loads((tmp_path / "request.json").read_text(encoding="utf-8"))
    assert req_data["role"] == "Engineer"
    assert req_data["location"] == "Texas"
    raw_items = json.loads((tmp_path / "raw_postings.json").read_text(encoding="utf-8"))
    assert len(raw_items) == 2
    assert set(raw_items[0].keys()) == {
        "id",
        "title",
        "company",
        "location",
        "created",
        "salary_min",
        "salary_max",
        "salary_is_predicted",
        "currency",
        "description",
        "redirect_url",
    }
