"""Search planning, bounded fetching, artifact collection, filtering, and broadening nodes.

Purpose: Plans Adzuna queries, runs a bounded `bind_tools` search loop, merges
fetched posting artifacts into state, filters relevance by title, and applies the
2-step broadening ladder when relevant results are below threshold.
Inputs: `ScoutState` (`resolved_request`, `search_plan`, `raw_postings`, `retry_count`)
and injected LLM / `JobsClient` dependencies.
Outputs: Partial state updates (`search_plan`, `messages`, `raw_postings`, `relevant_ids`,
`retry_count`, `assumptions`, `errors`, `trace`).
Why it exists: Separates tool-calling search loops from deterministic deduplication
and broadening rules while keeping every broadening step auditable in `assumptions`.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage

from scout.config import DEFAULT_ADZUNA_COUNTRY
from scout.llm import invoke_structured
from scout.prompts.broaden_search import (
    build_broaden_location_messages,
    build_broaden_titles_messages,
)
from scout.prompts.fetch_jobs import build_fetch_jobs_messages
from scout.prompts.filter_relevance import build_filter_relevance_messages
from scout.prompts.plan_search import build_plan_search_messages
from scout.schemas import (
    COUNTRY_TO_CURRENCY,
    BroadenLocationProposal,
    BroadenTitlesProposal,
    Posting,
    RelevanceBatchOutput,
    ResolvedRequest,
    SearchPlan,
    SearchPlanDraft,
)
from scout.state import ScoutState
from scout.tools.adzuna import JobsClient, make_search_jobs_tool

MAX_TOOL_CALLS_PER_ROUND = 8
RELEVANCE_BATCH_SIZE = 100

COUNTRY_FULL_NAMES: dict[str, str] = {
    "at": "Austria",
    "au": "Australia",
    "be": "Belgium",
    "br": "Brazil",
    "ca": "Canada",
    "ch": "Switzerland",
    "de": "Germany",
    "es": "Spain",
    "fr": "France",
    "gb": "United Kingdom",
    "in": "India",
    "it": "Italy",
    "mx": "Mexico",
    "nl": "Netherlands",
    "nz": "New Zealand",
    "pl": "Poland",
    "sg": "Singapore",
    "us": "United States",
    "za": "South Africa",
}


def _dedupe_variants(variants: list[str], limit: int = 8) -> list[str]:
    """Deduplicate title variants case-insensitively while preserving order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in variants:
        text = item.strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def _ensure_resolved(state: ScoutState) -> ResolvedRequest:
    """Return resolved_request or construct a safe fallback from HiringRequest."""
    resolved = state.get("resolved_request")
    if resolved is not None:
        return resolved
    req = state["request"]
    country = DEFAULT_ADZUNA_COUNTRY
    return ResolvedRequest(
        role_family=req.role,
        title_variants=[req.role],
        country=country,
        where=req.location,
        currency=COUNTRY_TO_CURRENCY.get(country, "USD"),
        requested_currency=req.currency,
        seniority=req.seniority,
        remote_preference=req.remote_preference,
    )


def plan_search_node(
    state: ScoutState,
    *,
    llm: Any,
    fallback_llm: Any | None = None,
) -> dict[str, Any]:
    """Draft the initial Adzuna `SearchPlan` from the resolved hiring request."""
    resolved = _ensure_resolved(state)
    draft = invoke_structured(
        llm,
        SearchPlanDraft,
        build_plan_search_messages(resolved),
        fallback_model=fallback_llm,
    )
    variants = _dedupe_variants(
        [*resolved.title_variants, *draft.title_variants],
        limit=5,
    ) or [resolved.role_family]

    plan = SearchPlan(
        title_variants=variants,
        country=resolved.country,
        where=resolved.where,
        max_days_old=max(1, draft.max_days_old),
        target_postings=max(30, draft.target_postings),
        seniority=resolved.seniority,
    )
    return {
        "resolved_request": resolved,
        "search_plan": plan,
        "trace": [
            f"node:plan_search:variants={len(plan.title_variants)}:days={plan.max_days_old}"
        ],
    }


def fetch_node(
    state: ScoutState,
    *,
    llm: Any,
    jobs_client: JobsClient,
) -> dict[str, Any]:
    """Run a bounded tool-calling loop (`<= 8` calls per round) using `search_jobs`."""
    plan = state["search_plan"]
    assert plan is not None
    existing_ids = set(state.get("raw_postings", {}).keys())
    retry_count = state.get("retry_count", 0)

    search_tool = make_search_jobs_tool(
        jobs_client,
        country=plan.country,
        default_where=plan.where,
        seen_ids=existing_ids,
    )
    # Use bind_tools strictly here (never combined with with_structured_output).
    model_with_tools = llm.bind_tools([search_tool])

    round_messages: list[BaseMessage] = list(
        build_fetch_jobs_messages(
            plan,
            existing_count=len(existing_ids),
            max_calls=MAX_TOOL_CALLS_PER_ROUND,
            retry_count=retry_count,
        )
    )
    emitted: list[BaseMessage] = []
    tool_calls_used = 0
    max_turns = MAX_TOOL_CALLS_PER_ROUND + 2
    fetch_errors: list[str] = []

    for _ in range(max_turns):
        if tool_calls_used >= MAX_TOOL_CALLS_PER_ROUND:
            break
        try:
            ai_message = model_with_tools.invoke(round_messages)
        except Exception as exc:
            fetch_errors.append(f"Fetch agent LLM call failed: {exc}")
            break
        round_messages.append(ai_message)
        emitted.append(ai_message)

        tool_calls = getattr(ai_message, "tool_calls", None) or []
        if not tool_calls:
            break

        remaining = MAX_TOOL_CALLS_PER_ROUND - tool_calls_used
        for call in tool_calls[:remaining]:
            call_payload = {
                "name": call.get("name", "search_jobs"),
                "args": call.get("args", {}),
                "id": call.get("id", f"call-{retry_count}-{tool_calls_used + 1}"),
                "type": "tool_call",
            }
            tool_msg = search_tool.invoke(call_payload)
            round_messages.append(tool_msg)
            emitted.append(tool_msg)
            tool_calls_used += 1

    return {
        "messages": emitted,
        "errors": fetch_errors,
        "trace": [f"node:fetch:retry={retry_count}:tool_calls={tool_calls_used}"],
    }


def collect_dedupe_node(state: ScoutState) -> dict[str, Any]:
    """Extract `Posting` artifacts and tool errors from newly arrived `ToolMessage`s."""
    messages = state.get("messages", [])
    processed_ids = set(state.get("processed_tool_call_ids", []))

    incoming_postings: dict[str, Posting] = {}
    new_errors: list[str] = []
    newly_processed: list[str] = []

    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        call_id = msg.tool_call_id
        if call_id in processed_ids:
            continue
        newly_processed.append(call_id)

        artifact = msg.artifact
        if not isinstance(artifact, dict):
            continue

        if artifact.get("error"):
            new_errors.append(str(artifact["error"]))

        for raw_item in artifact.get("postings", []):
            posting = (
                raw_item
                if isinstance(raw_item, Posting)
                else Posting.model_validate(raw_item)
            )
            incoming_postings[posting.id] = posting

    return {
        "raw_postings": incoming_postings,
        "processed_tool_call_ids": newly_processed,
        "errors": new_errors,
        "trace": [
            f"node:collect_dedupe:incoming={len(incoming_postings)}:errors={len(new_errors)}"
        ],
    }


def filter_relevance_node(
    state: ScoutState,
    *,
    llm: Any,
    fallback_llm: Any | None = None,
) -> dict[str, Any]:
    """Run a cheap title-level LLM pass over fetched postings before `route_enough`."""
    raw_postings = state.get("raw_postings", {})
    if not raw_postings:
        return {
            "relevant_ids": [],
            "trace": ["node:filter_relevance:total=0:relevant=0"],
        }

    resolved = _ensure_resolved(state)
    plan = state.get("search_plan")
    ignore_seniority = plan is not None and plan.seniority is None

    postings = list(raw_postings.values())
    seen_relevant: set[str] = set()
    relevant_ids: list[str] = []
    filter_errors: list[str] = []

    for start in range(0, len(postings), RELEVANCE_BATCH_SIZE):
        chunk = postings[start : start + RELEVANCE_BATCH_SIZE]
        valid_chunk_ids = {p.id for p in chunk}
        try:
            out = invoke_structured(
                llm,
                RelevanceBatchOutput,
                build_filter_relevance_messages(
                    resolved,
                    chunk,
                    ignore_seniority=ignore_seniority,
                ),
                fallback_model=fallback_llm,
            )
            batch_ids = [pid for pid in out.relevant_ids if pid in valid_chunk_ids]
        except Exception as exc:
            filter_errors.append(
                f"Relevance filter batch failed ({exc}); passed chunk to description extraction."
            )
            batch_ids = [p.id for p in chunk]

        for pid in batch_ids:
            if pid not in seen_relevant:
                seen_relevant.add(pid)
                relevant_ids.append(pid)

    return {
        "relevant_ids": relevant_ids,
        "errors": filter_errors,
        "trace": [
            f"node:filter_relevance:total={len(postings)}:relevant={len(relevant_ids)}"
        ],
    }


def broaden_node(
    state: ScoutState,
    *,
    llm: Any,
    fallback_llm: Any | None = None,
) -> dict[str, Any]:
    """Apply the deterministic 2-step broadening ladder and log each change to assumptions."""
    plan = state["search_plan"]
    assert plan is not None
    resolved = _ensure_resolved(state)
    relevant_count = len(state.get("relevant_ids", []))
    next_retry = state.get("retry_count", 0) + 1

    if next_retry == 1:
        proposal = invoke_structured(
            llm,
            BroadenTitlesProposal,
            build_broaden_titles_messages(plan, resolved, relevant_count),
            fallback_model=fallback_llm,
        )
        merged_variants = _dedupe_variants(
            [*plan.title_variants, *proposal.extra_title_variants],
            limit=8,
        )
        new_days = max(plan.max_days_old * 2, 60)
        new_plan = plan.model_copy(
            update={
                "title_variants": merged_variants,
                "seniority": None,
                "max_days_old": new_days,
            }
        )
        assumption = (
            f"Broaden retry 1 (found {relevant_count} relevant postings): expanded title "
            f"variants to {merged_variants}, dropped seniority filter, and widened "
            f"recency window to {new_days} days."
        )
    else:
        proposal = invoke_structured(
            llm,
            BroadenLocationProposal,
            build_broaden_location_messages(plan, resolved, relevant_count),
            fallback_model=fallback_llm,
        )
        wider_where = proposal.wider_where.strip()
        if not wider_where or wider_where.lower() == plan.where.strip().lower():
            wider_where = COUNTRY_FULL_NAMES.get(
                plan.country.lower(),
                plan.country.upper(),
            )
        new_days = max(plan.max_days_old, 90)
        new_plan = plan.model_copy(
            update={
                "where": wider_where,
                "max_days_old": new_days,
            }
        )
        assumption = (
            f"Broaden retry {next_retry} (found {relevant_count} relevant postings): "
            f"widened search location from '{plan.where}' to '{wider_where}' and "
            f"recency window to {new_days} days."
        )

    return {
        "search_plan": new_plan,
        "retry_count": next_retry,
        "assumptions": [assumption],
        "trace": [f"node:broaden:retry={next_retry}"],
    }
