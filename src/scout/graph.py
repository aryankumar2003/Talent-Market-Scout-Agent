"""LangGraph workflow wiring for the Talent Market Scout Agent.

Purpose: Registers graph nodes, conditional edges, `Send` batch fan-out, and the
`MemorySaver` checkpointer.
Inputs: Optional injected LLM runnables, `JobsClient`, and checkpointer (defaulting
to env-configured models, `AdzunaClient`, and `MemorySaver`).
Outputs: Compiled LangGraph `CompiledStateGraph` ready for `invoke` and `Command(resume=...)`.
Why it exists: Keeps graph topology declarative and free of node or routing logic.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout.config import Settings, load_settings
from scout.llm import create_chat_model
from scout.nodes.analysis import aggregate_node, dispatch_node, extract_batch_node
from scout.nodes.brief import render_node, verify_brief_node, write_brief_node
from scout.nodes.intake import (
    ask_user_node,
    assess_request_node,
    intake_node,
    merge_answers_node,
)
from scout.nodes.search import (
    broaden_node,
    collect_dedupe_node,
    fetch_node,
    filter_relevance_node,
    plan_search_node,
)
from scout.routing import (
    EXTRACT_BATCH_SIZE,
    fan_out_batches,
    route_brief_valid,
    route_clarity,
    route_enough,
)
from scout.schemas import (
    Brief,
    ClarificationQA,
    EmployerCount,
    HiringOutlook,
    HiringRequest,
    Insight,
    IntakeAssessment,
    Posting,
    PostingFacts,
    Recommendation,
    ResolvedRequest,
    RunNotes,
    SearchPlan,
    SkillCount,
    Stats,
)
from scout.state import ScoutState
from scout.tools.adzuna import AdzunaClient, JobsClient


def build_graph(
    *,
    strong_llm: Any | None = None,
    fast_llm: Any | None = None,
    fallback_llm: Any | None = None,
    jobs_client: JobsClient | None = None,
    settings: Settings | None = None,
    replay: bool = False,
    extract_batch_size: int = EXTRACT_BATCH_SIZE,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    """Compile the Talent Market Scout StateGraph with a checkpointer."""
    cfg = settings or load_settings()
    strong = strong_llm if strong_llm is not None else create_chat_model("strong", cfg)
    fast = fast_llm if fast_llm is not None else create_chat_model("fast", cfg)
    fallback = fallback_llm if fallback_llm is not None else fast

    client: JobsClient
    if jobs_client is not None:
        client = jobs_client
    else:
        client = AdzunaClient(
            app_id=cfg.adzuna_app_id,
            app_key=cfg.adzuna_app_key,
            cache_dir=cfg.cache_dir,
            replay_only=replay,
        )

    builder = StateGraph(ScoutState)
    builder.add_node("intake", intake_node)
    builder.add_node(
        "assess_request",
        partial(assess_request_node, llm=strong, fallback_llm=fallback),
    )
    builder.add_node("ask_user", ask_user_node)
    builder.add_node(
        "merge_answers",
        partial(merge_answers_node, llm=strong, fallback_llm=fallback),
    )
    builder.add_node(
        "plan_search",
        partial(plan_search_node, llm=strong, fallback_llm=fallback),
    )
    builder.add_node(
        "fetch",
        partial(fetch_node, llm=fast, jobs_client=client),
    )
    builder.add_node("collect_dedupe", collect_dedupe_node)
    builder.add_node(
        "filter_relevance",
        partial(filter_relevance_node, llm=fast, fallback_llm=strong),
    )
    builder.add_node(
        "broaden",
        partial(broaden_node, llm=strong, fallback_llm=fallback),
    )
    builder.add_node(
        "dispatch",
        partial(dispatch_node, batch_size=extract_batch_size),
    )
    builder.add_node(
        "extract_batch",
        partial(extract_batch_node, llm=fast, fallback_llm=strong),
    )
    builder.add_node(
        "aggregate",
        partial(aggregate_node, llm=strong, fallback_llm=fallback),
    )
    builder.add_node(
        "write_brief",
        partial(write_brief_node, llm=strong, fallback_llm=fallback),
    )
    builder.add_node("verify_brief", verify_brief_node)
    builder.add_node("render", render_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_request")
    builder.add_conditional_edges(
        "assess_request",
        route_clarity,
        {
            "ask_user": "ask_user",
            "clear": "plan_search",
        },
    )
    builder.add_edge("ask_user", "merge_answers")
    builder.add_edge("merge_answers", "assess_request")

    builder.add_edge("plan_search", "fetch")
    builder.add_edge("fetch", "collect_dedupe")
    builder.add_edge("collect_dedupe", "filter_relevance")
    builder.add_conditional_edges(
        "filter_relevance",
        route_enough,
        {
            "broaden": "broaden",
            "enough": "dispatch",
        },
    )
    builder.add_edge("broaden", "fetch")

    builder.add_conditional_edges(
        "dispatch",
        partial(fan_out_batches, batch_size=extract_batch_size),
        ["extract_batch", "aggregate"],
    )
    builder.add_edge("extract_batch", "aggregate")
    builder.add_edge("aggregate", "write_brief")
    builder.add_edge("write_brief", "verify_brief")
    builder.add_conditional_edges(
        "verify_brief",
        route_brief_valid,
        {
            "rewrite": "write_brief",
            "render": "render",
        },
    )
    builder.add_edge("render", END)

    if checkpointer is not None:
        saver = checkpointer
    else:
        allowed = [
            ("scout.schemas", cls.__name__)
            for cls in (
                Brief,
                ClarificationQA,
                EmployerCount,
                HiringOutlook,
                HiringRequest,
                Insight,
                IntakeAssessment,
                Posting,
                PostingFacts,
                Recommendation,
                ResolvedRequest,
                RunNotes,
                SearchPlan,
                SkillCount,
                Stats,
            )
        ]
        saver = MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))
    return builder.compile(checkpointer=saver)
