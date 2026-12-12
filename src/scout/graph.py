"""LangGraph workflow wiring for the Talent Market Scout Agent.

Purpose: Registers graph nodes, conditional edges, and the `MemorySaver` checkpointer.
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
from langgraph.graph import END, START, StateGraph

from scout.config import Settings, load_settings
from scout.llm import create_chat_model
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
from scout.routing import route_clarity, route_enough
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
            "enough": END,
        },
    )
    builder.add_edge("broaden", "fetch")

    saver = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=saver)
