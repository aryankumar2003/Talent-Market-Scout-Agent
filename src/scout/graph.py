"""LangGraph workflow wiring for the Talent Market Scout Agent.

Purpose: Registers graph nodes, conditional edges, and the `MemorySaver` checkpointer.
Inputs: Optional injected LLM runnables and checkpointer (defaulting to env-configured
models and `MemorySaver`).
Outputs: Compiled LangGraph `CompiledStateGraph` ready for `invoke` and `Command(resume=...)`.
Why it exists: Keeps graph topology declarative and free of node or routing logic.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scout.llm import create_chat_model
from scout.nodes.intake import (
    ask_user_node,
    assess_request_node,
    intake_node,
    merge_answers_node,
)
from scout.routing import route_clarity
from scout.state import ScoutState


def build_graph(
    *,
    strong_llm: Any | None = None,
    fallback_llm: Any | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    """Compile the Talent Market Scout StateGraph with a checkpointer."""
    strong = strong_llm if strong_llm is not None else create_chat_model("strong")
    fallback = (
        fallback_llm
        if fallback_llm is not None
        else (create_chat_model("fast") if strong_llm is None else None)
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

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_request")
    builder.add_conditional_edges(
        "assess_request",
        route_clarity,
        {
            "ask_user": "ask_user",
            "clear": END,
        },
    )
    builder.add_edge("ask_user", "merge_answers")
    builder.add_edge("merge_answers", "assess_request")

    saver = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=saver)
