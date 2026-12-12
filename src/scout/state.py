"""LangGraph state schema and custom reducers for the Talent Market Scout Agent.

Purpose: Defines the typed graph state (`ScoutState`), parallel worker payload
(`BatchTaskState`), and the posting merge-and-dedupe reducer.
Inputs: Partial state updates returned by graph nodes and parallel `Send` branches.
Outputs: Merged, deduplicated state managed by LangGraph's checkpointer.
Why it exists: Keeps graph state explicit, strongly typed, and separated from node logic.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.analytics.dedupe import merge_postings, posting_signature
from scout.schemas import (
    Brief,
    ClarificationQA,
    HiringRequest,
    IntakeAssessment,
    Posting,
    PostingFacts,
    ResolvedRequest,
    SearchPlan,
    Stats,
)

__all__ = ["BatchTaskState", "ScoutState", "merge_postings", "posting_signature"]


class ScoutState(TypedDict, total=False):
    """Top-level LangGraph state passed through intake, search, analysis, and brief nodes."""

    # Initial user request captured at CLI intake (overwrite).
    request: HiringRequest
    # Number of HITL clarification rounds completed so far, capped at 2 (overwrite).
    clarification_round: int
    # Clarifying questions prepared for the next `ask_user` interrupt (overwrite).
    pending_questions: list[str]
    # Raw user answers returned from `ask_user`'s interrupt for `merge_answers` (overwrite).
    pending_answers: list[str] | str | None
    # Ordered log of clarifying questions asked and answers given (append via operator.add).
    clarifications: Annotated[list[ClarificationQA], operator.add]
    # Latest structured assessment from `assess_request` (overwrite).
    assessment: IntakeAssessment | None
    # Normalized role/country/where fields used for search planning (overwrite).
    resolved_request: ResolvedRequest | None
    # Active search plan with title variants, location, recency, and target volume (overwrite).
    search_plan: SearchPlan | None
    # Count of search-broadening retries executed so far, capped at 2 (overwrite).
    retry_count: int
    # Message history for the bounded `fetch` agent-and-tools loop (LangGraph add_messages).
    messages: Annotated[list[AnyMessage], add_messages]
    # ToolMessage call IDs already ingested by `collect_dedupe` (append via operator.add).
    processed_tool_call_ids: Annotated[list[str], operator.add]
    # Deduplicated map of posting ID -> Posting accumulated across fetches (merge_postings).
    raw_postings: Annotated[dict[str, Posting], merge_postings]
    # IDs of postings marked relevant by the fast title-level filter (overwrite).
    relevant_ids: list[str]
    # Per-posting extracted facts collected from parallel `Send` workers (append via operator.add).
    posting_facts: Annotated[list[PostingFacts], operator.add]
    # Mapping from normalized raw skill strings to canonical skill names (overwrite).
    canonical_skills_map: dict[str, str]
    # Deterministic facts sheet produced after aggregation (overwrite).
    stats: Stats | None
    # Final structured market brief produced by `write_brief` (overwrite).
    brief: Brief | None
    # Number of brief verification/repair attempts executed so far (overwrite).
    brief_verify_attempts: int
    # Specific numeric mismatch feedback passed into a brief retry (overwrite).
    brief_verify_feedback: str | None
    # Rendered JSON string of the final brief (overwrite).
    brief_json: str | None
    # Rendered Markdown string of the final brief (overwrite).
    brief_markdown: str | None
    # Explicit assumptions and search-broadening notes shown in RunNotes (append via operator.add).
    assumptions: Annotated[list[str], operator.add]
    # Recoverable tool or LLM error messages recorded in RunNotes (append via operator.add).
    errors: Annotated[list[str], operator.add]
    # Execution trace entries (nodes visited, routes taken) written to trace.md (append via add).
    trace: Annotated[list[str], operator.add]


class BatchTaskState(TypedDict):
    """Input payload dispatched to each parallel `extract_batch` worker via `Send`."""

    batch_index: int
    postings: list[Posting]
    role_family: str
