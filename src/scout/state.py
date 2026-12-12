"""LangGraph state schema and custom reducers for the Talent Market Scout Agent.

Purpose: Defines the typed graph state (`ScoutState`), parallel worker payload
(`BatchTaskState`), and the posting merge-and-dedupe reducer.
Inputs: Partial state updates returned by graph nodes and parallel `Send` branches.
Outputs: Merged, deduplicated state managed by LangGraph's checkpointer.
Why it exists: Keeps graph state explicit, strongly typed, and separated from node logic.
"""

from __future__ import annotations

import operator
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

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


def _normalize_text(value: str | None) -> str:
    """Lowercase and collapse non-alphanumeric characters for dedupe key matching."""
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def posting_signature(posting: Posting) -> tuple[str, str, str] | None:
    """Build a normalized (title, company, location) signature for duplicate detection.

    Returns None if both company and location are absent so unrelated anonymous
    postings sharing only a generic title are not collapsed together.
    """
    title = _normalize_text(posting.title)
    company = _normalize_text(posting.company)
    location = _normalize_text(posting.location)
    if not title or (not company and not location):
        return None
    return (title, company, location)


def merge_postings(
    existing: dict[str, Posting] | None,
    incoming: dict[str, Posting] | list[Posting] | None,
) -> dict[str, Posting]:
    """Merge incoming postings into state while deduplicating by ID and signature.

    Deduplication order:
    1. Exact posting ID match against already-stored postings.
    2. Normalized (title, company, location) signature match to drop reposts across IDs.
    """
    merged: dict[str, Posting] = dict(existing or {})
    seen_signatures: set[tuple[str, str, str]] = set()
    for posting in merged.values():
        sig = posting_signature(posting)
        if sig is not None:
            seen_signatures.add(sig)

    if not incoming:
        return merged

    items = incoming.values() if isinstance(incoming, dict) else incoming
    for posting in items:
        if posting.id in merged:
            continue
        sig = posting_signature(posting)
        if sig is not None and sig in seen_signatures:
            continue
        merged[posting.id] = posting
        if sig is not None:
            seen_signatures.add(sig)

    return merged


class ScoutState(TypedDict, total=False):
    """Top-level LangGraph state passed through intake, search, analysis, and brief nodes."""

    # Initial user request captured at CLI intake (overwrite).
    request: HiringRequest
    # Number of HITL clarification rounds completed so far, capped at 2 (overwrite).
    clarification_round: int
    # Clarifying questions prepared for the next `ask_user` interrupt (overwrite).
    pending_questions: list[str]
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
