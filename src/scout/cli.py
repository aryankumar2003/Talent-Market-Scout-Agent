"""Command-line interface for the Talent Market Scout Agent.

Purpose: Parses hiring-request flags, invokes the compiled LangGraph workflow, detects
human-in-the-loop interrupts, collects user answers, and resumes on the same thread.
Inputs: CLI flags (`--role`, `--location`, optional constraints, `--replay`, `--verbose`)
and interactive stdin answers when clarification interrupts occur.
Outputs: Console status, clarification prompts, and final resolved output / brief.
Why it exists: Provides the sole user-facing interface required by the assessment.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langgraph.types import Command

from scout.config import load_settings
from scout.graph import build_graph
from scout.schemas import HiringRequest


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="scout",
        description="Talent Market Scout Agent CLI",
    )
    parser.add_argument("--role", required=True, help="Target job role or title.")
    parser.add_argument(
        "--location",
        required=True,
        help="Target city, region, or country.",
    )
    parser.add_argument("--seniority", default=None, help="Optional seniority level.")
    parser.add_argument(
        "--remote",
        choices=["remote", "hybrid", "onsite", "any"],
        default=None,
        help="Optional work-arrangement preference.",
    )
    parser.add_argument(
        "--currency",
        default=None,
        help="Optional preferred output currency code.",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Use cached Adzuna responses only (no live API calls).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print execution trace and routing steps.",
    )
    parser.add_argument(
        "--thread-id",
        default=None,
        help="Optional LangGraph thread ID (defaults to a generated UUID).",
    )
    return parser


def run_session(
    graph: Any,
    request: HiringRequest,
    *,
    thread_id: str | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run the scout graph to completion, handling any HITL `interrupt()` pauses."""
    tid = thread_id or str(uuid.uuid4())
    config: dict[str, Any] = {"configurable": {"thread_id": tid}}

    result: dict[str, Any] = graph.invoke({"request": request}, config=config)

    while result.get("__interrupt__"):
        interrupt_obj = result["__interrupt__"][0]
        payload = interrupt_obj.value if isinstance(interrupt_obj.value, dict) else {}
        questions = payload.get("questions", [])
        round_num = payload.get("round", 1)

        output_fn(f"\nClarification needed (round {round_num}):")
        answers: list[str] = []
        for idx, question in enumerate(questions, start=1):
            output_fn(f"  {idx}. {question}")
            answer = input_fn(f"Answer {idx}: ").strip()
            answers.append(answer)

        result = graph.invoke(Command(resume=answers), config=config)

    if verbose and result.get("trace"):
        output_fn("\nTrace:")
        for entry in result["trace"]:
            output_fn(f"  - {entry}")

    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    settings = load_settings()
    request = HiringRequest(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        remote_preference=args.remote,
        currency=args.currency,
    )

    try:
        graph = build_graph(settings=settings, replay=args.replay)
        result = run_session(
            graph,
            request,
            thread_id=args.thread_id,
            verbose=args.verbose,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130

    resolved = result.get("resolved_request")
    if resolved is not None:
        print("\nResolved request:")
        print(json.dumps(resolved.model_dump(mode="json"), indent=2))
    raw_postings = result.get("raw_postings", {})
    relevant_ids = result.get("relevant_ids", [])
    if raw_postings or relevant_ids:
        print(
            f"\nSearch summary: fetched={len(raw_postings)}, "
            f"relevant={len(relevant_ids)}, "
            f"retries={result.get('retry_count', 0)}"
        )
    stats = result.get("stats")
    if stats is not None:
        print(
            f"Stats: analysed={stats.analysed_count}, "
            f"median_salary={stats.salary_median} {stats.currency}, "
            f"top_skills={[s.name for s in stats.top_skills[:5]]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
