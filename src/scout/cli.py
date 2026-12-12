"""Command-line interface for the Talent Market Scout Agent.

Purpose: Parses hiring-request flags, streams the compiled LangGraph workflow with live
routing output, handles HITL `interrupt()` pauses, and writes `brief.json`, `brief.md`,
and `trace.md` per run.
Inputs: CLI flags (`--role`, `--location`, optional constraints, `--replay`, `--verbose`,
`--output-dir`) and interactive stdin answers when clarification interrupts occur.
Outputs: Console Markdown brief, live verbose routing logs, and `trace.md` / `brief.*` files.
Why it exists: Provides the sole user-facing interface and run audit trail.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from langgraph.types import Command

from scout.config import load_settings
from scout.graph import build_graph
from scout.routing import route_brief_valid, route_clarity, route_enough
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
        help="Stream live node and routing decisions during execution.",
    )
    parser.add_argument(
        "--thread-id",
        default=None,
        help="Optional LangGraph thread ID (defaults to a generated UUID).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write brief.json, brief.md, and trace.md (defaults under output/).",
    )
    parser.add_argument(
        "--save-sample",
        action="store_true",
        help="Also save request.json, clarifications.json (if any), and raw_postings.json.",
    )
    return parser


def _describe_route_after_node(
    node_name: str,
    state_snapshot: dict[str, Any],
) -> str | None:
    """Compute the human-readable route decision immediately following a router node."""
    if node_name == "assess_request":
        decision = route_clarity(state_snapshot)  # type: ignore[arg-type]
        return f"route_clarity -> {decision}"
    if node_name == "filter_relevance":
        decision = route_enough(state_snapshot)  # type: ignore[arg-type]
        rel = len(state_snapshot.get("relevant_ids", []))
        retries = state_snapshot.get("retry_count", 0)
        return f"route_enough -> {decision} (relevant={rel}, retries={retries})"
    if node_name == "dispatch":
        rel = len(state_snapshot.get("relevant_ids", []))
        return "fan_out_batches -> aggregate (0 postings)" if rel == 0 else (
            f"fan_out_batches -> extract_batch ({rel} postings)"
        )
    if node_name == "verify_brief":
        decision = route_brief_valid(state_snapshot)  # type: ignore[arg-type]
        return f"route_brief_valid -> {decision}"
    return None


def render_trace_markdown(
    result: dict[str, Any],
    route_events: list[str] | None = None,
    *,
    thread_id: str | None = None,
) -> str:
    """Render an auditable `trace.md` report from final graph state and route events."""
    req = result.get("request")
    brief = result.get("brief")
    role = brief.role if brief is not None else (req.role if req is not None else "unknown")
    loc = brief.location if brief is not None else (req.location if req is not None else "unknown")
    status = brief.status if brief is not None else "incomplete"

    events = route_events if route_events else list(result.get("trace", []))
    assumptions = (
        list(brief.run_notes.assumptions)
        if brief is not None
        else list(result.get("assumptions", []))
    )
    errors = (
        list(brief.run_notes.errors)
        if brief is not None
        else list(result.get("errors", []))
    )

    lines: list[str] = [
        f"# Run Trace: {role} — {loc}",
        "",
        f"- **Thread ID:** `{thread_id or 'n/a'}`",
        f"- **Final Status:** `{status}`",
        "",
        "## Nodes Visited & Routes Taken",
    ]
    if events:
        for idx, item in enumerate(events, start=1):
            lines.append(f"{idx}. `{item}`")
    else:
        lines.append("1. *(no trace events recorded)*")

    lines.extend(
        [
            "",
            "## Retries",
            f"- **Clarification rounds:** {result.get('clarification_round', 0)}",
            f"- **Search broaden retries:** {result.get('retry_count', 0)}",
            f"- **Brief verification retries:** {result.get('brief_verify_attempts', 0)}",
            "",
            "## Assumptions",
        ]
    )
    if assumptions:
        for item in assumptions:
            lines.append(f"- {item}")
    else:
        lines.append("- None")

    lines.extend(["", "## Errors"])
    if errors:
        for err in errors:
            lines.append(f"- {err}")
    else:
        lines.append("- None")

    return "\n".join(lines) + "\n"


_USED_POSTING_FIELDS = (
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
)


def _write_run_artifacts(
    output_dir: Path,
    result: dict[str, Any],
    route_events: list[str],
    *,
    thread_id: str,
    initial_request: HiringRequest | None = None,
    save_sample: bool = False,
) -> None:
    """Write `trace.md` (and `brief.json` / `brief.md`, plus sample artifacts if enabled)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_md = render_trace_markdown(result, route_events, thread_id=thread_id)
    (output_dir / "trace.md").write_text(trace_md, encoding="utf-8")

    brief_json = result.get("brief_json")
    brief_md = result.get("brief_markdown")
    if brief_json:
        (output_dir / "brief.json").write_text(brief_json, encoding="utf-8")
    if brief_md:
        (output_dir / "brief.md").write_text(brief_md, encoding="utf-8")

    if not save_sample:
        return

    req_to_save = initial_request or result.get("request")
    if req_to_save is not None:
        (output_dir / "request.json").write_text(
            req_to_save.model_dump_json(indent=2),
            encoding="utf-8",
        )

    clarifications = result.get("clarifications") or []
    if clarifications:
        (output_dir / "clarifications.json").write_text(
            json.dumps([qa.model_dump(mode="json") for qa in clarifications], indent=2),
            encoding="utf-8",
        )

    raw_postings = result.get("raw_postings") or {}
    trimmed_postings = [
        {
            field: posting.model_dump(mode="json").get(field)
            for field in _USED_POSTING_FIELDS
        }
        for posting in raw_postings.values()
    ]
    (output_dir / "raw_postings.json").write_text(
        json.dumps(trimmed_postings, indent=2),
        encoding="utf-8",
    )


def step_graph(
    graph: Any,
    payload: Any,
    *,
    thread_id: str,
    on_event: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any] | None, Any | None, list[str]]:
    """Stream one execution segment until completion or the next HITL interrupt.

    Returns `(final_state_or_none, pending_interrupt_or_none, route_events)`.
    Shared by both the CLI and the optional Streamlit UI.
    """
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    events: list[str] = []
    pending_interrupt = None

    def _emit(line: str) -> None:
        if on_event is not None:
            on_event(line)

    for chunk in graph.stream(payload, config=config, stream_mode="updates"):
        if "__interrupt__" in chunk:
            pending_interrupt = chunk["__interrupt__"]
            events.append("interrupt:ask_user")
            _emit("  [route] pausing at ask_user interrupt")
            continue

        for node_name, update in chunk.items():
            if not isinstance(update, dict):
                continue
            node_traces = update.get("trace") or []
            summary = node_traces[-1] if node_traces else f"node:{node_name}"
            events.append(summary)
            _emit(f"  [node] {summary}")
            for assumption in update.get("assumptions") or []:
                _emit(f"    [assumption] {assumption}")
            for err in update.get("errors") or []:
                _emit(f"    [error] {err}")

            snapshot = dict(graph.get_state(config).values)
            route_note = _describe_route_after_node(node_name, snapshot)
            if route_note is not None:
                events.append(f"route:{route_note}")
                _emit(f"  [route] {route_note}")

    if pending_interrupt is not None:
        return None, pending_interrupt, events
    return dict(graph.get_state(config).values), None, events


def run_session(
    graph: Any,
    request: HiringRequest,
    *,
    thread_id: str | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    verbose: bool = False,
    output_dir: Path | None = None,
    save_sample: bool = False,
) -> dict[str, Any]:
    """Stream the scout graph to completion, handling HITL pauses and `trace.md` output."""
    tid = thread_id or str(uuid.uuid4())
    route_events: list[str] = []
    emitter = output_fn if verbose else None

    if verbose:
        output_fn(f"Starting run (thread_id={tid})...")

    final_state, pending, events = step_graph(
        graph,
        {"request": request},
        thread_id=tid,
        on_event=emitter,
    )
    route_events.extend(events)

    while pending:
        interrupt_obj = pending[0]
        payload = interrupt_obj.value if isinstance(interrupt_obj.value, dict) else {}
        questions = payload.get("questions", [])
        round_num = payload.get("round", 1)

        output_fn(f"\nClarification needed (round {round_num}):")
        answers: list[str] = []
        for idx, question in enumerate(questions, start=1):
            output_fn(f"  {idx}. {question}")
            answer = input_fn(f"Answer {idx}: ").strip()
            answers.append(answer)

        final_state, pending, events = step_graph(
            graph,
            Command(resume=answers),
            thread_id=tid,
            on_event=emitter,
        )
        route_events.extend(events)

    result = final_state if final_state is not None else {}
    result["_route_events"] = route_events

    if output_dir is not None:
        _write_run_artifacts(
            output_dir,
            result,
            route_events,
            thread_id=tid,
            initial_request=request,
            save_sample=save_sample,
        )

    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    role = args.role.strip()
    location = args.location.strip()
    if not role or not location:
        print("Configuration error: --role and --location must be non-empty.", file=sys.stderr)
        return 2

    settings = load_settings()
    request = HiringRequest(
        role=role,
        location=location,
        seniority=args.seniority,
        remote_preference=args.remote,
        currency=args.currency,
    )

    tid = args.thread_id or str(uuid.uuid4())
    out_dir = Path(args.output_dir) if args.output_dir else settings.output_dir / f"run-{tid[:8]}"

    try:
        graph = build_graph(settings=settings, replay=args.replay)
        result = run_session(
            graph,
            request,
            thread_id=tid,
            verbose=args.verbose,
            output_dir=out_dir,
            save_sample=args.save_sample,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130

    brief_md = result.get("brief_markdown")
    if brief_md:
        print("\n" + brief_md)
    print(f"Saved run artifacts (trace.md, brief.json, brief.md) to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
