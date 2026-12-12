"""Optional Streamlit web UI for the Talent Market Scout Agent.

Purpose: Provides an interactive browser interface over the LangGraph workflow,
preserving `MemorySaver` checkpoints across Streamlit reruns via `@st.cache_resource`
and handling `interrupt()` / `Command(resume=...)` pauses in a form.
Inputs: Hiring request fields and clarification answers via Streamlit widgets.
Outputs: Live node/route status, market brief dashboard, evidence postings, and
JSON/Markdown downloads.
Why it exists: Offers a visual local demo layer alongside the CLI without modifying
core graph or analytics logic.
"""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command

from scout.cli import render_trace_markdown, step_graph
from scout.config import load_settings
from scout.graph import build_graph
from scout.schemas import Brief, HiringRequest, Posting, Stats


@st.cache_resource(show_spinner=False)
def get_cached_graph(replay_only: bool) -> Any:
    """Cache the compiled StateGraph and `MemorySaver` across Streamlit reruns."""
    return build_graph(settings=load_settings(), replay=replay_only)


def _init_state() -> None:
    """Initialize required Streamlit session-state keys once."""
    defaults: dict[str, Any] = {
        "thread_id": None,
        "pending_interrupt": None,
        "route_events": [],
        "result": None,
        "error_message": None,
        "replay_only": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _execute_step(
    graph: Any,
    payload: Any,
    *,
    thread_id: str,
    show_live_trace: bool,
) -> None:
    """Run one graph segment, streaming live node/route updates into `st.status`."""
    try:
        with st.status("Running Talent Market Scout...", expanded=show_live_trace) as status:
            log_box = st.empty()
            lines: list[str] = []

            def _on_event(line: str) -> None:
                lines.append(line.strip())
                if show_live_trace:
                    log_box.code("\n".join(lines[-20:]), language="text")

            final_state, pending, events = step_graph(
                graph,
                payload,
                thread_id=thread_id,
                on_event=_on_event,
            )
            st.session_state["route_events"] = [
                *st.session_state["route_events"],
                *events,
            ]
            if pending is not None:
                st.session_state["pending_interrupt"] = pending
                st.session_state["result"] = None
                status.update(label="Clarification needed — please answer below.", state="complete")
            else:
                st.session_state["pending_interrupt"] = None
                st.session_state["result"] = final_state
                status.update(label="Market brief ready.", state="complete")
    except ValueError as exc:
        st.session_state["error_message"] = f"Configuration error: {exc}"
    except Exception as exc:  # pragma: no cover - defensive UI boundary
        st.session_state["error_message"] = f"Execution error: {exc}"


def _render_clarification_panel(graph: Any, *, show_live_trace: bool) -> None:
    """Render targeted HITL questions and resume the paused thread on submit."""
    pending = st.session_state["pending_interrupt"]
    if not pending:
        return

    interrupt_obj = pending[0]
    payload = interrupt_obj.value if isinstance(interrupt_obj.value, dict) else {}
    questions: list[str] = list(payload.get("questions", []))
    round_num: int = int(payload.get("round", 1))

    st.info(f"Clarification needed (round {round_num} of 2)")
    with st.form("clarification_form"):
        answers: list[str] = []
        for idx, question in enumerate(questions, start=1):
            ans = st.text_input(
                f"{idx}. {question}",
                key=f"clarify_q_{round_num}_{idx}",
            )
            answers.append(ans.strip())
        submitted = st.form_submit_button("Submit Answers", type="primary")

    if submitted:
        _execute_step(
            graph,
            Command(resume=answers),
            thread_id=st.session_state["thread_id"],
            show_live_trace=show_live_trace,
        )
        st.rerun()


def _render_brief_tab(brief: Brief, raw_postings: dict[str, Posting]) -> None:
    """Render summary, hiring outlook, recommendations, and evidence-linked insights."""
    if brief.status == "insufficient_data":
        st.warning("Status: insufficient_data — zero relevant postings matched.")
    else:
        st.success(f"Status: {brief.status}")

    st.subheader("Summary")
    st.write(brief.summary)

    col_outlook, col_rec = st.columns(2)
    with col_outlook:
        st.subheader("Hiring Outlook")
        if brief.hiring_outlook is not None:
            label = brief.hiring_outlook.label
            if label == "Favourable":
                st.success(f"**{label}** — {brief.hiring_outlook.reason}")
            elif label == "Competitive":
                st.info(f"**{label}** — {brief.hiring_outlook.reason}")
            else:
                st.warning(f"**{label}** — {brief.hiring_outlook.reason}")
        else:
            st.caption("No hiring outlook label assigned for zero relevant postings.")

    with col_rec:
        st.subheader("Recommendations")
        if brief.recommendations is not None:
            st.markdown(f"- **Suggested title:** {brief.recommendations.suggested_job_title}")
            st.markdown(f"- **Salary band:** {brief.recommendations.salary_band}")
            skills_text = ", ".join(brief.recommendations.top_skills) or "None specified"
            st.markdown(f"- **Lead skills:** {skills_text}")
        else:
            st.caption("No recommendations generated due to insufficient postings.")

    st.subheader("Insights & Evidence")
    if not brief.insights:
        st.caption("No insights available.")
        return

    for idx, item in enumerate(brief.insights, start=1):
        st.markdown(
            f"**{idx}. [{item.confidence} | n={item.n_postings}]** {item.claim} "
            f"*(metric: `{item.metric_key}`)*"
        )
        if item.evidence_ids:
            with st.expander(f"Evidence postings ({len(item.evidence_ids)} cited)"):
                for pid in item.evidence_ids:
                    posting = raw_postings.get(pid)
                    if posting is not None:
                        sal = (
                            f"{posting.currency or ''} {posting.salary_min}-{posting.salary_max}"
                            if (posting.salary_min or posting.salary_max)
                            else "Undisclosed"
                        )
                        st.markdown(
                            f"- `{pid}` **{posting.title}** — {posting.company or 'Unknown'} "
                            f"({posting.location or 'Unknown'}) | Pay: {sal}"
                        )
                    else:
                        st.markdown(f"- `{pid}`")


def _render_metrics_tab(stats: Stats | None, raw_postings: dict[str, Posting]) -> None:
    """Render deterministic KPI cards, top skills, and searchable postings."""
    if stats is None:
        st.info("No computed stats available.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Relevant Postings", stats.relevant_count)
    c2.metric("Distinct Employers", stats.distinct_employers)
    c3.metric(
        f"Median Salary ({stats.currency})",
        f"{round(stats.salary_median):,}" if stats.salary_median is not None else "N/A",
    )
    c4.metric("Pay Disclosed", f"{round(stats.disclosure_share * 100, 1)}%")

    if stats.top_skills:
        st.subheader("Top Requested Skills")
        skills_rows = [
            {
                "Skill": item.name,
                "Postings": item.count,
                "Share (%)": round(item.share * 100, 1),
            }
            for item in stats.top_skills
        ]
        st.dataframe(skills_rows, use_container_width=True, hide_index=True)

    st.subheader(f"Fetched Postings ({len(raw_postings)})")
    query = st.text_input("Filter postings by title, company, or location", key="posting_filter")
    needle = query.strip().lower()
    rows = []
    for posting in raw_postings.values():
        haystack = f"{posting.title} {posting.company or ''} {posting.location or ''}".lower()
        if needle and needle not in haystack:
            continue
        rows.append(
            {
                "ID": posting.id,
                "Title": posting.title,
                "Company": posting.company or "",
                "Location": posting.location or "",
                "Min": posting.salary_min,
                "Max": posting.salary_max,
                "Predicted": posting.salary_is_predicted,
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_trace_tab(
    brief: Brief,
    result: dict[str, Any],
    trace_md: str,
) -> None:
    """Render Run Notes and execution trace."""
    notes = brief.run_notes
    st.markdown(
        f"- **Fetched:** {notes.postings_fetched} | **Relevant:** {notes.postings_relevant} | "
        f"**Analysed:** {notes.postings_analysed} | **Broaden retries:** {notes.broaden_retries}"
    )
    if notes.clarifications:
        st.subheader("Clarifications")
        for qa in notes.clarifications:
            st.markdown(f"- **Q:** {qa.question}  \n  **A:** {qa.answer}")
    if notes.assumptions:
        st.subheader("Assumptions")
        for item in notes.assumptions:
            st.markdown(f"- {item}")
    if notes.errors:
        st.subheader("Errors")
        for err in notes.errors:
            st.error(err)

    st.subheader("Execution Trace")
    st.markdown(trace_md)


def main() -> None:
    """Render the Streamlit Talent Market Scout application."""
    st.set_page_config(page_title="Talent Market Scout", layout="wide")
    _init_state()

    st.title("Talent Market Scout Agent")
    st.caption("Evidence-backed hiring market briefs powered by LangGraph and Adzuna.")

    with st.sidebar:
        st.header("Hiring Request")
        with st.form("scout_request_form"):
            role = st.text_input("Role *", placeholder="e.g. Data Analyst")
            location = st.text_input("Location *", placeholder="e.g. Bangalore or Austin, TX")
            seniority = st.text_input("Seniority (optional)", placeholder="e.g. senior")
            remote = st.selectbox(
                "Work arrangement (optional)",
                options=["", "remote", "hybrid", "onsite", "any"],
            )
            currency = st.text_input("Preferred currency (optional)", placeholder="e.g. USD")
            replay_only = st.checkbox(
                "Replay cache only (--replay)",
                value=bool(st.session_state["replay_only"]),
            )
            show_live_trace = st.checkbox("Show live routing trace", value=True)
            submitted = st.form_submit_button("Run Scout", type="primary")

        if st.button("Reset Session"):
            keys = ("thread_id", "pending_interrupt", "route_events", "result", "error_message")
            for key in keys:
                st.session_state[key] = [] if key == "route_events" else None
            st.rerun()

    if submitted:
        if not role.strip() or not location.strip():
            st.session_state["error_message"] = "Role and Location are required."
        else:
            st.session_state["error_message"] = None
            st.session_state["replay_only"] = replay_only
            st.session_state["pending_interrupt"] = None
            st.session_state["route_events"] = []
            st.session_state["result"] = None
            tid = str(uuid.uuid4())
            st.session_state["thread_id"] = tid

            req = HiringRequest(
                role=role.strip(),
                location=location.strip(),
                seniority=seniority.strip() or None,
                remote_preference=remote or None,  # type: ignore[arg-type]
                currency=currency.strip().upper() or None,
            )
            graph = get_cached_graph(replay_only)
            _execute_step(
                graph,
                {"request": req},
                thread_id=tid,
                show_live_trace=show_live_trace,
            )

    if st.session_state["error_message"]:
        st.error(st.session_state["error_message"])

    if st.session_state["pending_interrupt"]:
        graph = get_cached_graph(bool(st.session_state["replay_only"]))
        _render_clarification_panel(graph, show_live_trace=show_live_trace)

    result = st.session_state["result"]
    if result and result.get("brief") is not None:
        brief: Brief = result["brief"]
        stats: Stats | None = result.get("stats")
        raw_postings: dict[str, Posting] = result.get("raw_postings", {})
        brief_json = result.get("brief_json") or brief.model_dump_json(indent=2)
        brief_md = result.get("brief_markdown") or ""
        trace_md = render_trace_markdown(
            result,
            st.session_state["route_events"],
            thread_id=st.session_state["thread_id"],
        )

        tab_brief, tab_metrics, tab_trace, tab_export = st.tabs(
            ["Brief", "Metrics & Postings", "Run Notes & Trace", "Export"]
        )
        with tab_brief:
            _render_brief_tab(brief, raw_postings)
        with tab_metrics:
            _render_metrics_tab(stats, raw_postings)
        with tab_trace:
            _render_trace_tab(brief, result, trace_md)
        with tab_export:
            st.download_button(
                "Download brief.json",
                data=brief_json,
                file_name="brief.json",
                mime="application/json",
            )
            st.download_button(
                "Download brief.md",
                data=brief_md,
                file_name="brief.md",
                mime="text/markdown",
            )
            st.download_button(
                "Download trace.md",
                data=trace_md,
                file_name="trace.md",
                mime="text/markdown",
            )


if __name__ == "__main__":
    main()
