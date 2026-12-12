"""Brief generation, numeric grounding verification, and JSON/Markdown rendering nodes.

Purpose: Converts computed `Stats` into a structured `Brief`, verifies every number
and insight attribution against the facts sheet (retrying once on mismatch before
falling back to deterministic templates), and renders JSON and Markdown outputs.
Inputs: `ScoutState` (`resolved_request`, `stats`, `clarifications`, `assumptions`,
`errors`, `brief`, `brief_verify_attempts`) and injected strong/fallback LLMs.
Outputs: `brief`, `brief_json`, `brief_markdown`, verification state, and `trace`.
Why it exists: Guarantees every brief number traces back to real postings and handles
zero/low-volume data safely without fabricating outlook labels or statistics.
"""

from __future__ import annotations

import math
import re
from typing import Any

from scout.llm import invoke_structured
from scout.prompts.write_brief import build_write_brief_messages
from scout.routing import MAX_BRIEF_VERIFY_RETRIES
from scout.schemas import (
    Brief,
    BriefDraft,
    HiringOutlook,
    Insight,
    Recommendation,
    ResolvedRequest,
    RunNotes,
    Stats,
)
from scout.state import ScoutState

SUPPLY_NOT_MEASURED_NOTE = (
    "Adzuna captures job-posting demand only; candidate supply was not measured."
)

# Fixed methodology phrases stripped before checking numeric claims so labels like
# "top 5 employers" or "last 7 days" are not mistaken for ungrounded metrics.
_FIXED_PHRASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btop[- ]5\b", re.IGNORECASE),
    re.compile(r"\blast\s+(?:7|14|30)\s+days\b", re.IGNORECASE),
    re.compile(r"\b(?:25th|50th|75th)\s+percentile\b", re.IGNORECASE),
    re.compile(r"\bmiddle\s+50%\b", re.IGNORECASE),
    re.compile(r"\b[Pp](?:25|50|75)\b"),
)

_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?(?:\s*[kKmM]\b)?")


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Deduplicate non-empty strings while preserving original order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def build_run_notes(state: ScoutState, stats: Stats) -> RunNotes:
    """Assemble deterministic `RunNotes` from graph state and computed `Stats`."""
    assumptions = _dedupe_preserve_order(
        [*state.get("assumptions", []), SUPPLY_NOT_MEASURED_NOTE]
    )
    errors = _dedupe_preserve_order(list(state.get("errors", [])))
    return RunNotes(
        clarifications=list(state.get("clarifications", [])),
        postings_fetched=stats.total_fetched,
        postings_relevant=stats.relevant_count,
        postings_analysed=stats.analysed_count,
        broaden_retries=state.get("retry_count", 0),
        assumptions=assumptions,
        errors=errors,
    )


def _target_role_and_location(state: ScoutState) -> tuple[str, str, list[str]]:
    resolved: ResolvedRequest | None = state.get("resolved_request")
    req = state["request"]
    if resolved is not None:
        return resolved.role_family, resolved.where, list(resolved.title_variants)
    return req.role, req.location, [req.role]


def build_facts_sheet(state: ScoutState, stats: Stats) -> dict[str, Any]:
    """Build the JSON facts sheet passed to `write_brief`."""
    role, location, variants = _target_role_and_location(state)
    plan = state.get("search_plan")
    run_notes = build_run_notes(state, stats)
    return {
        "role": role,
        "location": location,
        "title_variants": variants,
        "search_window_days": plan.max_days_old if plan else None,
        "stats": stats.model_dump(mode="json"),
        "run_notes": run_notes.model_dump(mode="json"),
    }


def _format_money(value: float | None, currency: str) -> str:
    if value is None:
        return "N/A"
    return f"{currency} {round(value):,}"


def _template_summary(role: str, location: str, stats: Stats) -> str:
    if stats.relevant_count == 0:
        return (
            f"No relevant job postings were found for {role} in {location} across "
            f"{stats.total_fetched} fetched listing(s). Because zero relevant postings "
            "matched after broadening, market pay and hiring outlook cannot be scored."
        )
    if stats.salary_median is not None:
        pay_part = (
            f"Disclosed annual compensation has a median of "
            f"{_format_money(stats.salary_median, stats.currency)} across "
            f"{stats.disclosed_count} posting(s)."
        )
    else:
        pay_part = (
            f"No disclosed annual salaries met validation thresholds across "
            f"{stats.relevant_count} relevant posting(s)."
        )
    top_skills_str = ", ".join(s.name for s in stats.top_skills[:3]) or "none extracted"
    return (
        f"Analysis of {stats.relevant_count} relevant {role} postings in {location} "
        f"across {stats.distinct_employers} distinct employer(s) shows active demand. "
        f"{pay_part} Most requested skills include {top_skills_str}."
    )


def _template_insights(stats: Stats) -> list[Insight]:
    insights: list[Insight] = [
        Insight(
            metric_key="demand_volume",
            claim=(
                f"{stats.relevant_count} relevant postings identified across "
                f"{stats.distinct_employers} distinct employer(s)."
            ),
            confidence=stats.metric_confidence.get("demand_volume", stats.demand_confidence),
            n_postings=stats.metric_n.get("demand_volume", stats.relevant_count),
            evidence_ids=list(stats.metric_evidence.get("demand_volume", [])[:5]),
        )
    ]
    if stats.salary_median is not None:
        sal_claim = (
            f"Disclosed annual pay spans {_format_money(stats.salary_p25, stats.currency)} "
            f"to {_format_money(stats.salary_p75, stats.currency)} "
            f"(median {_format_money(stats.salary_median, stats.currency)}, "
            f"{round(stats.disclosure_share * 100, 1)}% disclosed)."
        )
    else:
        sal_claim = (
            f"Pay disclosure is unavailable ({stats.disclosed_count} disclosed, "
            f"{stats.predicted_only_count} predicted-only)."
        )
    insights.append(
        Insight(
            metric_key="compensation",
            claim=sal_claim,
            confidence=stats.metric_confidence.get("compensation", stats.salary_confidence),
            n_postings=stats.metric_n.get("compensation", stats.disclosed_count),
            evidence_ids=list(stats.metric_evidence.get("compensation", [])[:5]),
        )
    )
    if stats.top_skills:
        skill_bits = ", ".join(
            f"{s.name} ({s.count})" for s in stats.top_skills[:5]
        )
        insights.append(
            Insight(
                metric_key="top_skills",
                claim=f"Top requested skills: {skill_bits}.",
                confidence=stats.metric_confidence.get("top_skills", stats.skills_confidence),
                n_postings=stats.metric_n.get("top_skills", stats.analysed_count),
                evidence_ids=list(stats.metric_evidence.get("top_skills", [])[:5]),
            )
        )
    return insights


def _template_recommendations(role: str, stats: Stats) -> Recommendation:
    if stats.salary_p25 is not None and stats.salary_p75 is not None:
        band = (
            f"{_format_money(stats.salary_p25, stats.currency)} - "
            f"{_format_money(stats.salary_p75, stats.currency)} annual"
        )
    else:
        band = f"Not disclosed in sampled {stats.currency} postings"
    return Recommendation(
        suggested_job_title=role,
        salary_band=band,
        top_skills=[s.name for s in stats.top_skills[:5]],
    )


def _template_hiring_outlook(stats: Stats) -> HiringOutlook:
    if stats.relevant_count < 10:
        return HiringOutlook(
            label="Hard to fill",
            reason=(
                f"Thin market evidence with only {stats.relevant_count} relevant posting(s) "
                f"across {stats.distinct_employers} employer(s) and "
                f"{round(stats.disclosure_share * 100, 1)}% pay disclosure."
            ),
        )
    if (
        stats.senior_share >= 0.50
        or (stats.median_posting_age_days is not None and stats.median_posting_age_days >= 20.0)
        or (stats.salary_iqr_over_median is not None and stats.salary_iqr_over_median > 0.50)
    ):
        return HiringOutlook(
            label="Hard to fill",
            reason=(
                f"{stats.relevant_count} relevant postings show "
                f"{round(stats.senior_share * 100, 1)}% senior-level skew and "
                f"{round(stats.disclosure_share * 100, 1)}% pay disclosure."
            ),
        )
    if stats.relevant_count >= 30 and stats.top_5_employer_share < 0.60:
        return HiringOutlook(
            label="Competitive",
            reason=(
                f"{stats.relevant_count} postings across {stats.distinct_employers} employers "
                f"(top 5 share {round(stats.top_5_employer_share * 100, 1)}%) indicate active "
                "multi-employer competition."
            ),
        )
    return HiringOutlook(
        label="Favourable",
        reason=(
            f"{stats.relevant_count} relevant postings with "
            f"{round(stats.senior_share * 100, 1)}% senior mix and "
            f"{round(stats.disclosure_share * 100, 1)}% pay disclosure suggest manageable demand."
        ),
    )


def write_brief_node(
    state: ScoutState,
    *,
    llm: Any,
    fallback_llm: Any | None = None,
) -> dict[str, Any]:
    """Generate the structured `Brief` from computed `Stats`, handling zero-data runs."""
    stats = state["stats"]
    assert stats is not None
    role, location, _ = _target_role_and_location(state)
    run_notes = build_run_notes(state, stats)

    if stats.relevant_count == 0:
        brief = Brief(
            status="insufficient_data",
            role=role,
            location=location,
            summary=_template_summary(role, location, stats),
            insights=[],
            recommendations=None,
            hiring_outlook=None,
            run_notes=run_notes,
        )
        return {
            "brief": brief,
            "trace": ["node:write_brief:status=insufficient_data"],
        }

    facts_sheet = build_facts_sheet(state, stats)
    feedback = state.get("brief_verify_feedback")
    extra_errors: list[str] = []

    try:
        draft = invoke_structured(
            llm,
            BriefDraft,
            build_write_brief_messages(facts_sheet, verify_feedback=feedback),
            fallback_model=fallback_llm,
        )
        summary = draft.summary
        insights = draft.insights
        recommendations = draft.recommendations
        hiring_outlook = draft.hiring_outlook
    except Exception as exc:
        extra_errors.append(
            f"Brief LLM generation failed ({exc}); used deterministic template fallback."
        )
        run_notes = run_notes.model_copy(
            update={"errors": _dedupe_preserve_order([*run_notes.errors, *extra_errors])}
        )
        summary = _template_summary(role, location, stats)
        insights = _template_insights(stats)
        recommendations = _template_recommendations(role, stats)
        hiring_outlook = _template_hiring_outlook(stats)

    brief = Brief(
        status="ok",
        role=role,
        location=location,
        summary=summary,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=hiring_outlook,
        run_notes=run_notes,
    )
    return {
        "brief": brief,
        "errors": extra_errors,
        "trace": [f"node:write_brief:status=ok:insights={len(brief.insights)}"],
    }


def _extract_numbers_from_text(text: str) -> list[float]:
    """Extract numeric literals (handling commas and k/M suffixes) from prose."""
    cleaned = text
    for pattern in _FIXED_PHRASE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)

    numbers: list[float] = []
    for match in _NUMBER_PATTERN.finditer(cleaned):
        token = match.group(0).strip().replace(",", "")
        multiplier = 1.0
        if token.lower().endswith("k"):
            multiplier = 1_000.0
            token = token[:-1].strip()
        elif token.lower().endswith("m"):
            multiplier = 1_000_000.0
            token = token[:-1].strip()
        try:
            numbers.append(float(token) * multiplier)
        except ValueError:
            continue
    return numbers


def _allowed_numbers(state: ScoutState, stats: Stats) -> set[float]:
    """Collect all grounded numeric values present in `Stats`, `SearchPlan`, and `RunNotes`."""
    allowed: set[float] = {
        float(stats.total_fetched),
        float(stats.relevant_count),
        float(stats.analysed_count),
        float(stats.distinct_employers),
        float(stats.disclosed_count),
        float(stats.predicted_only_count),
        float(stats.excluded_non_annual_count),
        float(state.get("retry_count", 0)),
        float(state.get("clarification_round", 0)),
    }

    plan = state.get("search_plan")
    if plan is not None:
        allowed.add(float(plan.max_days_old))
        allowed.add(float(plan.target_postings))

    for emp in stats.top_employers:
        allowed.add(float(emp.count))
    for skill in stats.top_skills:
        allowed.add(float(skill.count))
        allowed.add(skill.share)
        allowed.add(skill.share * 100.0)
    for count in stats.recency_counts.values():
        allowed.add(float(count))
    for count in stats.metric_n.values():
        allowed.add(float(count))

    for share in (
        stats.top_5_employer_share,
        stats.disclosure_share,
        stats.senior_share,
        stats.remote_share,
    ):
        allowed.add(share)
        allowed.add(share * 100.0)

    for opt_val in (
        stats.median_posting_age_days,
        stats.salary_p25,
        stats.salary_median,
        stats.salary_p75,
        stats.salary_iqr_over_median,
    ):
        if opt_val is not None:
            allowed.add(float(opt_val))

    return allowed


def _is_number_grounded(value: float, allowed: set[float]) -> bool:
    """Return True if `value` matches any allowed metric within formatting/rounding tolerance."""
    for target in allowed:
        tol = max(0.55, 0.01 * abs(target))
        if math.isclose(value, target, rel_tol=0.0, abs_tol=tol):
            return True
    return False


def _find_ungrounded_numbers(text: str, allowed: set[float]) -> list[float]:
    return [
        num
        for num in _extract_numbers_from_text(text)
        if not _is_number_grounded(num, allowed)
    ]


def verify_brief_node(state: ScoutState) -> dict[str, Any]:
    """Verify every brief number and insight attribution against computed `Stats`."""
    brief = state["brief"]
    stats = state["stats"]
    assert brief is not None and stats is not None

    if brief.status == "insufficient_data":
        return {
            "brief_verify_feedback": None,
            "trace": ["node:verify_brief:insufficient_data_ok"],
        }

    allowed = _allowed_numbers(state, stats)
    failing_fields: set[str] = set()
    issues: list[str] = []

    bad_summary = _find_ungrounded_numbers(brief.summary, allowed)
    if bad_summary:
        failing_fields.add("summary")
        issues.append(f"Summary contains ungrounded number(s): {bad_summary}")

    if not brief.insights:
        failing_fields.add("insights")
        issues.append("Insights list is empty for an 'ok' brief.")
    else:
        for idx, insight in enumerate(brief.insights):
            key = insight.metric_key
            if key not in stats.metric_n:
                failing_fields.add("insights")
                issues.append(f"Insight[{idx}] unknown metric_key '{key}'.")
                continue
            expected_n = stats.metric_n[key]
            expected_conf = stats.metric_confidence[key]
            allowed_ev = set(stats.metric_evidence.get(key, []))
            raw_ids = set(state.get("raw_postings", {}).keys())
            if insight.n_postings != expected_n:
                failing_fields.add("insights")
                issues.append(
                    f"Insight[{idx}] ({key}) n_postings={insight.n_postings} != {expected_n}."
                )
            if insight.confidence != expected_conf:
                failing_fields.add("insights")
                issues.append(
                    f"Insight[{idx}] ({key}) confidence={insight.confidence} != {expected_conf}."
                )
            if allowed_ev and (
                not insight.evidence_ids or not set(insight.evidence_ids).issubset(allowed_ev)
            ):
                failing_fields.add("insights")
                issues.append(f"Insight[{idx}] ({key}) has invalid or empty evidence_ids.")
            elif not allowed_ev and insight.evidence_ids and not set(
                insight.evidence_ids
            ).issubset(raw_ids):
                failing_fields.add("insights")
                issues.append(
                    f"Insight[{idx}] ({key}) cites fabricated evidence_ids."
                )
            bad_claim = _find_ungrounded_numbers(insight.claim, allowed)
            if bad_claim:
                failing_fields.add("insights")
                issues.append(f"Insight[{idx}] ({key}) ungrounded number(s): {bad_claim}.")

    if brief.recommendations is not None:
        bad_band = _find_ungrounded_numbers(brief.recommendations.salary_band, allowed)
        if bad_band:
            failing_fields.add("recommendations")
            issues.append(f"Recommendations salary_band ungrounded number(s): {bad_band}.")

    if brief.hiring_outlook is not None:
        bad_reason = _find_ungrounded_numbers(brief.hiring_outlook.reason, allowed)
        if bad_reason:
            failing_fields.add("hiring_outlook")
            issues.append(f"Hiring outlook reason ungrounded number(s): {bad_reason}.")
        if 0 < stats.relevant_count < 10:
            lowered = brief.hiring_outlook.reason.lower()
            if not any(tok in lowered for tok in ("thin", "limited", "small", "few", "low")):
                failing_fields.add("hiring_outlook")
                issues.append(
                    "Hiring outlook reason must state thin evidence when relevant_count < 10."
                )

    if not issues:
        return {
            "brief_verify_feedback": None,
            "trace": ["node:verify_brief:passed"],
        }

    attempts = state.get("brief_verify_attempts", 0)
    feedback = "; ".join(issues)
    if attempts < MAX_BRIEF_VERIFY_RETRIES:
        return {
            "brief_verify_attempts": attempts + 1,
            "brief_verify_feedback": feedback,
            "trace": [f"node:verify_brief:retry_requested:issues={len(issues)}"],
        }

    # Retry already ran and mismatches persist: replace only failing fields with templates.
    role, location, _ = _target_role_and_location(state)
    note = (
        f"Replaced ungrounded brief field(s) {sorted(failing_fields)} with "
        "deterministic facts-sheet templates after verification retry."
    )
    updated_run_notes = brief.run_notes.model_copy(
        update={
            "assumptions": _dedupe_preserve_order([*brief.run_notes.assumptions, note])
        }
    )
    repaired = brief.model_copy(
        update={
            "summary": (
                _template_summary(role, location, stats)
                if "summary" in failing_fields
                else brief.summary
            ),
            "insights": (
                _template_insights(stats)
                if "insights" in failing_fields
                else brief.insights
            ),
            "recommendations": (
                _template_recommendations(role, stats)
                if "recommendations" in failing_fields
                else brief.recommendations
            ),
            "hiring_outlook": (
                _template_hiring_outlook(stats)
                if "hiring_outlook" in failing_fields
                else brief.hiring_outlook
            ),
            "run_notes": updated_run_notes,
        }
    )
    return {
        "brief": repaired,
        "brief_verify_attempts": attempts + 1,
        "brief_verify_feedback": None,
        "assumptions": [note],
        "trace": [f"node:verify_brief:repaired={','.join(sorted(failing_fields))}"],
    }


def render_brief_json(brief: Brief) -> str:
    """Serialize `Brief` to formatted JSON."""
    return brief.model_dump_json(indent=2)


def render_brief_markdown(brief: Brief) -> str:
    """Render `Brief` to readable Markdown with all required sections."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Status:** `{brief.status}`",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Insights",
    ]
    if brief.insights:
        for item in brief.insights:
            ev = ", ".join(item.evidence_ids[:5]) if item.evidence_ids else "none"
            lines.append(
                f"- **[{item.confidence} | n={item.n_postings}]** {item.claim} "
                f"*(metric: `{item.metric_key}`, evidence: {ev})*"
            )
    else:
        lines.append("- No market insights available due to insufficient relevant postings.")

    lines.extend(["", "## Recommendations"])
    if brief.recommendations is not None:
        skills_str = ", ".join(brief.recommendations.top_skills) or "None specified"
        lines.extend(
            [
                f"- **Suggested job title:** {brief.recommendations.suggested_job_title}",
                f"- **Salary band:** {brief.recommendations.salary_band}",
                f"- **Top skills to lead JD:** {skills_str}",
            ]
        )
    else:
        lines.append("- Not generated because zero relevant postings were found.")

    lines.extend(["", "## Hiring Outlook"])
    if brief.hiring_outlook is not None:
        lines.extend(
            [
                f"- **Outlook:** {brief.hiring_outlook.label}",
                f"- **Reason:** {brief.hiring_outlook.reason}",
            ]
        )
    else:
        lines.append(
            "- *Insufficient data:* No hiring outlook label assigned for zero relevant postings."
        )

    notes = brief.run_notes
    lines.extend(
        [
            "",
            "## Run Notes",
            (
                f"- **Postings:** fetched={notes.postings_fetched}, "
                f"relevant={notes.postings_relevant}, "
                f"analysed={notes.postings_analysed}, "
                f"broaden_retries={notes.broaden_retries}"
            ),
        ]
    )
    if notes.clarifications:
        lines.append("- **Clarifications:**")
        for qa in notes.clarifications:
            lines.append(f"  - Q: {qa.question} | A: {qa.answer}")
    else:
        lines.append("- **Clarifications:** None (request was operationally clear).")

    if notes.assumptions:
        lines.append("- **Assumptions:**")
        for assumption in notes.assumptions:
            lines.append(f"  - {assumption}")
    if notes.errors:
        lines.append("- **Errors:**")
        for err in notes.errors:
            lines.append(f"  - {err}")

    return "\n".join(lines) + "\n"


def render_node(state: ScoutState) -> dict[str, Any]:
    """Render the verified `Brief` into JSON and Markdown strings in state."""
    brief = state["brief"]
    assert brief is not None
    return {
        "brief_json": render_brief_json(brief),
        "brief_markdown": render_brief_markdown(brief),
        "trace": ["node:render"],
    }
