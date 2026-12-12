"""Prompt for writing the structured Talent Market Brief from computed Stats.

Input: Deterministic facts sheet (derived from `Stats`, `ResolvedRequest`, `SearchPlan`,
and `RunNotes`) plus optional numeric-verification feedback on retry.
Output schema: `BriefDraft` (`summary`, `insights`, `recommendations`, `hiring_outlook`).
What it must not do:
- Must not invent, round away beyond facts-sheet values, or extrapolate numbers not
  present in the facts sheet.
- Must not override precomputed `confidence` tags or `n_postings` counts.
- Must not fabricate `evidence_ids`; use only IDs from `metric_evidence`.
- Must not claim candidate supply was measured (Adzuna measures active postings/demand).
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

WRITE_BRIEF_SYSTEM_PROMPT = """Write a Talent Market Brief strictly from the facts sheet.

Strict grounding rules:
- Use ONLY numbers present in the facts sheet (you may format integers with commas,
  e.g. 105,000, or convert proportions to percentages like 0.42 -> 42%). Never invent
  new numbers, counts, percentages, or salaries.
- Every Insight MUST reference a `metric_key` from `metric_n` / `metric_confidence`, reuse
  its exact `confidence` ("High" | "Medium" | "Low") and `n_postings`, and cite a
  non-empty subset of `metric_evidence[metric_key]` (if non-empty).
- Summary must be 2-3 crisp sentences grounded in the facts sheet.
- Recommendations must provide:
  - `suggested_job_title`: clear title from `role_family` / `title_variants`
  - `salary_band`: grounded in `salary_p25`–`salary_p75` and `currency` (or explicitly
    state "Not disclosed in sampled postings" if `disclosed_count == 0`)
  - `top_skills`: top 3-5 skills from `top_skills` to lead the job description
- Hiring Outlook rubric (remember Adzuna measures job-posting DEMAND, not candidate supply):
  - `Favourable`: modest competition (`relevant_count < 30` or concentrated demand), low
    senior skew (`senior_share < 0.35`), fresh postings, and healthy pay transparency
    (`disclosure_share >= 0.40`).
  - `Competitive`: active multi-employer market (`relevant_count >= 30`, broad spread
    `top_5_employer_share < 0.60`), moderate seniority or mixed pay disclosure.
  - `Hard to fill`: intense demand or widespread employer competition, high seniority skew
    (`senior_share >= 0.50`), lingering/stale roles (`median_posting_age_days >= 20`),
    low pay disclosure (`disclosure_share < 0.25`), wide pay dispersion (`iqr/median > 0.5`),
    or very thin evidence (`relevant_count < 10`, in which case the reason MUST state the
    evidence is thin).
  - `hiring_outlook.reason` MUST be a single line citing at least TWO computed signals.
"""


def build_write_brief_messages(
    facts_sheet: dict[str, Any],
    *,
    verify_feedback: str | None = None,
) -> list[SystemMessage | HumanMessage]:
    """Build system and human messages for `write_brief`."""
    feedback_block = (
        f"\n\nPREVIOUS DRAFT FAILED NUMERIC GROUNDING CHECK:\n{verify_feedback}\n"
        "Fix every cited mismatch strictly using numbers and IDs from the facts sheet."
        if verify_feedback
        else ""
    )
    user_text = (
        f"Computed Facts Sheet:\n{json.dumps(facts_sheet, indent=2)}"
        f"{feedback_block}"
    )
    return [
        SystemMessage(content=WRITE_BRIEF_SYSTEM_PROMPT),
        HumanMessage(content=user_text),
    ]
