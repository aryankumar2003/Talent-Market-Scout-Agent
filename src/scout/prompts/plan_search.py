"""Prompt for drafting the initial Adzuna search plan.

Input: `ResolvedRequest` (role_family, title_variants, country, where, seniority).
Output schema: `SearchPlanDraft` (`title_variants`, `max_days_old`, `target_postings`).
What it must not do:
- Must not alter `country` or `where` resolved at intake.
- Must not invent posting counts, salaries, or unsupported search filters.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from scout.schemas import ResolvedRequest

PLAN_SEARCH_SYSTEM_PROMPT = """Draft a focused job-search plan for Adzuna postings.

Rules:
- Propose 2 to 4 realistic, high-signal `title_variants` for the target role family.
- Keep `max_days_old` between 14 and 30 days by default (30 if unsure).
- Set `target_postings` between 50 and 120 (default 60) so analytics meet n >= 30 after
  deduplication and relevance filtering.
- Do not change the country or location string; only plan title variants, recency, and
  target volume.
"""


def build_plan_search_messages(
    resolved: ResolvedRequest,
) -> list[SystemMessage | HumanMessage]:
    """Build messages for `plan_search`."""
    return [
        SystemMessage(content=PLAN_SEARCH_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Resolved hiring request:\n"
                f"{resolved.model_dump_json(indent=2)}"
            )
        ),
    ]
