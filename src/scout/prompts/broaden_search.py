"""Prompts for proposing search broadenings (title synonyms and wider locations).

Input: Current `SearchPlan`, `ResolvedRequest`, and `relevant_count`.
Output schema: `BroadenTitlesProposal` (retry 1) or `BroadenLocationProposal` (retry 2).
What it must not do:
- Retry 1 must not widen location yet or invent unrelated job families.
- Retry 2 must stay inside the same Adzuna `country` and never change `country`.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from scout.schemas import ResolvedRequest, SearchPlan

BROADEN_TITLES_SYSTEM_PROMPT = """Propose broader title synonyms for retry 1 of a job search.

Rules:
- Propose 2 to 4 adjacent, realistic job titles in the same role family that employers
  commonly post on job boards (different from the existing `title_variants`).
- Stay relevant to the core role; do not jump to unrelated professions.
"""

BROADEN_LOCATION_SYSTEM_PROMPT = """Widen the `where` location string for retry 2 of a job search.

Rules:
- Move one step broader geographically while staying strictly inside `country`:
  city -> metro/state/region, or region -> country name.
- Example: "Austin, TX" (us) -> "Texas"; "Texas" (us) -> "United States";
  "Bangalore" (in) -> "Karnataka"; "Karnataka" (in) -> "India".
- Return a concise `wider_where` string suitable for Adzuna's `where` parameter.
"""


def build_broaden_titles_messages(
    plan: SearchPlan,
    resolved: ResolvedRequest,
    relevant_count: int,
) -> list[SystemMessage | HumanMessage]:
    """Build messages proposing extra title variants for broaden retry 1."""
    user_text = (
        f"Role family: {resolved.role_family}\n"
        f"Current title_variants: {plan.title_variants}\n"
        f"Current relevant postings found: {relevant_count}\n"
        "Propose broader adjacent title synonyms."
    )
    return [
        SystemMessage(content=BROADEN_TITLES_SYSTEM_PROMPT),
        HumanMessage(content=user_text),
    ]


def build_broaden_location_messages(
    plan: SearchPlan,
    resolved: ResolvedRequest,
    relevant_count: int,
) -> list[SystemMessage | HumanMessage]:
    """Build messages proposing a wider `where` location for broaden retry 2."""
    user_text = (
        f"Country code: {plan.country}\n"
        f"Current where: {plan.where}\n"
        f"Role family: {resolved.role_family}\n"
        f"Current relevant postings found: {relevant_count}\n"
        "Propose the next broader `wider_where` string inside the same country."
    )
    return [
        SystemMessage(content=BROADEN_LOCATION_SYSTEM_PROMPT),
        HumanMessage(content=user_text),
    ]
