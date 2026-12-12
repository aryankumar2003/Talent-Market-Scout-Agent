"""Prompt for cheap title-level relevance filtering before `route_enough`.

Input: Target `ResolvedRequest` (`role_family`, `title_variants`, `seniority`) and a batch
of candidate `(id, title, company)` rows.
Output schema: `RelevanceBatchOutput` (`relevant_ids: list[str]`).
What it must not do:
- Must not invent posting IDs that were not present in the input batch.
- Must not guess salary or skill fields here (full extraction runs in Phase 6).
"""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

from scout.schemas import Posting, ResolvedRequest

FILTER_RELEVANCE_SYSTEM_PROMPT = """Filter job postings for title-level relevance.

Rules:
- Return ONLY the `id` values of postings whose job title genuinely matches the target
  role family (including standard synonyms or adjacent phrasing).
- Exclude clearly unrelated roles (e.g., Sales Manager for a Data Analyst search, or
  Civil Engineer for a Software Engineer search).
- Only return IDs present in the input list; never invent or alter IDs.
"""


def build_filter_relevance_messages(
    resolved: ResolvedRequest,
    postings: list[Posting],
    *,
    ignore_seniority: bool = False,
) -> list[SystemMessage | HumanMessage]:
    """Build messages for a title-level relevance batch."""
    rows = [
        {
            "id": p.id,
            "title": p.title,
            "company": p.company or "",
        }
        for p in postings
    ]
    seniority_note = (
        "Ignore seniority mismatches (search was broadened)."
        if ignore_seniority or not resolved.seniority
        else f"Target seniority: {resolved.seniority} (keep clear matches; drop glaringly "
        "wrong levels like Intern/VP if incompatible)."
    )
    user_text = (
        f"Target role family: {resolved.role_family}\n"
        f"Accepted title variants: {', '.join(resolved.title_variants)}\n"
        f"{seniority_note}\n\n"
        f"Candidate postings:\n{json.dumps(rows, ensure_ascii=True)}"
    )
    return [
        SystemMessage(content=FILTER_RELEVANCE_SYSTEM_PROMPT),
        HumanMessage(content=user_text),
    ]
