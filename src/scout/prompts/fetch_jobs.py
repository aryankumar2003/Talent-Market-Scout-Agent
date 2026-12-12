"""Prompt guiding the bounded `search_jobs` tool-calling fetch agent.

Input: `SearchPlan` (title_variants, country, where, max_days_old, target_postings),
already-fetched posting count, and remaining tool-call budget (<= 8 calls per round).
Output schema: Tool calls to `search_jobs(what, where, page, max_days_old)` followed by
a brief completion message when done.
What it must not do:
- Must not exceed the tool-call budget or page past page 6 for any variant.
- Must not invent postings or salaries; use only `search_jobs` tool outputs.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from scout.schemas import SearchPlan

FETCH_JOBS_SYSTEM_PROMPT = """You are gathering real job postings via the `search_jobs` tool.

Rules:
- Use the `title_variants`, `where`, and `max_days_old` from the SearchPlan.
- Start with page=1 across the top title variants; paginate (page=2, 3, ...) only while
  `total_available` indicates more postings exist and `new_after_dedupe > 0`.
- Stop once accumulated postings reach `target_postings`, or when variants are exhausted,
  or when you approach the tool-call cap (8 calls per round).
- Never exceed page 6 for a single variant.
- If a tool call returns `error:`, do not retry indefinitely—try another variant or stop.
"""


def build_fetch_jobs_messages(
    plan: SearchPlan,
    *,
    existing_count: int,
    max_calls: int,
    retry_count: int,
) -> list[SystemMessage | HumanMessage]:
    """Build initial round messages for the bounded `fetch` tool-calling loop."""
    user_text = (
        f"Search plan (round retry_count={retry_count}):\n"
        f"{plan.model_dump_json(indent=2)}\n\n"
        f"Already collected postings: {existing_count}\n"
        f"Hard tool-call cap for this round: {max_calls}\n"
        "Call `search_jobs` now to gather postings."
    )
    return [
        SystemMessage(content=FETCH_JOBS_SYSTEM_PROMPT),
        HumanMessage(content=user_text),
    ]
