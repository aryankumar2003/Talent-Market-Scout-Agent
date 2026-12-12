"""Prompt for per-posting fact extraction inside parallel `extract_batch` workers.

Input: Target `role_family` and a batch (~40) of postings (`id`, `title`, `company`,
`location`, `description`).
Output schema: `BatchExtractionOutput` (`items: list[PostingFacts]`).
What it must not do:
- Must not compute aggregate counts, averages, or salary percentiles.
- Must not alter or invent posting IDs; return exactly one `PostingFacts` per input ID.
- Must not normalize or cluster skills heavily—extract skill names as written in text.
"""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

from scout.schemas import Posting

EXTRACT_BATCH_SYSTEM_PROMPT = """Extract structured facts for EVERY job posting in the input batch.

Rules:
- Return one `PostingFacts` entry per input posting using the exact `id` provided.
- `relevant`: true if the title and description match the target role family; false if
  clearly unrelated after reading the description.
- `raw_skills`: concise technical/domain skills explicitly mentioned in the posting, written
  as they appear (e.g., "SQL", "Postgres", "Power BI", "Python"). Do not invent skills.
- `seniority`: one of "junior", "mid", "senior", "lead", or "unspecified".
- `remote_flag`: one of "remote", "hybrid", "onsite", or "unspecified".
- Never omit input postings and never invent IDs outside the batch.
"""


def build_extract_batch_messages(
    role_family: str,
    postings: list[Posting],
) -> list[SystemMessage | HumanMessage]:
    """Build messages for one `extract_batch` worker call."""
    rows = [
        {
            "id": p.id,
            "title": p.title,
            "company": p.company or "",
            "location": p.location or "",
            "description": p.description,
        }
        for p in postings
    ]
    user_text = (
        f"Target role family: {role_family}\n"
        f"Batch size: {len(rows)}\n"
        f"Postings:\n{json.dumps(rows, ensure_ascii=True)}"
    )
    return [
        SystemMessage(content=EXTRACT_BATCH_SYSTEM_PROMPT),
        HumanMessage(content=user_text),
    ]
