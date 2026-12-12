"""Prompt for the single post-fan-in skill clustering call.

Input: Up to ~80 top normalized skill strings collected across analysed postings.
Output schema: `SkillClusterMap` (`clusters: list[SkillClusterEntry]`).
What it must not do:
- Must not count postings or invent skill frequencies.
- Must not merge distinct technologies (e.g., do not merge "sql" into "python" or
  "power bi" into "tableau"); merge only true synonyms/abbreviations/spellings.
"""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

CLUSTER_SKILLS_SYSTEM_PROMPT = """Cluster synonymous skill strings into canonical names.

Rules:
- Merge only spelling variants, abbreviations, and true synonyms (e.g., "pg" ->
  "postgresql", "ms power bi" -> "power bi", "powerbi" -> "power bi").
- Keep distinct tools separate (e.g., "sql", "postgresql", "mysql", "python", "r",
  "tableau", "power bi" must remain distinct unless one is purely a spelling alias).
- Include entries only for skills that need remapping or explicit canonicalization;
  canonical names should be concise lowercase strings.
- Never invent skills not present in the input list.
"""


def build_cluster_skills_messages(
    candidate_skills: list[str],
) -> list[SystemMessage | HumanMessage]:
    """Build messages for the single post-fan-in skill clustering call."""
    return [
        SystemMessage(content=CLUSTER_SKILLS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Candidate normalized skills:\n"
                f"{json.dumps(candidate_skills, ensure_ascii=True)}"
            )
        ),
    ]
