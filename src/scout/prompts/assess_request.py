"""Prompt for evaluating whether a hiring request is operationally clear.

Input: `HiringRequest` fields (role, location, optional seniority/remote/currency),
supported Adzuna country codes, and prior `ClarificationQA` turns.
Output schema: `IntakeAssessment` (`is_clear`, `ambiguities`, up to 3 `questions`,
and `resolved: ResolvedRequest | None`).
What it must not do:
- Must not ask more than 3 questions or ask about optional fields already supplied.
- Must not invent or select an unsupported Adzuna country code.
- Must not fabricate job counts, salaries, or market conclusions during intake.
"""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import SUPPORTED_ADZUNA_COUNTRIES
from scout.schemas import COUNTRY_TO_CURRENCY, ClarificationQA, HiringRequest

ASSESS_REQUEST_SYSTEM_PROMPT = f"""You are the intake analyst for a Talent Market Scout Agent.
Decide whether a hiring request is operationally clear enough to search Adzuna postings.

Operational definition of "clear" (BOTH conditions must hold):
1. Role maps cleanly to ONE job title family (e.g., "Data Analyst", "Backend Engineer").
   - Unclear role examples: "Engineer" (software vs. civil vs. mechanical), "Manager".
2. Location resolves to ONE supported Adzuna country code AND a specific `where` string.
   - Supported Adzuna countries: {", ".join(sorted(SUPPORTED_ADZUNA_COUNTRIES))}.
   - Country-to-currency table: {json.dumps(COUNTRY_TO_CURRENCY, sort_keys=True)}.
   - Unclear location examples: "Texas" (state vs. Austin/Dallas/Houston), "Europe", "Remote".
   - Clear location examples: "Bangalore" -> country="in", where="Bangalore", currency="INR";
     "Austin, TX" -> country="us", where="Austin, TX", currency="USD".

Output rules:
- If BOTH conditions hold: set `is_clear=true`, `ambiguities=[]`, `questions=[]`, and
  populate `resolved` (`role_family`, 2-4 `title_variants`, `country`, `where`, local
  `currency` from the table above, `requested_currency`, `seniority`, `remote_preference`).
- If EITHER condition is ambiguous or unsupported: set `is_clear=false`, list the
  `ambiguities`, provide 1 to 3 concise `questions`, and set `resolved=null`.
- Never ask more than 3 questions.
- Never invent unsupported country codes or fabricate job market numbers.
"""


def build_assess_request_messages(
    request: HiringRequest,
    clarifications: list[ClarificationQA] | None = None,
    *,
    force_resolve: bool = False,
) -> list[SystemMessage | HumanMessage]:
    """Build system and human messages for `assess_request`."""
    history_lines = (
        "\n".join(f"- Q: {qa.question}\n  A: {qa.answer}" for qa in clarifications)
        if clarifications
        else "None yet."
    )
    force_note = (
        "\nIMPORTANT: Maximum clarification rounds have been reached. "
        "Choose the most reasonable mainstream interpretation for any remaining ambiguity, "
        "set `is_clear=true` (unless the country itself is unsupported), and populate `resolved`."
        if force_resolve
        else ""
    )
    user_text = (
        f"Hiring request:\n{request.model_dump_json(indent=2)}\n\n"
        f"Prior clarifications:\n{history_lines}"
        f"{force_note}"
    )
    return [
        SystemMessage(content=ASSESS_REQUEST_SYSTEM_PROMPT),
        HumanMessage(content=user_text),
    ]
