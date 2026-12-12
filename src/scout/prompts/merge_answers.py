"""Prompt for folding user clarification answers back into a HiringRequest.

Input: Current `HiringRequest` and newly answered `ClarificationQA` pairs.
Output schema: `MergedRequestUpdate` (`updated_request: HiringRequest`, `assumptions: list[str]`).
What it must not do:
- Must not drop existing non-conflicting user constraints (seniority, remote, currency).
- Must not invent specific locations or specializations that the user did not state;
  if the user's answer is vague (e.g., "any" or "not sure"), keep it broad and record
  an explicit assumption note instead.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from scout.schemas import ClarificationQA, HiringRequest

MERGE_ANSWERS_SYSTEM_PROMPT = """Update a hiring request after asking clarifying questions.
Fold the user's answers into `updated_request` cleanly while preserving existing constraints.

Rules:
- Keep `role` and `location` concise and search-ready.
- Preserve `seniority`, `remote_preference`, and `currency` unless explicitly changed.
- If a user's answer is vague or delegates the choice (e.g., "any", "up to you"), record a
  concise note in `assumptions` rather than fabricating unstated preferences.
"""


def build_merge_answers_messages(
    request: HiringRequest,
    new_qa: list[ClarificationQA],
) -> list[SystemMessage | HumanMessage]:
    """Build system and human messages for `merge_answers`."""
    qa_block = "\n".join(f"- Q: {qa.question}\n  A: {qa.answer}" for qa in new_qa)
    user_text = (
        f"Current hiring request:\n{request.model_dump_json(indent=2)}\n\n"
        f"New user answers:\n{qa_block}"
    )
    return [
        SystemMessage(content=MERGE_ANSWERS_SYSTEM_PROMPT),
        HumanMessage(content=user_text),
    ]
