"""Deterministic job posting deduplication utilities.

Purpose: Normalizes posting signatures and removes duplicate job postings by ID and
by normalized (title, company, location) keys.
Inputs: Existing posting maps and incoming `Posting` collections.
Outputs: Deduplicated posting collections and duplicate counts.
Why it exists: Keeps deduplication pure, testable, and shared across `ScoutState`
reducers and analytics without duplicating logic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from scout.schemas import Posting


def normalize_dedupe_text(value: str | None) -> str:
    """Lowercase and collapse non-alphanumeric characters for dedupe key matching."""
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def posting_signature(posting: Posting) -> tuple[str, str, str] | None:
    """Build a normalized (title, company, location) signature for duplicate detection.

    Returns None when both company and location are absent so unrelated anonymous
    postings sharing only a generic title are not collapsed together.
    """
    title = normalize_dedupe_text(posting.title)
    company = normalize_dedupe_text(posting.company)
    location = normalize_dedupe_text(posting.location)
    if not title or (not company and not location):
        return None
    return (title, company, location)


def merge_postings(
    existing: dict[str, Posting] | None,
    incoming: dict[str, Posting] | list[Posting] | None,
) -> dict[str, Posting]:
    """Merge incoming postings into state while deduplicating by ID and signature.

    Deduplication order:
    1. Exact posting ID match against already-stored postings.
    2. Normalized (title, company, location) signature match to drop reposts across IDs.
    """
    merged: dict[str, Posting] = dict(existing or {})
    seen_signatures: set[tuple[str, str, str]] = set()
    for posting in merged.values():
        sig = posting_signature(posting)
        if sig is not None:
            seen_signatures.add(sig)

    if not incoming:
        return merged

    items = incoming.values() if isinstance(incoming, dict) else incoming
    for posting in items:
        if posting.id in merged:
            continue
        sig = posting_signature(posting)
        if sig is not None and sig in seen_signatures:
            continue
        merged[posting.id] = posting
        if sig is not None:
            seen_signatures.add(sig)

    return merged


def dedupe_postings(postings: Iterable[Posting]) -> tuple[list[Posting], int]:
    """Deduplicate an iterable of postings, returning (unique_postings, dropped_count)."""
    raw_list = list(postings)
    merged = merge_postings(None, raw_list)
    unique = list(merged.values())
    return unique, len(raw_list) - len(unique)
