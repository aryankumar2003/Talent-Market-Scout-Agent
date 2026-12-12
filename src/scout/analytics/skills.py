"""Deterministic skill normalization and frequency counting.

Purpose: Normalizes raw skill strings, applies a seed alias table and optional LLM
cluster map, and counts each canonical skill at most once per relevant posting.
Inputs: `PostingFacts` records and an optional `llm_clusters` mapping (Phase 6 hook).
Outputs: Top normalized skill candidates and ranked `SkillCount` summaries with evidence IDs.
Why it exists: Prevents duplicate within-posting mentions and spelling variants like
"Postgres" vs. "PostgreSQL" from skewing skill rankings.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from scout.schemas import PostingFacts, SkillCount

# Seed canonical aliases applied deterministically before any LLM clustering pass.
SEED_SKILL_ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "postgre sql": "postgresql",
    "js": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "k8s": "kubernetes",
    "kubernetes": "kubernetes",
    "py": "python",
    "python": "python",
    "python3": "python",
    "c++": "c++",
    "cpp": "c++",
    "c#": "c#",
    "csharp": "c#",
    ".net": ".net",
    "dotnet": ".net",
    "node": "node.js",
    "nodejs": "node.js",
    "node.js": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "react": "react",
    "vuejs": "vue.js",
    "vue.js": "vue.js",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "powerbi": "power bi",
    "power bi": "power bi",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "amazon web services": "aws",
    "aws": "aws",
    "ml": "machine learning",
    "machine learning": "machine learning",
    "ai": "artificial intelligence",
    "ci cd": "ci/cd",
    "ci/cd": "ci/cd",
}


@dataclass(frozen=True)
class SkillSummary:
    """Aggregated canonical skill counts and evidence posting IDs."""

    top_skills: list[SkillCount]
    skill_evidence: dict[str, list[str]]
    relevant_analysed_count: int


def normalize_skill(raw: str) -> str:
    """Normalize a raw skill name while preserving symbolic tech names like C++ and C#."""
    cleaned = raw.strip().lower()
    if not cleaned:
        return ""

    # Strip wrapping punctuation while keeping meaningful +, #, and . symbols intact.
    edge_trimmed = re.sub(r"^[\s,;:\"'()\[\]{}!?]+|[\s,;:\"'()\[\]{}!?]+$", "", cleaned)
    collapsed = re.sub(r"\s+", " ", edge_trimmed)
    if collapsed in SEED_SKILL_ALIASES:
        return SEED_SKILL_ALIASES[collapsed]

    # Strip remaining internal punctuation (hyphens, slashes, dots) for general matching.
    alnum_spaced = re.sub(r"[^a-z0-9+#]+", " ", collapsed)
    normalized = re.sub(r"\s+", " ", alnum_spaced).strip()
    if not normalized:
        return ""
    return SEED_SKILL_ALIASES.get(normalized, normalized)


def canonicalize_skill(
    raw: str,
    llm_clusters: Mapping[str, str] | None = None,
) -> str:
    """Normalize a raw skill and apply an optional Phase 6 LLM cluster mapping."""
    base = normalize_skill(raw)
    if not base:
        return ""
    if llm_clusters:
        mapped = llm_clusters.get(base)
        if mapped:
            mapped_norm = normalize_skill(mapped)
            if mapped_norm:
                return mapped_norm
    return base


def top_normalized_skills(
    facts_list: Iterable[PostingFacts],
    limit: int = 80,
) -> list[str]:
    """Return top normalized skill names for the Phase 6 LLM clustering call.

    Each skill is counted at most once per relevant posting so repeated mentions in a
    single job description do not inflate candidate priority.
    """
    counts: Counter[str] = Counter()
    for facts in facts_list:
        if not facts.relevant:
            continue
        seen = {normalize_skill(raw) for raw in facts.raw_skills}
        seen.discard("")
        for skill in seen:
            counts[skill] += 1

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [skill for skill, _ in ranked[:limit]]


def aggregate_skills(
    facts_list: Iterable[PostingFacts],
    llm_clusters: Mapping[str, str] | None = None,
    *,
    top_n: int = 20,
) -> SkillSummary:
    """Count canonical skills once per relevant posting and return top N with evidence IDs."""
    counts: Counter[str] = Counter()
    evidence: dict[str, list[str]] = defaultdict(list)
    relevant_analysed_count = 0

    for facts in facts_list:
        if not facts.relevant:
            continue
        relevant_analysed_count += 1
        seen = {canonicalize_skill(raw, llm_clusters) for raw in facts.raw_skills}
        seen.discard("")
        for skill in sorted(seen):
            counts[skill] += 1
            evidence[skill].append(facts.id)

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top_n]
    top_skills = [
        SkillCount(
            name=name,
            count=count,
            share=round(count / relevant_analysed_count, 4)
            if relevant_analysed_count > 0
            else 0.0,
        )
        for name, count in ranked
    ]

    return SkillSummary(
        top_skills=top_skills,
        skill_evidence={item.name: evidence[item.name] for item in top_skills},
        relevant_analysed_count=relevant_analysed_count,
    )
