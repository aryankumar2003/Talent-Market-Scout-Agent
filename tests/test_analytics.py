"""Table-driven offline tests for deterministic analytics modules.

Purpose: Verifies deduplication, salary calculation and outlier exclusion, skill
normalization and once-per-posting counting, and confidence threshold scoring.
Inputs: Parameterized synthetic `Posting` and `PostingFacts` fixtures.
Outputs: Pytest pass/fail results with zero LLM or external API dependencies.
Why it exists: Guarantees numeric reliability across edge cases before integrating nodes.
"""

from __future__ import annotations

import pytest

from scout.analytics.confidence import (
    score_demand_confidence,
    score_salary_confidence,
    score_sample_confidence,
    score_skills_confidence,
)
from scout.analytics.dedupe import dedupe_postings
from scout.analytics.salary import compute_salary_stats
from scout.analytics.skills import aggregate_skills, normalize_skill, top_normalized_skills
from scout.schemas import ConfidenceTag, Posting, PostingFacts


def _posting(
    pid: str,
    *,
    title: str = "Data Analyst",
    company: str | None = "Acme",
    location: str | None = "Austin, TX",
    salary_min: float | None = None,
    salary_max: float | None = None,
    salary_is_predicted: bool = False,
) -> Posting:
    return Posting(
        id=pid,
        title=title,
        company=company,
        location=location,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=salary_is_predicted,
    )


@pytest.mark.parametrize(
    (
        "case_name",
        "country",
        "currency",
        "postings",
        "expected_disclosed",
        "expected_predicted",
        "expected_excluded",
        "expected_median",
        "expected_confidence",
    ),
    [
        (
            "no_salaries",
            "us",
            "USD",
            [_posting("1"), _posting("2")],
            0,
            0,
            0,
            None,
            "Low",
        ),
        (
            "all_predicted_salaries",
            "us",
            "USD",
            [
                _posting("1", salary_min=80_000, salary_max=100_000, salary_is_predicted=True)
                for _ in range(35)
            ],
            0,
            35,
            0,
            None,
            "Low",
        ),
        (
            "hourly_values_excluded_against_us_floor",
            "us",
            "USD",
            [
                _posting("1", salary_min=45, salary_max=55),  # hourly rate -> excluded
                _posting("2", salary_min=80_000, salary_max=100_000),  # midpoint 90k
                _posting("3", salary_min=100_000, salary_max=120_000),  # midpoint 110k
            ],
            2,
            0,
            1,
            100_000.0,
            "Low",
        ),
        (
            "single_extreme_outlier_excluded",
            "us",
            "USD",
            [
                _posting("1", salary_min=80_000, salary_max=80_000),
                _posting("2", salary_min=90_000, salary_max=90_000),
                _posting("3", salary_min=100_000, salary_max=100_000),
                _posting("4", salary_min=110_000, salary_max=110_000),
                _posting("5", salary_min=2_500_000, salary_max=2_500_000),  # > 10x median
            ],
            4,
            0,
            1,
            95_000.0,
            "Low",
        ),
        (
            "single_bound_only_and_india_floor",
            "in",
            "INR",
            [
                _posting("1", salary_min=50_000, salary_max=None),  # monthly-looking < 120k INR
                _posting("2", salary_min=1_200_000, salary_max=None),
            ],
            1,
            0,
            1,
            1_200_000.0,
            "Low",
        ),
    ],
)
def test_compute_salary_stats_cases(
    case_name: str,
    country: str,
    currency: str,
    postings: list[Posting],
    expected_disclosed: int,
    expected_predicted: int,
    expected_excluded: int,
    expected_median: float | None,
    expected_confidence: ConfidenceTag,
) -> None:
    summary = compute_salary_stats(postings, country=country, currency=currency)
    confidence = score_salary_confidence(
        summary.disclosed_count,
        summary.predicted_only_count,
        summary.iqr_over_median,
    )

    assert summary.currency == currency, case_name
    assert summary.disclosed_count == expected_disclosed, case_name
    assert summary.predicted_only_count == expected_predicted, case_name
    assert summary.excluded_non_annual_count == expected_excluded, case_name
    assert summary.median == expected_median, case_name
    assert confidence == expected_confidence, case_name


def test_compute_salary_stats_percentiles_and_stability() -> None:
    postings = [
        _posting(str(i), salary_min=90_000, salary_max=110_000)
        for i in range(15)
    ] + [
        _posting(str(i + 15), salary_min=100_000, salary_max=120_000)
        for i in range(15)
    ]

    summary = compute_salary_stats(postings, country="us", currency="USD")
    confidence = score_salary_confidence(
        summary.disclosed_count,
        summary.predicted_only_count,
        summary.iqr_over_median,
    )

    assert summary.disclosed_count == 30
    assert summary.p25 == 100_000.0
    assert summary.median == 105_000.0
    assert summary.p75 == 110_000.0
    assert summary.iqr_over_median is not None and summary.iqr_over_median < 0.5
    assert confidence == "High"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Postgres", "postgresql"),
        ("PostgreSQL!", "postgresql"),
        ("JS", "javascript"),
        ("JavaScript", "javascript"),
        ("k8s", "kubernetes"),
        ("C++", "c++"),
        ("C#", "c#"),
        ("Node.js", "node.js"),
        ("Scikit-Learn", "scikit-learn"),
        ("PowerBI", "power bi"),
        ("  SQL ", "sql"),
        ("---", ""),
    ],
)
def test_normalize_skill_variants(raw: str, expected: str) -> None:
    assert normalize_skill(raw) == expected


def test_aggregate_skills_counts_once_per_posting_and_applies_llm_hook() -> None:
    facts = [
        PostingFacts(
            id="1",
            relevant=True,
            raw_skills=["Postgres", "PostgreSQL", "SQL", "sql", "Amazon Web Services"],
        ),
        PostingFacts(
            id="2",
            relevant=True,
            raw_skills=["postgresql", "AWS", "PowerBI", "MS Excel"],
        ),
        PostingFacts(
            id="3",
            relevant=False,  # excluded from counts
            raw_skills=["Python", "SQL"],
        ),
    ]

    candidates = top_normalized_skills(facts, limit=80)
    assert "postgresql" in candidates
    assert "aws" in candidates

    # Simulate Phase 6 LLM cluster mapping unifying "excel" -> "spreadsheets"
    summary = aggregate_skills(facts, llm_clusters={"excel": "spreadsheets"}, top_n=10)
    counts_by_skill = {item.name: item.count for item in summary.top_skills}

    assert summary.relevant_analysed_count == 2
    assert counts_by_skill == {
        "aws": 2,
        "postgresql": 2,
        "power bi": 1,
        "spreadsheets": 1,
        "sql": 1,
    }
    assert summary.skill_evidence["postgresql"] == ["1", "2"]


@pytest.mark.parametrize(
    ("postings", "expected_ids", "expected_dropped"),
    [
        (
            [
                _posting("1", title="Data Analyst", company="Acme", location="Austin"),
                _posting("1", title="Data Analyst", company="Acme", location="Austin"),
                _posting("2", title="data analyst ", company="ACME.", location="Austin"),
                _posting("3", title="Data Analyst", company="Beta", location="Austin"),
            ],
            ["1", "3"],
            2,
        ),
    ],
)
def test_dedupe_postings(
    postings: list[Posting],
    expected_ids: list[str],
    expected_dropped: int,
) -> None:
    unique, dropped = dedupe_postings(postings)
    assert [p.id for p in unique] == expected_ids
    assert dropped == expected_dropped


@pytest.mark.parametrize(
    ("n", "is_stable", "predicted_only", "expected"),
    [
        (0, True, False, "Low"),
        (9, True, False, "Low"),
        (10, True, False, "Medium"),
        (29, True, False, "Medium"),
        (30, True, False, "High"),
        (30, False, False, "Medium"),
        (40, True, True, "Low"),
    ],
)
def test_confidence_thresholds(
    n: int,
    is_stable: bool,
    predicted_only: bool,
    expected: ConfidenceTag,
) -> None:
    assert (
        score_sample_confidence(n, is_stable=is_stable, predicted_only=predicted_only)
        == expected
    )
    assert score_demand_confidence(n, is_stable=is_stable) == (
        "High" if n >= 30 and is_stable else ("Medium" if n >= 10 else "Low")
    )
    assert score_skills_confidence(n, is_stable=is_stable) == (
        "High" if n >= 30 and is_stable else ("Medium" if n >= 10 else "Low")
    )
