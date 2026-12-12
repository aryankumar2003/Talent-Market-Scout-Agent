"""Deterministic compensation analytics for job postings.

Purpose: Computes annual salary statistics (P25, median, P75, IQR/median) in one
local currency while separating disclosed pay from predicted estimates and excluding
non-annual or extreme outlier values.
Inputs: Relevant `Posting` objects, Adzuna country code, and output currency code.
Outputs: `SalarySummary` with percentile metrics, exclusion counts, and evidence IDs.
Why it exists: Guarantees every compensation figure in the brief is reproducible and
free from LLM arithmetic errors or hourly/outlier distortion.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from scout.schemas import Posting

# Minimum plausible full-time annual salary per Adzuna country code (local currency).
# Values below these floors (e.g., hourly rates like $35 or monthly figures) are
# excluded as non-annual so they do not pull down annual salary percentiles.
COUNTRY_ANNUAL_SALARY_FLOOR: dict[str, float] = {
    "au": 25_000.0,
    "ca": 20_000.0,
    "ch": 30_000.0,
    "de": 18_000.0,
    "fr": 18_000.0,
    "gb": 12_000.0,
    "in": 120_000.0,
    "nl": 18_000.0,
    "nz": 22_000.0,
    "sg": 18_000.0,
    "us": 15_000.0,
}

DEFAULT_ANNUAL_SALARY_FLOOR = 10_000.0

# Any disclosed salary above 10x the median of the remaining disclosed salaries is
# treated as a data-entry or period-unit error (e.g., extra trailing zeros) and excluded.
OUTLIER_MEDIAN_MULTIPLIER = 10.0


@dataclass(frozen=True)
class SalarySummary:
    """Computed annual salary metrics and evidence counts for relevant postings."""

    currency: str
    disclosed_count: int
    predicted_only_count: int
    excluded_non_annual_count: int
    disclosure_share: float
    p25: float | None
    median: float | None
    p75: float | None
    iqr_over_median: float | None
    evidence_ids: list[str]


def get_annual_salary_floor(
    country: str,
    floors: Mapping[str, float] | None = None,
) -> float:
    """Return the configured annual salary floor for the given country code."""
    table = floors if floors is not None else COUNTRY_ANNUAL_SALARY_FLOOR
    return float(table.get(country.lower(), DEFAULT_ANNUAL_SALARY_FLOOR))


def posting_midpoint(posting: Posting) -> float | None:
    """Compute the midpoint of salary_min and salary_max (or single endpoint if only one exists)."""
    bounds = [
        float(val)
        for val in (posting.salary_min, posting.salary_max)
        if val is not None and val > 0
    ]
    if not bounds:
        return None
    return sum(bounds) / len(bounds)


def compute_salary_stats(
    postings: Iterable[Posting],
    country: str,
    currency: str,
    *,
    floors: Mapping[str, float] | None = None,
) -> SalarySummary:
    """Compute deterministic annual salary percentiles from disclosed postings."""
    posting_list = list(postings)
    total_relevant = len(posting_list)
    floor = get_annual_salary_floor(country, floors)

    predicted_only_count = 0
    excluded_non_annual_count = 0
    candidates: list[tuple[str, float]] = []

    for posting in posting_list:
        midpoint = posting_midpoint(posting)
        if midpoint is None:
            continue
        if posting.salary_is_predicted:
            predicted_only_count += 1
            continue
        if midpoint < floor:
            excluded_non_annual_count += 1
            continue
        candidates.append((posting.id, midpoint))

    kept: list[tuple[str, float]] = []
    if len(candidates) <= 1:
        kept = candidates
    else:
        for idx, (pid, value) in enumerate(candidates):
            rest = [val for j, (_, val) in enumerate(candidates) if j != idx]
            rest_median = statistics.median(rest)
            if rest_median > 0 and value > OUTLIER_MEDIAN_MULTIPLIER * rest_median:
                excluded_non_annual_count += 1
                continue
            kept.append((pid, value))

    disclosed_count = len(kept)
    disclosure_share = (
        round(disclosed_count / total_relevant, 4) if total_relevant > 0 else 0.0
    )
    evidence_ids = [pid for pid, _ in kept]
    values = sorted(val for _, val in kept)

    if not values:
        p25 = median = p75 = iqr_over_median = None
    elif len(values) == 1:
        single = round(values[0], 2)
        p25 = median = p75 = single
        iqr_over_median = 0.0
    else:
        q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
        p25 = round(q1, 2)
        median = round(q2, 2)
        p75 = round(q3, 2)
        iqr_over_median = round((q3 - q1) / q2, 4) if q2 > 0 else None

    return SalarySummary(
        currency=currency.upper(),
        disclosed_count=disclosed_count,
        predicted_only_count=predicted_only_count,
        excluded_non_annual_count=excluded_non_annual_count,
        disclosure_share=disclosure_share,
        p25=p25,
        median=median,
        p75=p75,
        iqr_over_median=iqr_over_median,
        evidence_ids=evidence_ids,
    )
