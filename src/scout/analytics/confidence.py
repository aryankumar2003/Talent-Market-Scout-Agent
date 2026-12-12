"""Deterministic confidence scoring rules for market metrics.

Purpose: Assigns High / Medium / Low confidence tags from sample sizes and metric
stability so the brief never relies on subjective LLM confidence judgments.
Inputs: Posting counts, predicted-salary counts, and salary dispersion (IQR / median).
Outputs: `ConfidenceTag` ("High", "Medium", or "Low").
Why it exists: Makes confidence thresholds explicit, auditable, and consistent across runs.
"""

from __future__ import annotations

from scout.schemas import ConfidenceTag

# Sample size >= 30 provides enough observations for median and share estimates to
# stabilize rather than swinging sharply on a few postings.
HIGH_CONFIDENCE_MIN_N = 30

# Sample size >= 10 gives directional market signal; below 10 postings a single
# employer or extreme posting dominates the metric.
MEDIUM_CONFIDENCE_MIN_N = 10

# Salary IQR <= 50% of the median indicates postings cluster around a coherent pay band
# rather than spanning mixed seniority levels or unflagged pay periods.
STABLE_SALARY_IQR_RATIO = 0.50


def score_sample_confidence(
    n: int,
    *,
    is_stable: bool = True,
    predicted_only: bool = False,
) -> ConfidenceTag:
    """Assign High / Medium / Low confidence using fixed sample-size and stability rules."""
    if predicted_only or n < MEDIUM_CONFIDENCE_MIN_N:
        return "Low"
    if n >= HIGH_CONFIDENCE_MIN_N and is_stable:
        return "High"
    return "Medium"


def score_salary_confidence(
    disclosed_count: int,
    predicted_only_count: int,
    iqr_over_median: float | None,
) -> ConfidenceTag:
    """Score salary confidence; predicted-only or sparse disclosed pay always yields Low."""
    if disclosed_count == 0:
        return "Low"
    is_stable = iqr_over_median is not None and iqr_over_median <= STABLE_SALARY_IQR_RATIO
    return score_sample_confidence(
        disclosed_count,
        is_stable=is_stable,
        predicted_only=(disclosed_count == 0 and predicted_only_count > 0),
    )


def score_demand_confidence(
    relevant_count: int,
    *,
    is_stable: bool = True,
) -> ConfidenceTag:
    """Score demand/volume confidence from the number of relevant postings."""
    return score_sample_confidence(relevant_count, is_stable=is_stable)


def score_skills_confidence(
    analysed_relevant_count: int,
    *,
    is_stable: bool = True,
) -> ConfidenceTag:
    """Score skills confidence from the number of relevant postings analysed."""
    return score_sample_confidence(analysed_relevant_count, is_stable=is_stable)
