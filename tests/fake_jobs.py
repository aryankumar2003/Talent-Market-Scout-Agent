"""Fake jobs client and deterministic fixtures for offline tests.

Purpose: Implements the `JobsClient` protocol with canned scenarios covering high
volume (500+), niche results, missing/hourly salaries, transient 429s, and persistent
failures.
Inputs: Scenario name and standard `JobsClient.search` parameters.
Outputs: `JobsSearchResult` pages or `AdzunaError` for failure scenarios.
Why it exists: Enables full end-to-end testing of search, retry, analytics, and graph
flows without consuming live Adzuna API quota.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_none

from scout.schemas import AdzunaSearchResponseRaw, Posting
from scout.tools.adzuna import RESULTS_PER_PAGE, AdzunaError, JobsSearchResult

FixtureScenario = Literal[
    "500_plus",
    "niche",
    "zero",
    "no_salary",
    "hourly_values",
    "rate_limit_then_success",
    "persistent_failure",
    "real_sample",
]

REAL_SAMPLE_PATH = Path(__file__).parent / "fixtures" / "adzuna_real_sample.json"


class _FakeRateLimitError(AdzunaError):
    """Simulated HTTP 429 error retried inside the fake rate-limit scenario."""


class FakeJobsClient:
    """In-memory `JobsClient` simulating Adzuna pagination, salary quirks, and failures."""

    def __init__(
        self,
        scenario: FixtureScenario = "500_plus",
        *,
        fail_attempts: int = 2,
        niche_count: int = 3,
    ) -> None:
        self.scenario = scenario
        self.fail_attempts = fail_attempts
        self.niche_count = niche_count
        self.calls: list[dict[str, object]] = []
        self._attempt_counter = 0

    def search(
        self,
        *,
        country: str,
        what: str,
        where: str | None = None,
        page: int = 1,
        max_days_old: int | None = None,
        results_per_page: int = RESULTS_PER_PAGE,
    ) -> JobsSearchResult:
        self.calls.append(
            {
                "country": country,
                "what": what,
                "where": where,
                "page": page,
                "max_days_old": max_days_old,
                "results_per_page": results_per_page,
            }
        )

        if self.scenario == "persistent_failure":
            raise AdzunaError("Adzuna transient HTTP 503.")

        if self.scenario == "rate_limit_then_success":
            return self._run_rate_limit_scenario(country=country, what=what, where=where)

        if self.scenario == "real_sample":
            raw = json.loads(REAL_SAMPLE_PATH.read_text(encoding="utf-8"))
            parsed = AdzunaSearchResponseRaw.model_validate(raw)
            postings = [Posting.from_adzuna(item, country=country) for item in parsed.results]
            start = (page - 1) * results_per_page
            return JobsSearchResult(
                total_available=parsed.count,
                postings=postings[start : start + results_per_page],
            )

        dataset = self._build_dataset(country=country, what=what, where=where)
        start = (page - 1) * results_per_page
        page_items = dataset[start : start + results_per_page]
        return JobsSearchResult(total_available=len(dataset), postings=page_items)

    def _run_rate_limit_scenario(
        self,
        *,
        country: str,
        what: str,
        where: str | None,
    ) -> JobsSearchResult:
        def _try_once() -> JobsSearchResult:
            self._attempt_counter += 1
            if self._attempt_counter <= self.fail_attempts:
                raise _FakeRateLimitError("Adzuna transient HTTP 429.")
            postings = self._generate_postings(
                total=5,
                country=country,
                what=what,
                where=where,
                salary_mode="annual",
            )
            return JobsSearchResult(total_available=5, postings=postings)

        retrying = Retrying(
            stop=stop_after_attempt(self.fail_attempts + 2),
            wait=wait_none(),
            retry=retry_if_exception_type(_FakeRateLimitError),
            reraise=True,
        )
        return retrying(_try_once)

    def _build_dataset(
        self,
        *,
        country: str,
        what: str,
        where: str | None,
    ) -> list[Posting]:
        if self.scenario == "500_plus":
            return self._generate_postings(
                total=520,
                country=country,
                what=what,
                where=where,
                salary_mode="annual",
            )
        if self.scenario == "niche":
            return self._generate_postings(
                total=self.niche_count,
                country=country,
                what=what,
                where=where,
                salary_mode="annual",
            )
        if self.scenario == "zero":
            return []
        if self.scenario == "no_salary":
            return self._generate_postings(
                total=25,
                country=country,
                what=what,
                where=where,
                salary_mode="none",
            )
        if self.scenario == "hourly_values":
            return self._generate_postings(
                total=20,
                country=country,
                what=what,
                where=where,
                salary_mode="hourly",
            )
        raise ValueError(f"Unsupported FakeJobsClient scenario: {self.scenario}")

    def _generate_postings(
        self,
        *,
        total: int,
        country: str,
        what: str,
        where: str | None,
        salary_mode: Literal["annual", "none", "hourly"],
    ) -> list[Posting]:
        base_time = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
        employers = ["Northstar Analytics", "Helios Tech", "Meridian Data", "Apex Labs", "Vanguard"]
        skills_pool = ["SQL", "Python", "PostgreSQL", "Tableau", "Power BI", "AWS"]
        currency = "INR" if country.lower() == "in" else "USD"
        loc = where or ("Bangalore, Karnataka" if country.lower() == "in" else "Austin, TX")

        items: list[Posting] = []
        for idx in range(total):
            s_min: float | None = None
            s_max: float | None = None
            predicted = False

            if salary_mode == "annual":
                if idx % 3 != 0:
                    base = 900_000.0 if currency == "INR" else 90_000.0
                    step = 50_000.0 if currency == "INR" else 5_000.0
                    s_min = base + (idx % 6) * step
                    s_max = s_min + (200_000.0 if currency == "INR" else 20_000.0)
                    predicted = idx % 5 == 0
            elif salary_mode == "hourly":
                s_min = 35.0 + (idx % 10)
                s_max = 50.0 + (idx % 10)

            s1 = skills_pool[idx % len(skills_pool)]
            s2 = skills_pool[(idx + 1) % len(skills_pool)]
            items.append(
                Posting(
                    id=f"fake-{salary_mode}-{idx + 1}",
                    title=f"{what} ({idx + 1})",
                    company=employers[idx % len(employers)],
                    location=loc,
                    description=(
                        f"Hiring a {what} in {loc}. Core skills: {s1}, {s2}. "
                        "Partner with product and engineering teams."
                    ),
                    created=base_time - timedelta(days=idx % 25),
                    salary_min=s_min,
                    salary_max=s_max,
                    salary_is_predicted=predicted,
                    currency=currency,
                )
            )
        return items
