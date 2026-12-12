"""Adzuna job search API client and LangChain tool wrapper.

Purpose: Fetches real job postings from the Adzuna job search endpoint with timeouts,
exponential backoff retries, SHA-256 disk caching, offline replay mode, and a
`content_and_artifact` LangChain `@tool`.
Inputs: Search parameters (`country`, `what`, `where`, `page`, `max_days_old`) and
Adzuna API credentials from `Settings`.
Outputs: `JobsSearchResult` from `AdzunaClient.search`, or `(summary, artifact)` pairs
from `search_jobs`.
Why it exists: Isolates external HTTP transport, secret scrubbing, and rate-limit
resilience away from graph nodes and deterministic analytics.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Protocol

import httpx
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field
from tenacity import (
    RetryError,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tenacity.wait import wait_base

from scout.analytics.dedupe import posting_signature
from scout.schemas import AdzunaSearchResponseRaw, Posting

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
MAX_PAGES_PER_VARIANT = 6
RESULTS_PER_PAGE = 50


class AdzunaError(RuntimeError):
    """Sanitized error raised when an Adzuna search fails or misses in replay mode."""


class _RetryableAdzunaError(AdzunaError):
    """Internal marker for transient 429, 5xx, or timeout errors retried by tenacity."""


class JobsSearchResult(BaseModel):
    """Normalized search page returned by any `JobsClient` implementation."""

    total_available: int = 0
    postings: list[Posting] = Field(default_factory=list)
    from_cache: bool = False


class JobsClient(Protocol):
    """Minimal interface implemented by both `AdzunaClient` and `FakeJobsClient`."""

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
        """Fetch one page of job postings matching the query."""
        ...


def _sanitize_error_text(
    message: str,
    app_id: str | None = None,
    app_key: str | None = None,
) -> str:
    """Redact Adzuna credentials and query parameters from error messages."""
    cleaned = re.sub(r"(app_id|app_key)=[^&\s'\"]+", r"\1=REDACTED", message)
    if app_id:
        cleaned = cleaned.replace(app_id, "REDACTED")
    if app_key:
        cleaned = cleaned.replace(app_key, "REDACTED")
    return cleaned


def _scrub_raw_payload(payload: dict[str, Any], app_id: str | None) -> dict[str, Any]:
    """Strip `utm_source` (which echoes `app_id`) from cached Adzuna response payloads."""
    if not app_id or "results" not in payload or not isinstance(payload["results"], list):
        return payload
    scrubbed = dict(payload)
    cleaned_results: list[Any] = []
    for item in payload["results"]:
        if isinstance(item, dict) and isinstance(item.get("redirect_url"), str):
            item_copy = dict(item)
            item_copy["redirect_url"] = re.sub(
                r"([?&])utm_source=[^&]+",
                r"\1utm_source=REDACTED",
                item_copy["redirect_url"],
            )
            cleaned_results.append(item_copy)
        else:
            cleaned_results.append(item)
    scrubbed["results"] = cleaned_results
    return scrubbed


class AdzunaClient:
    """Resilient Adzuna search client with disk cache, replay mode, and backoff."""

    def __init__(
        self,
        *,
        app_id: str | None = None,
        app_key: str | None = None,
        cache_dir: Path | str | None = None,
        replay_only: bool = False,
        timeout: float = 10.0,
        max_attempts: int = 4,
        retry_wait: wait_base | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.app_id = app_id
        self.app_key = app_key
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.replay_only = replay_only
        self.timeout = timeout
        self.max_attempts = max(1, max_attempts)
        self.retry_wait = (
            retry_wait
            if retry_wait is not None
            else wait_exponential(multiplier=0.5, min=0.5, max=8.0)
        )
        self._http_client = http_client

    def _cache_path(
        self,
        *,
        country: str,
        what: str,
        where: str | None,
        page: int,
        max_days_old: int | None,
        results_per_page: int,
    ) -> Path | None:
        if self.cache_dir is None:
            return None
        key_payload = {
            "country": country.lower(),
            "what": what.strip(),
            "where": where.strip() if where else None,
            "page": page,
            "max_days_old": max_days_old,
            "results_per_page": results_per_page,
        }
        digest = hashlib.sha256(
            json.dumps(key_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{digest}.json"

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
        """Query Adzuna job search (or local cache) and return normalized `Posting` objects."""
        country_code = country.lower().strip()
        cache_file = self._cache_path(
            country=country_code,
            what=what,
            where=where,
            page=page,
            max_days_old=max_days_old,
            results_per_page=results_per_page,
        )

        if cache_file is not None and cache_file.exists():
            raw_data = json.loads(cache_file.read_text(encoding="utf-8"))
            return self._parse_response(raw_data, country=country_code, from_cache=True)

        if self.replay_only:
            raise AdzunaError(
                f"Replay cache miss for country={country_code}, what={what!r}, "
                f"where={where!r}, page={page}."
            )

        if not self.app_id or not self.app_key:
            raise AdzunaError(
                "Missing Adzuna credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY)."
            )

        params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": what,
            "results_per_page": results_per_page,
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        if max_days_old is not None:
            params["max_days_old"] = max_days_old

        url = f"{ADZUNA_BASE_URL}/{country_code}/search/{page}"
        raw_data = self._fetch_with_retries(url, params)

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            scrubbed = _scrub_raw_payload(raw_data, self.app_id)
            cache_file.write_text(json.dumps(scrubbed, indent=2), encoding="utf-8")

        return self._parse_response(raw_data, country=country_code, from_cache=False)

    def _fetch_with_retries(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        retrying = Retrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=self.retry_wait,
            retry=retry_if_exception_type(_RetryableAdzunaError),
            reraise=False,
        )
        try:
            for attempt in retrying:
                with attempt:
                    return self._single_request(url, params)
        except RetryError as exc:
            last_exc = exc.last_attempt.exception()
            if isinstance(last_exc, AdzunaError):
                raise AdzunaError(str(last_exc)) from None
            raise AdzunaError("Adzuna request failed after retries.") from None
        raise AdzunaError("Adzuna request failed unexpectedly.")

    def _single_request(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        client = self._http_client
        owns_client = client is None
        if client is None:
            client = httpx.Client(
                timeout=httpx.Timeout(self.timeout, connect=min(5.0, self.timeout))
            )

        try:
            response = client.get(url, params=params)
        except httpx.TimeoutException as exc:
            msg = _sanitize_error_text(str(exc), self.app_id, self.app_key)
            raise _RetryableAdzunaError(f"Adzuna request timed out: {msg}") from None
        except httpx.HTTPError as exc:
            msg = _sanitize_error_text(str(exc), self.app_id, self.app_key)
            raise _RetryableAdzunaError(f"Adzuna transport error: {msg}") from None
        finally:
            if owns_client:
                client.close()

        if response.status_code == 429 or response.status_code >= 500:
            raise _RetryableAdzunaError(
                f"Adzuna transient HTTP {response.status_code}."
            )
        if response.status_code >= 400:
            raise AdzunaError(f"Adzuna HTTP {response.status_code} error.")

        try:
            data = response.json()
        except ValueError:
            raise AdzunaError("Adzuna returned invalid JSON.") from None

        if not isinstance(data, dict):
            raise AdzunaError("Adzuna returned an unexpected non-object payload.")
        return data

    def _parse_response(
        self,
        raw_data: dict[str, Any],
        *,
        country: str,
        from_cache: bool,
    ) -> JobsSearchResult:
        parsed = AdzunaSearchResponseRaw.model_validate(raw_data)
        postings = [Posting.from_adzuna(item, country=country) for item in parsed.results]
        return JobsSearchResult(
            total_available=parsed.count,
            postings=postings,
            from_cache=from_cache,
        )


def make_search_jobs_tool(
    client: JobsClient,
    *,
    country: str,
    default_where: str | None = None,
    seen_ids: set[str] | None = None,
) -> BaseTool:
    """Create a bounded `search_jobs` LangChain tool using `content_and_artifact`.

    The LLM receives a concise one-line summary (`fetched`, `new_after_dedupe`,
    `total_available`), while normalized `Posting` dictionaries travel in the artifact
    for deterministic state merging.
    """
    tracked_ids: set[str] = set(seen_ids) if seen_ids is not None else set()
    tracked_sigs: set[tuple[str, str, str]] = set()

    @tool("search_jobs", response_format="content_and_artifact")
    def search_jobs(
        what: str,
        where: str | None = None,
        page: int = 1,
        max_days_old: int = 30,
    ) -> tuple[str, dict[str, Any]]:
        """Search Adzuna job postings for a title query, location, page, and recency window."""
        bounded_page = max(1, min(int(page), MAX_PAGES_PER_VARIANT))
        bounded_days = max(1, int(max_days_old)) if max_days_old is not None else None
        effective_where = where.strip() if where and where.strip() else default_where

        try:
            result = client.search(
                country=country,
                what=what,
                where=effective_where,
                page=bounded_page,
                max_days_old=bounded_days,
                results_per_page=RESULTS_PER_PAGE,
            )
        except Exception as exc:
            error_msg = _sanitize_error_text(str(exc))
            return (
                f"error: {error_msg}",
                {
                    "postings": [],
                    "total_available": 0,
                    "error": error_msg,
                },
            )

        new_count = 0
        for posting in result.postings:
            sig = posting_signature(posting)
            if posting.id in tracked_ids or (sig is not None and sig in tracked_sigs):
                continue
            tracked_ids.add(posting.id)
            if sig is not None:
                tracked_sigs.add(sig)
            new_count += 1

        summary = (
            f"fetched={len(result.postings)}, "
            f"new_after_dedupe={new_count}, "
            f"total_available={result.total_available}"
        )
        artifact = {
            "postings": [posting.model_dump(mode="json") for posting in result.postings],
            "total_available": result.total_available,
            "from_cache": result.from_cache,
            "error": None,
        }
        return summary, artifact

    return search_jobs
