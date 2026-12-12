"""Tests for the Adzuna client, live fixture parsing, FakeJobsClient, and search tool.

Purpose: Verifies real Adzuna fixture parsing into `Posting`, retry/backoff on 429
and timeouts, credential redaction, disk caching, replay mode, `FakeJobsClient`
scenarios, and `@tool(response_format='content_and_artifact')` behavior.
Inputs: `tests/fixtures/adzuna_real_sample.json`, `FakeJobsClient`, and `httpx.MockTransport`.
Outputs: Offline pytest pass/fail assertions without consuming live API quota.
Why it exists: Guarantees tool resilience and schema fidelity before wiring Phase 5 search.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from tenacity import wait_none

from scout.analytics.salary import compute_salary_stats
from scout.schemas import AdzunaSearchResponseRaw, Posting
from scout.tools.adzuna import (
    MAX_PAGES_PER_VARIANT,
    AdzunaClient,
    AdzunaError,
    make_search_jobs_tool,
)
from tests.fake_jobs import REAL_SAMPLE_PATH, FakeJobsClient


def test_real_adzuna_fixture_parses_mixed_types_and_scrubs_utm_source() -> None:
    raw_payload = json.loads(REAL_SAMPLE_PATH.read_text(encoding="utf-8"))
    parsed = AdzunaSearchResponseRaw.model_validate(raw_payload)

    assert parsed.count == 634
    assert len(parsed.results) == 10

    postings = [Posting.from_adzuna(item, country="in") for item in parsed.results]
    # Item 7 in the live fixture has an integer id (1712428599); verify string coercion.
    assert postings[6].id == "1712428599"
    assert postings[0].currency == "INR"
    assert postings[0].company == "Rentomojo"
    assert postings[0].location == "Bangalore, Karnataka"
    assert postings[0].salary_is_predicted is False
    assert "utm_source=" not in (postings[0].redirect_url or "")
    # Item 3 has no salary bounds in the live sample.
    assert postings[2].salary_min is None
    assert postings[2].salary_max is None


def test_fake_jobs_client_scenarios() -> None:
    high_vol = FakeJobsClient("500_plus")
    page1 = high_vol.search(country="us", what="Data Analyst", page=1, results_per_page=50)
    page11 = high_vol.search(country="us", what="Data Analyst", page=11, results_per_page=50)
    assert page1.total_available == 520
    assert len(page1.postings) == 50
    assert len(page11.postings) == 20

    niche = FakeJobsClient("niche", niche_count=3).search(country="us", what="Niche Role")
    assert niche.total_available == 3
    assert len(niche.postings) == 3

    no_salary = FakeJobsClient("no_salary").search(country="us", what="Analyst")
    assert all(p.salary_min is None and p.salary_max is None for p in no_salary.postings)

    hourly = FakeJobsClient("hourly_values").search(country="us", what="Support")
    salary_stats = compute_salary_stats(hourly.postings, country="us", currency="USD")
    assert salary_stats.disclosed_count == 0
    assert salary_stats.excluded_non_annual_count == 20

    rate_limited = FakeJobsClient("rate_limit_then_success", fail_attempts=2)
    recovered = rate_limited.search(country="us", what="Data Analyst")
    assert len(recovered.postings) == 5

    real_sample = FakeJobsClient("real_sample").search(country="in", what="Data Analyst")
    assert real_sample.total_available == 634
    assert len(real_sample.postings) == 10


def test_adzuna_client_retries_429_and_caches_responses(tmp_path: Path) -> None:
    calls = 0
    sample_json = json.loads(REAL_SAMPLE_PATH.read_text(encoding="utf-8"))

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls <= 2:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json=sample_json)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(
        app_id="secret-app-id",
        app_key="secret-app-key",
        cache_dir=tmp_path,
        max_attempts=4,
        retry_wait=wait_none(),
        http_client=http_client,
    )

    first = client.search(country="in", what="Data Analyst", where="Bangalore", page=1)
    assert calls == 3
    assert first.from_cache is False
    assert len(first.postings) == 10

    # Second identical search must serve from disk cache without hitting HTTP transport.
    second = client.search(country="in", what="Data Analyst", where="Bangalore", page=1)
    assert calls == 3
    assert second.from_cache is True

    # Cache files must never contain credentials.
    cached_files = list(tmp_path.glob("*.json"))
    assert len(cached_files) == 1
    cached_text = cached_files[0].read_text(encoding="utf-8")
    assert "secret-app-id" not in cached_text
    assert "secret-app-key" not in cached_text

    # Replay mode succeeds on cached query and raises cleanly on uncached query.
    replay_client = AdzunaClient(cache_dir=tmp_path, replay_only=True)
    replayed = replay_client.search(
        country="in", what="Data Analyst", where="Bangalore", page=1
    )
    assert replayed.from_cache is True
    with pytest.raises(AdzunaError, match="Replay cache miss"):
        replay_client.search(country="in", what="Uncached Role", where="Bangalore", page=1)


def test_adzuna_client_persistent_failure_and_timeout_redact_secrets() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(
            f"timed out requesting {request.url}",
            request=request,
        )

    http_client = httpx.Client(transport=httpx.MockTransport(timeout_handler))
    client = AdzunaClient(
        app_id="my-secret-id",
        app_key="my-secret-key",
        max_attempts=2,
        retry_wait=wait_none(),
        http_client=http_client,
    )

    with pytest.raises(AdzunaError) as exc_info:
        client.search(country="us", what="Data Analyst")

    message = str(exc_info.value)
    assert "my-secret-id" not in message
    assert "my-secret-key" not in message


def test_search_jobs_tool_returns_content_and_artifact_and_handles_failure() -> None:
    fake = FakeJobsClient("500_plus")
    search_tool = make_search_jobs_tool(
        fake,
        country="us",
        default_where="Austin, TX",
    )

    # Requesting page 99 must be clamped to MAX_PAGES_PER_VARIANT (6).
    msg = search_tool.invoke(
        {
            "name": "search_jobs",
            "args": {"what": "Data Analyst", "page": 99, "max_days_old": 14},
            "id": "call-1",
            "type": "tool_call",
        }
    )
    assert isinstance(msg, ToolMessage)
    assert msg.content == "fetched=50, new_after_dedupe=50, total_available=520"
    assert fake.calls[-1]["page"] == MAX_PAGES_PER_VARIANT
    assert msg.artifact["error"] is None
    assert len(msg.artifact["postings"]) == 50

    # Artifact must round-trip cleanly through LangGraph MemorySaver.
    saver = MemorySaver()
    restored = saver.serde.loads_typed(saver.serde.dumps_typed(msg))
    assert isinstance(restored, ToolMessage)
    assert len(restored.artifact["postings"]) == 50
    Posting.model_validate(restored.artifact["postings"][0])

    # Second identical call reports 0 new postings after dedupe.
    msg2 = search_tool.invoke(
        {
            "name": "search_jobs",
            "args": {"what": "Data Analyst", "page": MAX_PAGES_PER_VARIANT, "max_days_old": 14},
            "id": "call-2",
            "type": "tool_call",
        }
    )
    assert msg2.content == "fetched=50, new_after_dedupe=0, total_available=520"

    # Persistent failure never raises; returns error summary and error artifact.
    failing_tool = make_search_jobs_tool(
        FakeJobsClient("persistent_failure"),
        country="us",
    )
    err_msg = failing_tool.invoke(
        {
            "name": "search_jobs",
            "args": {"what": "Data Analyst"},
            "id": "call-3",
            "type": "tool_call",
        }
    )
    assert isinstance(err_msg, ToolMessage)
    assert err_msg.content.startswith("error:")
    assert err_msg.artifact["postings"] == []
    assert err_msg.artifact["error"] is not None
