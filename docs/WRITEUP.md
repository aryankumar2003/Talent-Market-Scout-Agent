# Talent Market Scout Agent — Technical Write-Up (Draft Starting Point)

> *Draft starting point covering architecture, HITL mechanics across CLI and Streamlit, failure modes, live sample results, and next steps—rewrite in your own words before submission.*

## 1. Architecture Overview

The Talent Market Scout Agent separates **language tasks** (clarifying ambiguous hiring requests, proposing title/location search variants, extracting skills/seniority/remote flags from job snippets, clustering synonymous skill names, and drafting narrative summaries) from **deterministic computation and control flow** (deduplication, annual salary math, confidence thresholds, conditional routing, and numeric verification).

The LangGraph `StateGraph` ([src/scout/graph.py](../src/scout/graph.py)) operates over a typed `ScoutState` ([src/scout/state.py](../src/scout/state.py)) with explicit reducers:
- `raw_postings` uses `merge_postings` ([src/scout/analytics/dedupe.py](../src/scout/analytics/dedupe.py)), deduplicating first by Adzuna ID (coercing mixed string/integer IDs) and second by normalized `(title, company, location)` signature so overlapping search variants and broaden retries never inflate demand counts.
- `posting_facts`, `clarifications`, `processed_tool_call_ids`, `assumptions`, `errors`, and `trace` use `operator.add` so parallel `Send` workers and retry loops accumulate evidence without overwriting prior state.
- `messages` uses `add_messages` strictly for the bounded `fetch` tool-calling loop (`bind_tools` is isolated to `fetch_node`, while `with_structured_output`—using `method="json_schema"` for Anthropic `ChatAnthropic`—is used everywhere else, never both on one call).

After intake and bounded search/broadening (max 8 tool calls/round, 6 pages/variant, 50 postings/page, and at most 2 broaden retries when relevant postings fall below 30), `dispatch` fans out relevant postings in uniform batches of 40 via LangGraph's `Send` API into parallel `extract_batch` workers. Each worker validates returned IDs against its input batch and re-queues omitted postings once before `aggregate` makes one global skill-clustering call (`top_normalized_skills` + `SEED_SKILL_ALIASES`) and computes `Stats` deterministically in Python (`analytics/`). Finally, `write_brief` drafts `BriefDraft` from the computed facts sheet while code attaches `status` and `RunNotes`, `verify_brief` audits every number and insight attribution against `Stats` (retrying once via `route_brief_valid` before selective template repair), and `render` emits JSON and Markdown.

Both the CLI ([src/scout/cli.py](../src/scout/cli.py)) and the Streamlit UI ([src/scout/app.py](../src/scout/app.py)) share `step_graph()`, streaming `graph.stream(..., stream_mode="updates")` so live `[node]` and `[route]` telemetry works identically in terminal and browser sessions.

## 2. Human-in-the-Loop and How Resuming Works

Operational clarity requires two conditions: the role maps to one title family AND the location resolves to one of 19 supported Adzuna country codes plus a `where` string (enforced by `_apply_country_guard` in [src/scout/nodes/intake.py](../src/scout/nodes/intake.py) alongside the LLM's `IntakeAssessment`).

When either condition is unmet, `route_clarity` routes to `ask_user`, which contains **only** LangGraph's `interrupt({"questions": ..., "round": ...})` call. Because LangGraph resumes an interrupted node by re-executing that node from its first line, keeping LLM calls outside `ask_user` (in `assess_request` before the pause and `merge_answers` after) prevents duplicate LLM calls on resume.

- **In the CLI:** `run_session` detects `__interrupt__` from `step_graph`, collects numbered stdin answers, and resumes on the exact same `thread_id` with `Command(resume=answers)`.
- **In the Streamlit UI:** Because Streamlit re-runs `app.py` from top to bottom on every button click, `get_cached_graph()` stores the compiled graph and `MemorySaver` in `@st.cache_resource`, while `thread_id` and `pending_interrupt` live in `st.session_state`. Submitting `clarification_form` calls `step_graph(Command(resume=answers), thread_id=...)` against the cached checkpointer.

Clarification loops back through `merge_answers -> assess_request -> route_clarity` and is capped at 2 rounds (`MAX_CLARIFICATION_ROUNDS = 2`): if answers remain vague after round 2, the agent records an explicit assumption in `RunNotes` and proceeds.

## 3. Failure Modes, Live Findings & Mitigations

- **Real-world API & provider quirks:** Capturing a live Adzuna fixture ([tests/fixtures/adzuna_real_sample.json](../tests/fixtures/adzuna_real_sample.json)) revealed mixed `str`/`int` posting IDs, string `"0"`/`"1"` flags for `salary_is_predicted`, omitted currency codes, `utm_source` echoing `app_id` in `redirect_url`, and ~500-character description truncation. Live Anthropic `claude-sonnet-5-5` runs also surfaced `temperature` deprecation and forced-tool-calling issues, resolved in [src/scout/llm.py](../src/scout/llm.py) via `temperature=None` and `method="json_schema"`.
- **Rate limits, timeouts, and outages:** `AdzunaClient` uses `httpx` timeouts with `tenacity` backoff on HTTP 429/5xx/timeouts, SHA-256 disk caching (supporting `--replay`), and credential scrubbing on errors and cached URLs. Persistent API or node-level LLM failures log to `RunNotes.errors` and degrade cleanly without crashing.
- **Zero or thin postings:** Zero relevant postings short-circuit `write_brief` to `status="insufficient_data"` with `hiring_outlook=None`. Nonzero small samples (`< 10`) tag insights `Low` and require citing thin evidence in the outlook reason.
- **Dirty salary data:** Predicted salaries (`salary_is_predicted=True`), hourly/monthly figures below per-country annual floors (`COUNTRY_ANNUAL_SALARY_FLOOR`), and single extreme outliers above `10x` the median of remaining disclosed postings are excluded and reported in `RunNotes`.
- **Numeric hallucinations:** In both live samples (`Data Analyst, Bangalore` and `Engineer -> Software Engineer, Austin, TX`), `verify_brief` caught a numeric mismatch on the initial brief draft, routed back once via `route_brief_valid -> rewrite`, and passed on the second pass.

## 4. Verification & What's Next

All behavior is covered by **89 offline tests** across unit, integration, edge-case matrix, and Streamlit `AppTest` suites (using `FakeJobsClient`, `httpx.MockTransport`, and stubbed LLMs) plus two verified live end-to-end sample runs under [samples/](../samples/).

1. **Persistent checkpointer:** Swap `MemorySaver` for `SqliteSaver` / `PostgresSaver` in `build_graph` so paused clarification threads survive OS process restarts or multi-worker deployments.
2. **Full job descriptions & ATS enrichment:** Pair Adzuna search snippets with full-text job descriptions or internal ATS requisitions to avoid ~500-character description truncation.
3. **Supply-side & conversion benchmarks:** Combine Adzuna employer-demand signals with Joveo click/apply conversion data so `HiringOutlook` reflects both demand and candidate supply.
