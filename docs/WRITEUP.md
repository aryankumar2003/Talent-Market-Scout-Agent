# Talent Market Scout Agent — Technical Write-Up (Draft Starting Point)

> *Draft starting point covering architecture, HITL mechanics, failure modes, and next steps—rewrite in your own words before submission.*

## 1. Architecture Overview

The Talent Market Scout Agent separates **language tasks** (understanding ambiguous user intent, proposing search variants, extracting skills/seniority from job snippets, and drafting readable prose) from **deterministic computation and control flow** (deduplication, salary percentiles, confidence scoring, routing thresholds, and numeric verification).

The LangGraph `StateGraph` ([src/scout/graph.py](../src/scout/graph.py)) operates over a typed `ScoutState` ([src/scout/state.py](../src/scout/state.py)) with custom reducers:
- `raw_postings` uses `merge_postings`, deduplicating first by Adzuna ID and second by normalized `(title, company, location)` signature so overlapping queries and broaden retries never inflate posting counts.
- `posting_facts`, `clarifications`, `assumptions`, `errors`, and `trace` use `operator.add` so parallel `Send` workers and retry loops accumulate evidence without overwriting prior state.
- `messages` uses `add_messages` strictly for the bounded `fetch` tool-calling loop (`bind_tools` is isolated to `fetch_node`, while `with_structured_output` is used everywhere else—never both on one call).

After intake and search broadening (capped at 2 retries when relevant postings fall below 30), `dispatch` fans out relevant postings in uniform batches of 40 via LangGraph's `Send` API into parallel `extract_batch` workers. Workers validate returned IDs against their batch and re-queue any omitted IDs once before `aggregate` performs one global skill-clustering call over the top ~80 normalized skills and computes `Stats` deterministically in Python (`analytics/`). Finally, `write_brief` converts `Stats` into a `BriefDraft`, `verify_brief` audits every number and insight attribution against `Stats` (retrying once before selective template fallback), and `render` emits JSON and Markdown.

## 2. Human-in-the-Loop and How Resuming Works

Operational clarity is defined as two checks: the role maps to one title family AND the location resolves to a supported Adzuna country code plus a `where` string (enforced by a deterministic country guard alongside the LLM's `IntakeAssessment`).

When either check fails, `route_clarity` directs execution to `ask_user`, which contains **only** LangGraph's `interrupt({"questions": ..., "round": ...})` call. Because LangGraph resumes a paused graph by re-executing the interrupted node from its first line, keeping all LLM calls outside `ask_user` (in `assess_request` before the pause and `merge_answers` after) guarantees no LLM call re-runs unnecessarily on resume.

In `cli.py`, `run_session` streams updates via `graph.stream(..., stream_mode="updates")` on a thread-scoped `MemorySaver` checkpointer. When an `__interrupt__` event arrives, the CLI prints the targeted questions, collects the user's answers, and resumes on the exact same `thread_id` with `Command(resume=answers)`. Clarification loops back through `merge_answers -> assess_request -> route_clarity` and is capped at 2 rounds: if answers remain vague after round 2, the agent records an explicit assumption in `RunNotes` and proceeds.

## 3. Failure Modes and Mitigations

- **API rate limits, timeouts, and outages:** `AdzunaClient` uses `httpx` timeouts with `tenacity` exponential backoff on HTTP 429/5xx/timeouts, SHA-256 disk caching (supporting offline `--replay`), and credential scrubbing on error strings and `utm_source` URLs. Persistent outages return a structured error artifact in `ToolMessage` and append to `RunNotes.errors` without crashing.
- **Zero or thin postings:** If zero relevant postings remain after 2 broadenings, `write_brief` outputs `status="insufficient_data"` with `hiring_outlook=None` rather than fabricating an outlook. Nonzero small samples (`< 10`) tag insights `Low` and require citing thin evidence in the outlook reason.
- **Dirty salary data:** Predicted salaries (`salary_is_predicted="1"`), hourly/monthly values below per-country annual floors, and single outliers above `10x` the median of remaining disclosed postings are separated and reported in `RunNotes`.
- **LLM omissions or numeric hallucinations:** `extract_batch` validates returned ID subsets and re-queues missing postings; `invoke_structured` wraps `.with_structured_output()` with `.with_retry()` and a fallback model; `verify_brief` extracts numbers and insight attributions and repairs ungrounded fields deterministically after one retry.

## 4. What's Next

1. **Persistent checkpointer:** Swap `MemorySaver` for `SqliteSaver` / `PostgresSaver` in `build_graph` so paused clarification threads survive CLI restarts or multi-user Slack/web integrations.
2. **Full job descriptions & ATS enrichment:** Pair Adzuna postings with an authorized full-description endpoint or internal ATS requisition data to overcome Adzuna's ~500-character snippet truncation.
3. **Supply-side & conversion benchmarks:** Combine Adzuna demand counts with Joveo internal click/apply-rate benchmarks so `HiringOutlook` reflects both employer demand and candidate supply.
