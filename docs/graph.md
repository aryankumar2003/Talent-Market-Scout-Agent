# Talent Market Scout Graph & Architecture Reference

## 1. Compiled LangGraph Topology

Generated directly from `build_graph().get_graph().draw_mermaid()`:

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	assess_request(assess_request)
	ask_user(ask_user)
	merge_answers(merge_answers)
	plan_search(plan_search)
	fetch(fetch)
	collect_dedupe(collect_dedupe)
	filter_relevance(filter_relevance)
	broaden(broaden)
	dispatch(dispatch)
	extract_batch(extract_batch)
	aggregate(aggregate)
	write_brief(write_brief)
	verify_brief(verify_brief)
	render(render)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	aggregate --> write_brief;
	ask_user --> merge_answers;
	assess_request -.-> ask_user;
	assess_request -. &nbsp;clear&nbsp; .-> plan_search;
	broaden --> fetch;
	collect_dedupe --> filter_relevance;
	dispatch -.-> aggregate;
	dispatch -.-> extract_batch;
	extract_batch --> aggregate;
	fetch --> collect_dedupe;
	filter_relevance -.-> broaden;
	filter_relevance -. &nbsp;enough&nbsp; .-> dispatch;
	intake --> assess_request;
	merge_answers --> assess_request;
	plan_search --> fetch;
	verify_brief -.-> render;
	verify_brief -. &nbsp;rewrite&nbsp; .-> write_brief;
	write_brief --> verify_brief;
	render --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 2. Entrypoint & Checkpointer Integration (`cli.py` + `app.py`)

Both interfaces drive the exact same compiled `StateGraph` through `step_graph()` in [src/scout/cli.py](../src/scout/cli.py):

```mermaid
flowchart LR
    CLI["CLI: cli.py (run_session)"] -->|"1. start / resume (thread_id)"| STEP["step_graph()"]
    UI["Streamlit: app.py (@st.cache_resource)"] -->|"1. start / resume (thread_id)"| STEP
    STEP <-->|"2. stream_mode='updates'"| GRAPH["Compiled StateGraph + MemorySaver"]
    STEP -->|"3a. returns pending_interrupt"| CLI
    STEP -->|"3a. returns pending_interrupt"| UI
    CLI -->|"3b. Command(resume=answers)"| STEP
    UI -->|"3b. Command(resume=answers)"| STEP
    STEP -->|"4. returns final_state + route_events"| CLI
    STEP -->|"4. returns final_state + route_events"| UI
```

## 3. Nodes, Routers & State Reducers

| Component | Kind | Role | Key Bounds / Reducers |
| :--- | :--- | :--- | :--- |
| `intake` | Code node | Normalizes `HiringRequest` & initializes counters | Sets `clarification_round=0`, `retry_count=0`, `brief_verify_attempts=0` |
| `assess_request` | Strong LLM node | Checks operational clarity + country guard | Rejects unsupported Adzuna countries deterministically |
| `route_clarity` | Pure router | Branches unclear vs. clear | Hard cap: `MAX_CLARIFICATION_ROUNDS = 2` |
| `ask_user` | HITL node | Calls `interrupt()` only (zero LLM calls) | Reads `pending_questions`, stores `pending_answers` |
| `merge_answers` | Strong LLM node | Pairs Q&A into `clarifications` & updates request | Appends via `operator.add` |
| `plan_search` | Strong LLM node | Drafts `SearchPlan` variants & window | Preserves resolved `country` & `where` |
| `fetch` | Fast LLM + tools | Bounded `bind_tools([search_jobs])` loop | Max `8` calls/round, `6` pages/variant, `50` results/page |
| `collect_dedupe` | Code node | Reads `ToolMessage.artifact` into state | `raw_postings` via `merge_postings`; tracks `processed_tool_call_ids` |
| `filter_relevance` | Fast LLM node | Title-level batch pass (100/batch) | Validates IDs are a subset of each batch |
| `route_enough` | Pure router | Checks `relevant_ids` vs. threshold | `MIN_RELEVANT_POSTINGS = 30`, `MAX_BROADEN_RETRIES = 2` |
| `broaden` | Strong LLM + code | Expands search on low volume | Retry 1: title variants + drop seniority + date; Retry 2: location |
| `dispatch` / `fan_out_batches` | Code + `Send` router | Emits 40-posting `Send("extract_batch", ...)` tasks | Skips directly to `aggregate` if 0 relevant postings |
| `extract_batch` | Fast LLM worker | Extracts `PostingFacts` per posting in parallel | Subset ID validation + 1 missing-ID re-queue + fallback |
| `aggregate` | Strong LLM + Python | 1 skill-cluster call + deterministic `Stats` | `analytics/{salary,skills,confidence}` (zero LLM math) |
| `write_brief` | Strong LLM / template | Drafts `BriefDraft`; code builds `Brief` & `RunNotes` | Returns `status='insufficient_data'` (`hiring_outlook=None`) if `0` |
| `verify_brief` / `route_brief_valid` | Code + pure router | Validates numbers, `metric_key`, `confidence`, `evidence_ids` | `MAX_BRIEF_VERIFY_RETRIES = 1`, then selective template repair |
| `render` | Code node | Formats `brief_json` & `brief_markdown` | Outputs written to `trace.md`, `brief.json`, `brief.md` |
