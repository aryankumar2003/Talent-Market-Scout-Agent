# Talent Market Scout Agent

A human-in-the-loop **LangGraph** and **LangChain** agent that turns a hiring request into an evidence-backed talent market brief using live job postings from the Adzuna API, exposed through both a **CLI** and an optional **Streamlit web UI**.

Every numeric claim in the final brief (demand volume, employer concentration, posting recency, annual compensation percentiles, skill shares, and confidence tags) is computed deterministically from fetched postings in pure Python ([src/scout/analytics/](src/scout/analytics/)), and every brief number and insight attribution is checked against computed `Stats` ([verify_brief](src/scout/nodes/brief.py)). LLMs handle ambiguity assessment, tool-calling query selection, per-posting fact extraction, skill synonym clustering, and structured narrative synthesis.

---

## Submission Details

### Deliverables

| Item | Status | Location |
| :--- | :--- | :--- |
| Public Repository URL | Available | `https://github.com/aryankumar2003/Talent-Market-Scout-Agent` (`master` branch) |
| Documentation & Setup | Available | [README.md](README.md) |
| Environment Template | Available | [.env.example](.env.example) |
| Sample 1 (Clear Request) | Committed | [samples/clear_data_analyst_bangalore/](samples/clear_data_analyst_bangalore/) (`request.json`, `brief.json`, `brief.md`, `raw_postings.json`, `trace.md`) |
| Sample 2 (Ambiguous Request) | Committed | [samples/ambiguous_engineer_texas/](samples/ambiguous_engineer_texas/) (`request.json`, `clarifications.json`, `brief.json`, `brief.md`, `raw_postings.json`, `trace.md`) |
| Technical Write-Up | Draft committed | [`docs/WRITEUP.md`](https://github.com/aryankumar2003/Talent-Market-Scout-Agent/blob/master/docs/WRITEUP.md) |
| Demo Walkthrough Video | Pending | `<ADD LINK AFTER RECORDING>` |
| Agent-Running Video (Optional) | Pending | `<ADD LINK AFTER RECORDING>` |
| Live Deployed App URL | N/A | Not deployed; local run only (CLI and optional local Streamlit UI) |

### Runtime Providers

| Component | Configuration |
| :--- | :--- |
| Primary LLM Provider | Anthropic Claude via `langchain-anthropic` (`LLM_PROVIDER=anthropic`, `MODEL_FAST=claude-haiku-5-5`, `MODEL_STRONG=claude-sonnet-5-5` in [.env.example](.env.example)) |
| Jobs Data API | Adzuna ([src/scout/tools/adzuna.py](src/scout/tools/adzuna.py)) |

### Minimum Bar Requirements

| Requirement | Implemented | Evidence (`file:line`) |
| :--- | :--- | :--- |
| `StateGraph` with typed state schema | Yes | `ScoutState` and `BatchTaskState` ([src/scout/state.py:34-92](src/scout/state.py#L34-L92)); `StateGraph(ScoutState)` ([src/scout/graph.py:94](src/scout/graph.py#L94)) |
| `interrupt()` + `Command(resume=...)` with checkpointer | Yes | `interrupt(...)` ([src/scout/nodes/intake.py:201](src/scout/nodes/intake.py#L201)); `MemorySaver(...)` ([src/scout/graph.py:208](src/scout/graph.py#L208)); `Command(resume=answers)` in CLI ([src/scout/cli.py:331](src/scout/cli.py#L331)) and UI ([src/scout/app.py:115](src/scout/app.py#L115)) |
| Conditional edges for both routing decisions (clarify vs. skip; enough vs. retry <= 2) | Yes | `route_clarity` ([src/scout/routing.py:27-47](src/scout/routing.py#L27-L47), `MAX_CLARIFICATION_ROUNDS=2` at `:20`); `route_enough` ([src/scout/routing.py:50-61](src/scout/routing.py#L50-L61), `MIN_RELEVANT_POSTINGS=30`, `MAX_BROADEN_RETRIES=2` at `:21-22`); wired at [src/scout/graph.py:143-164](src/scout/graph.py#L143-L164) |
| Jobs API as a LangChain `@tool` bound to the model | Yes | `@tool("search_jobs", response_format="content_and_artifact")` ([src/scout/tools/adzuna.py:307](src/scout/tools/adzuna.py#L307)); `llm.bind_tools([search_tool])` ([src/scout/nodes/search.py:157](src/scout/nodes/search.py#L157)) |
| Structured brief via Pydantic rendered as JSON & Markdown | Yes | `BriefDraft` / `Brief` ([src/scout/schemas.py:390-421](src/scout/schemas.py#L390-L421)); `invoke_structured(..., BriefDraft, ...)` ([src/scout/nodes/brief.py:275-280](src/scout/nodes/brief.py#L275-L280)); `render_brief_json` / `render_brief_markdown` ([src/scout/nodes/brief.py:547-629](src/scout/nodes/brief.py#L547-L629)) |
| Two sample runs committed in `samples/` | Yes | [samples/clear_data_analyst_bangalore/](samples/clear_data_analyst_bangalore/) and [samples/ambiguous_engineer_texas/](samples/ambiguous_engineer_texas/) |

### Good-to-Have and Stretch Requirements

| Feature | Implemented | Evidence (`file:line`) |
| :--- | :--- | :--- |
| Minimal web UI handling the pause | Yes | `@st.cache_resource` ([src/scout/app.py:27-30](src/scout/app.py#L27-L30)), `clarification_form` + `Command(resume=answers)` ([src/scout/app.py:90-119](src/scout/app.py#L90-L119)), 4-tab view + downloads ([src/scout/app.py:340-367](src/scout/app.py#L340-L367)), [tests/test_ui.py](tests/test_ui.py) |
| Live deployed app | No | Local CLI and optional local Streamlit UI only ([src/scout/cli.py](src/scout/cli.py), [src/scout/app.py](src/scout/app.py)) |
| Second pause to approve the search plan | No | Intentionally omitted; `assess_request` routes directly to `plan_search` -> `fetch` ([src/scout/graph.py:143-155](src/scout/graph.py#L143-L155)) |
| Parallel batch analysis with `Send` | Yes | `fan_out_batches` ([src/scout/routing.py:64-92](src/scout/routing.py#L64-L92), `EXTRACT_BATCH_SIZE=40` at `:23`); wired at [src/scout/graph.py:167-172](src/scout/graph.py#L167-L172) |
| Retries or fallback model for malformed output | Yes | `invoke_structured` ([src/scout/llm.py:60-94](src/scout/llm.py#L60-L94)) using `.with_retry()` (`:83`) and `fallback_model` (`:73-91`) |
| Long-term memory with a LangGraph `Store` | No | Uses thread-scoped `MemorySaver` ([src/scout/graph.py:208](src/scout/graph.py#L208)); no LangGraph `Store` |

**Reproducing the committed samples** (requires `.env` credentials; see [Running the CLI, Samples & Streamlit UI](#running-the-cli-samples--streamlit-ui) for full setup and `--replay` notes):
- **Sample 1 (`Data Analyst, Bangalore`)** — PowerShell: `$env:PYTHONPATH='src'; python -m scout.cli --role "Data Analyst" --location "Bangalore" --output-dir samples/clear_data_analyst_bangalore --save-sample --verbose` | macOS/Linux bash: `PYTHONPATH=src python -m scout.cli --role "Data Analyst" --location "Bangalore" --output-dir samples/clear_data_analyst_bangalore --save-sample --verbose`
- **Sample 2 (`Engineer, Texas`)** — PowerShell: `$env:PYTHONPATH='src'; python -m scout.cli --role "Engineer" --location "Texas" --output-dir samples/ambiguous_engineer_texas --save-sample --verbose` | macOS/Linux bash: `PYTHONPATH=src python -m scout.cli --role "Engineer" --location "Texas" --output-dir samples/ambiguous_engineer_texas --save-sample --verbose`

---

## System Architecture

```mermaid
flowchart LR
    subgraph UI["Interfaces (Thin Entrypoints)"]
        CLI["CLI: src/scout/cli.py<br/>--role, --location, --verbose, --replay, --save-sample"]
        ST["Streamlit UI: src/scout/app.py<br/>@st.cache_resource + st.session_state"]
        RUNNER["Shared Stream Runner: step_graph()<br/>stream_mode='updates' + Command(resume)"]
        CLI --> RUNNER
        ST --> RUNNER
    end

    subgraph GRAPH["LangGraph Orchestrator (src/scout/graph.py)"]
        STATE["ScoutState (TypedDict)<br/>merge_postings, add_messages, operator.add"]
        CP["MemorySaver Checkpointer<br/>JsonPlusSerializer + thread_id"]
        NODES["Nodes<br/>intake, search, analysis, brief"]
        ROUTERS["Pure Routers (src/scout/routing.py)<br/>route_clarity, route_enough, fan_out_batches, route_brief_valid"]
        RUNNER <-->|"stream / resume"| CP
        CP <--> STATE
        STATE <--> NODES
        STATE --> ROUTERS
    end

    subgraph LLM_LAYER["LLM Layer (Anthropic Primary via src/scout/llm.py + prompts/)"]
        STRONG["Strong Tier (MODEL_STRONG)<br/>assess_request, merge_answers, plan_search,<br/>broaden, aggregate (cluster_skills), write_brief"]
        FAST_S["Fast Tier Structured (MODEL_FAST)<br/>filter_relevance, extract_batch (Send)"]
        FAST_T["Fast Tier Tool-Calling (MODEL_FAST)<br/>fetch via bind_tools([search_jobs])"]
        GUARD["invoke_structured()<br/>.with_retry() + cross-tier fallback_model"]
        STRONG --> GUARD
        FAST_S --> GUARD
    end

    subgraph TOOLS["Job Search & Resilience (src/scout/tools/adzuna.py)"]
        TOOL["@tool search_jobs<br/>response_format='content_and_artifact'"]
        CLIENT["AdzunaClient / FakeJobsClient<br/>httpx timeouts + tenacity backoff + secret scrubbing"]
        CACHE[("SHA-256 Disk Cache<br/>.cache/ (--replay offline)")]
        TOOL --> CLIENT
        CLIENT <--> CACHE
    end

    subgraph ANALYTICS["Deterministic Analytics (No LLM / No LangGraph)"]
        DEDUPE["dedupe.py<br/>ID + normalized signature"]
        SAL["salary.py<br/>midpoints, country floors, 10x outlier filter, P25/50/75"]
        SKILLS["skills.py<br/>symbol-safe norm, aliases, once-per-posting sets"]
        CONF["confidence.py<br/>High / Medium / Low thresholds"]
    end

    subgraph OUT["Outputs"]
        ART["brief.json, brief.md, trace.md<br/>+ optional sample artifacts"]
    end

    NODES <-->|"structured prompts"| GUARD
    NODES <-->|"tool loop"| FAST_T
    FAST_T <--> TOOL
    NODES --> ANALYTICS
    CLI -->|"writes artifacts"| OUT
    ST -->|"4 tabs + downloads"| OUT
```

### Core Architectural Principles
- **LLMs read and write; Python computes and routes:** Conditional branching ([src/scout/routing.py](src/scout/routing.py)) uses pure functions over `ScoutState` with zero LLM calls. Every metric and confidence tag is computed in [src/scout/analytics/](src/scout/analytics/) with zero LLM or LangGraph imports.
- **Tool-calling vs. structured output isolation:** `bind_tools` is used exclusively inside `fetch_node`, while `with_structured_output` (using `method="json_schema"` for Anthropic `ChatAnthropic` and omitting deprecated `temperature` on Claude 5.5 models) is used everywhere else—never both on one call.
- **Lean LLM context via `content_and_artifact`:** `search_jobs` returns a one-line summary (`fetched=X, new_after_dedupe=Y, total_available=Z`) to the model while normalized `Posting` records travel in `ToolMessage.artifact` for `collect_dedupe` to merge into state.
- **Shared non-blocking runner (`step_graph`):** Both [src/scout/cli.py](src/scout/cli.py) and [src/scout/app.py](src/scout/app.py) execute `graph.stream(..., stream_mode="updates")` through `step_graph`, ensuring identical live node/route logging and `Command(resume=...)` checkpoint semantics.

---

## End-to-End Execution Flow

```mermaid
flowchart TD
    START(["Start (HiringRequest)"]) --> INTAKE["intake<br/>Normalize inputs, init counters"]
    INTAKE --> ASSESS["assess_request (Strong LLM)<br/>Role family + supported Adzuna country guard"]

    ASSESS --> R_CLARITY{"route_clarity<br/>Clear & supported country,<br/>or round >= 2?"}
    R_CLARITY -->|"unclear & round < 2"| ASK["ask_user<br/>interrupt() ONLY (no LLM)"]
    ASK -.->|"Command(resume=answers)"| MERGE["merge_answers (Strong LLM)<br/>Pair Q&A, update request & assumptions"]
    MERGE --> ASSESS

    R_CLARITY -->|"clear (or cap=2 forced)"| PLAN["plan_search (Strong LLM)<br/>Title variants, max_days_old, target_postings"]
    PLAN --> FETCH["fetch (Fast LLM + bind_tools)<br/>Bounded loop: max 8 calls/round, 6 pages, 50/page"]
    FETCH --> COLLECT["collect_dedupe (Code)<br/>Extract ToolMessage artifacts into raw_postings"]
    COLLECT --> FILTER["filter_relevance (Fast LLM)<br/>Title-level batch pass (100/batch)"]

    FILTER --> R_ENOUGH{"route_enough<br/>relevant >= 30<br/>or retry_count >= 2?"}
    R_ENOUGH -->|"too few & retries left"| BROADEN["broaden (Strong LLM + Code)<br/>Retry 1: title variants, drop seniority, widen days<br/>Retry 2: widen location (city -> region -> country)"]
    BROADEN --> FETCH

    R_ENOUGH -->|"enough (or cap=2)"| DISPATCH["dispatch (Code)<br/>Prepare 40-posting batches"]
    DISPATCH -->|"fan_out_batches: 0 relevant"| AGG["aggregate<br/>1 LLM skill-cluster call + deterministic Stats"]
    DISPATCH -->|"fan_out_batches: Send x N"| EXTRACT["extract_batch (Fast LLM, parallel)<br/>Extract facts, validate IDs, re-queue missing"]
    EXTRACT --> AGG

    AGG --> WRITE["write_brief (Strong LLM if >0,<br/>code insufficient_data if 0)"]
    WRITE --> VERIFY["verify_brief (Code)<br/>Check grounding; repair failing fields after retry"]
    VERIFY --> R_BRIEF{"route_brief_valid<br/>brief_verify_feedback & attempts <= 1?"}
    R_BRIEF -->|"rewrite (max 1 retry)"| WRITE
    R_BRIEF -->|"render"| RENDER["render (Code)<br/>Format brief.json & brief.md"]
    RENDER --> END_NODE(["End"])
```

---

## Implementation Breakdown (Phases 0–10 & Streamlit UI)

| Phase | Scope | Key Modules & Behavior | Verification |
| :--- | :--- | :--- | :--- |
| **0. Scaffold** | Package layout, `.gitignore`, `.env.example`, `pyproject.toml`, pinned `requirements.txt`, settings loader | [src/scout/config.py](src/scout/config.py) (`Settings`, `load_settings`, `SUPPORTED_ADZUNA_COUNTRIES`, credential validators) | `ruff check .`, `pytest` |
| **1. Schemas & State** | Pydantic v2 domain models, `ScoutState` & `BatchTaskState` with field-level reducers | [src/scout/schemas.py](src/scout/schemas.py), [src/scout/state.py](src/scout/state.py) (`merge_postings`, `add_messages`, `operator.add`) | [tests/test_state_reducers.py](tests/test_state_reducers.py) |
| **2. Deterministic Analytics** | Deduplication, annual salary math, skill normalization & set counting, confidence thresholds (zero LLM/LangGraph) | [dedupe.py](src/scout/analytics/dedupe.py), [salary.py](src/scout/analytics/salary.py), [skills.py](src/scout/analytics/skills.py), [confidence.py](src/scout/analytics/confidence.py) | [tests/test_analytics.py](tests/test_analytics.py) |
| **3. Adzuna Tool & Fake Client** | Live Adzuna fixture capture, resilient `AdzunaClient`, `@tool(response_format='content_and_artifact')`, `FakeJobsClient` | [src/scout/tools/adzuna.py](src/scout/tools/adzuna.py), [tests/fake_jobs.py](tests/fake_jobs.py), [adzuna_real_sample.json](tests/fixtures/adzuna_real_sample.json) | [tests/test_adzuna_tool.py](tests/test_adzuna_tool.py) |
| **4. Intake & HITL Pause** | Provider-agnostic LLM factory, operational clarity + country guard, `interrupt()`-only `ask_user`, 2-round cap | [src/scout/llm.py](src/scout/llm.py), [src/scout/nodes/intake.py](src/scout/nodes/intake.py), [src/scout/routing.py](src/scout/routing.py), [src/scout/prompts/](src/scout/prompts/) | [tests/test_routing.py](tests/test_routing.py), [tests/test_interrupt_resume.py](tests/test_interrupt_resume.py) |
| **5. Search & Broaden Ladder** | `plan_search`, bounded `bind_tools` fetch loop (max 8 calls/round), artifact merger, title filter, 2-step broaden ladder | [src/scout/nodes/search.py](src/scout/nodes/search.py), [src/scout/prompts/](src/scout/prompts/) (`plan_search`, `fetch_jobs`, `filter_relevance`, `broaden_search`) | [tests/test_search.py](tests/test_search.py) |
| **6. Parallel `Send` Analysis** | Uniform 40-posting `Send` fan-out, subset ID validation + missing-ID re-queue, 1 skill-clustering call, `Stats` aggregation | [src/scout/nodes/analysis.py](src/scout/nodes/analysis.py), [src/scout/prompts/](src/scout/prompts/) (`extract_batch`, `cluster_skills`) | [tests/test_analysis.py](tests/test_analysis.py) (incl. >200 postings) |
| **7. Brief & Verification** | Facts sheet builder, `BriefDraft` + Outlook rubric, numeric/evidence check (`verify_brief`) + 1 retry + template repair, JSON/MD render | [src/scout/nodes/brief.py](src/scout/nodes/brief.py), [src/scout/prompts/write_brief.py](src/scout/prompts/write_brief.py) | [tests/test_brief.py](tests/test_brief.py) |
| **8. Hardening & Traceability** | Fault isolation across LLM/API outages, empty-evidence validation, live `--verbose` routing stream, per-run `trace.md` | [src/scout/cli.py](src/scout/cli.py), hardened `search.py` / `analysis.py` / `brief.py` | [tests/test_edge_cases.py](tests/test_edge_cases.py) |
| **9. Optional Plan Approval** | Optional second pause before search *(intentionally skipped as unrequested)* | — | — |
| **10. Samples & Documentation** | Live Claude + Adzuna samples (`--save-sample`), `draw_mermaid()` export, write-up draft, secret/history audit | [samples/](samples/), [docs/graph.md](docs/graph.md), [docs/WRITEUP.md](docs/WRITEUP.md), [README.md](README.md) | Live runs + full audit |
| **Streamlit UI** | Local browser interface preserving `MemorySaver` via `@st.cache_resource`, HITL clarification form, 4-tab dashboard | [src/scout/app.py](src/scout/app.py), `step_graph` in [cli.py](src/scout/cli.py), [requirements-ui.txt](requirements-ui.txt) | [tests/test_ui.py](tests/test_ui.py) (`AppTest`) |

---

## Stage-by-Stage Technical Details

### 1. Intake & Human-in-the-Loop Clarification (`src/scout/nodes/intake.py`)
- **Operational clarity:** A request is clear only when the role maps to one title family **and** the location resolves to one of the 19 supported Adzuna country codes (`at`, `au`, `be`, `br`, `ca`, `ch`, `de`, `es`, `fr`, `gb`, `in`, `it`, `mx`, `nl`, `nz`, `pl`, `sg`, `us`, `za`) plus a specific `where` string.
- **Deterministic country guard:** `_apply_country_guard` rejects unsupported country codes even if an LLM marks them clear, forcing a clarifying question instead of calling Adzuna with an invalid country.
- **Clean `interrupt()` boundary:** LangGraph restarts an interrupted node from line 1 on resume, so `ask_user_node` contains **only** `interrupt({"questions": ..., "round": ...})` with zero LLM calls. Clarification loops back through `merge_answers -> assess_request -> route_clarity` and caps at `MAX_CLARIFICATION_ROUNDS = 2`, recording an assumption and proceeding if ambiguity remains.

### 2. Bounded Search & Broaden Ladder (`src/scout/nodes/search.py`, `src/scout/tools/adzuna.py`)
- **Live Adzuna schema verification:** Captured `tests/fixtures/adzuna_real_sample.json` from a real Adzuna call and derived `AdzunaJobRaw` / `Posting` (`id` coerced from mixed `str | int`; `salary_is_predicted` coerced from `"0"`/`"1"` strings; `currency` inferred via `COUNTRY_TO_CURRENCY`; `utm_source` stripped from `redirect_url`).
- **Hard caps:** `MAX_TOOL_CALLS_PER_ROUND = 8`, `MAX_PAGES_PER_VARIANT = 6`, `RESULTS_PER_PAGE = 50`.
- **Deduplication (`analytics/dedupe.py`):** `merge_postings` deduplicates first by `id` and second by normalized `(title, company, location)` signature (skipping signature dedupe when both `company` and `location` are absent).
- **Broaden ladder (`broaden_node`):** Triggered by `route_enough` when `relevant_count < 30` and `retry_count < 2`:
  - **Retry 1:** Adds LLM-proposed title synonyms, drops seniority filter, and widens `max_days_old` (`max(days * 2, 60)`).
  - **Retry 2:** Widens `where` geographically (`city -> state/region -> country`) and sets `max_days_old >= 90`.
  - Every broadening step is appended to `assumptions` so scope changes stay transparent in `RunNotes`.
- **Resilience:** `AdzunaClient` uses `httpx` timeouts, `tenacity` exponential backoff on HTTP `429`, `5xx`, and timeouts, SHA-256 disk caching in `.cache/`, `--replay` offline mode, and secret redaction on error messages and cached URLs.

### 3. Parallel Extraction & Deterministic Analytics (`src/scout/nodes/analysis.py`, `src/scout/analytics/`)
- **Parallel `Send` extraction:** `fan_out_batches` splits relevant postings into uniform 40-posting batches (`EXTRACT_BATCH_SIZE = 40`) via LangGraph `Send` (routing directly to `aggregate` when `relevant_ids` is empty). `extract_batch_node` validates returned `PostingFacts.id` values against its batch, re-queues any missing postings once, and degrades cleanly to fallback facts + `errors` if an ID or batch fails persistently.
- **Skill canonicalization (`analytics/skills.py`):** Lowercases and cleans raw skills while preserving symbolic tech names (`c++`, `c#`, `.net`, `node.js`, `ci/cd`), applies `SEED_SKILL_ALIASES` (`postgres -> postgresql`, `js -> javascript`, `k8s -> kubernetes`, etc.), makes **one** LLM clustering call (`SkillClusterMap`) over up to 80 top normalized terms, and counts each canonical skill **once per relevant posting** using sets.
- **Compensation (`analytics/salary.py`):** Uses `(salary_min + salary_max) / 2` in local currency without FX conversion, separates `salary_is_predicted=True` estimates into `predicted_only_count`, excludes non-annual values below `COUNTRY_ANNUAL_SALARY_FLOOR` (e.g., US `$15,000`, GB `£12,000`, IN `₹120,000`) and single outliers above `10x` the median of remaining disclosed values, and computes inclusive `P25`, `median`, `P75`, and `IQR / median`.
- **Confidence thresholds (`analytics/confidence.py`):**
  - `High`: `n >= 30` and stable (`salary_iqr_over_median <= 0.50` for salary metrics).
  - `Medium`: `10 <= n < 30`, or `n >= 30` with unstable dispersion (`IQR / median > 0.50`).
  - `Low`: `n < 10`, or `disclosed_count == 0` (including predicted-only salaries).

### 4. Brief Synthesis, Grounding Verification & Output (`src/scout/nodes/brief.py`)
- **Facts sheet & `RunNotes`:** The strong LLM generates `BriefDraft` (`summary`, `insights`, `recommendations`, `hiring_outlook`) strictly from the computed `Stats` facts sheet, while code assembles `status` and `RunNotes` (clarifications, fetched/relevant/analysed counts, broaden retries, assumptions including `Adzuna captures job-posting demand only; candidate supply was not measured.`, and errors).
- **Hiring Outlook rubric:** Scores `Favourable`, `Competitive`, or `Hard to fill` from demand signals (`relevant_count`, `distinct_employers`, `top_5_employer_share`, `median_posting_age_days`, `disclosure_share`, `salary_iqr_over_median`, `senior_share`), requiring a one-line reason citing at least two signals.
- **Zero & thin data:** `relevant_count == 0` short-circuits to `status="insufficient_data"` with `hiring_outlook=None` and `recommendations=None`. Nonzero small samples (`< 10`) tag insights `Low` and require citing thin evidence in the outlook reason.
- **Verification loop (`verify_brief`):** Extracts numeric tokens (supporting commas, `k`/`M` suffixes, and percentage rounding) and validates every insight's `metric_key`, `n_postings`, `confidence`, and `evidence_ids` against `Stats`. On mismatch while `attempts < 1`, `verify_brief` increments `brief_verify_attempts` (`0 -> 1`) and sets `brief_verify_feedback`, so `route_brief_valid` (`feedback and attempts <= 1`) triggers 1 rewrite with feedback; if mismatches persist on the second check, failing fields are replaced with deterministic facts-sheet templates and logged in `RunNotes`.

### 5. Optional Streamlit UI (`src/scout/app.py`)
- **Checkpoint persistence across reruns:** Streamlit re-executes scripts on every interaction, so `get_cached_graph(replay_only)` caches the compiled `StateGraph` and `MemorySaver` via `@st.cache_resource`, while `thread_id`, `pending_interrupt`, `route_events`, and `result` live in `st.session_state`.
- **Interactive HITL & dashboard:** Streams live `[node]` and `[route]` updates inside `st.status`, renders a `clarification_form` when `pending_interrupt` is active (resuming via `Command(resume=answers)` on the same `thread_id`), and presents 4 tabs: **Brief** (with expandable `evidence_ids` posting details), **Metrics & Postings** (KPIs, top skills, filterable postings table), **Run Notes & Trace**, and **Export** (`brief.json`, `brief.md`, `trace.md` downloads).

---

## Project Layout

```text
├── README.md
├── .env.example
├── .gitignore
├── pyproject.toml              # Pytest (pythonpath=["src"]) & Ruff (target-version py312, line-length 100)
├── requirements.txt            # Core CLI, LangGraph, LangChain & Anthropic (+ optional Google) dependencies
├── requirements-ui.txt         # Optional Streamlit UI dependencies (-r requirements.txt + streamlit)
├── docs/
│   ├── graph.md                # Mermaid graph exported via draw_mermaid() + runtime reference
│   └── WRITEUP.md              # Technical write-up draft (architecture, HITL, failure modes, next steps)
├── samples/
│   ├── clear_data_analyst_bangalore/
│   │   ├── request.json
│   │   ├── brief.json
│   │   ├── brief.md
│   │   ├── raw_postings.json
│   │   └── trace.md
│   └── ambiguous_engineer_texas/
│       ├── request.json
│       ├── clarifications.json
│       ├── brief.json
│       ├── brief.md
│       ├── raw_postings.json
│       └── trace.md
├── src/scout/
│   ├── config.py               # Typed Settings loaded from .env
│   ├── schemas.py              # Pydantic v2 domain & Adzuna models
│   ├── state.py                # ScoutState, BatchTaskState, reducers
│   ├── routing.py              # Pure conditional edge & Send functions
│   ├── llm.py                  # Provider-agnostic model factory + invoke_structured
│   ├── graph.py                # StateGraph wiring + MemorySaver (JsonPlusSerializer)
│   ├── cli.py                  # CLI entrypoint, step_graph, trace.md & sample writers
│   ├── app.py                  # Streamlit UI over step_graph + @st.cache_resource
│   ├── tools/adzuna.py         # AdzunaClient, cache/replay, @tool search_jobs
│   ├── analytics/              # dedupe.py, salary.py, skills.py, confidence.py
│   ├── nodes/                  # intake.py, search.py, analysis.py, brief.py
│   └── prompts/                # One prompt module per LLM step
└── tests/                      # Offline unit, integration & UI tests + FakeJobsClient + adzuna_real_sample.json
```

---

## Local Setup

1. Create and activate a Python virtual environment (Python 3.12 recommended; Ruff targets `py312` in `pyproject.toml`):

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux (bash):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional, for the Streamlit UI: `pip install -r requirements-ui.txt`)*

2. Configure environment variables:

Windows (PowerShell):
```powershell
copy .env.example .env
```

macOS / Linux (bash):
```bash
cp .env.example .env
```

Set your credentials in `.env` (gitignored):
- `LLM_PROVIDER=anthropic` (primary; `google_genai` is also supported as an optional alternative in `src/scout/llm.py` and `requirements.txt`)
- `MODEL_FAST` and `MODEL_STRONG` (defaults in `.env.example`: `claude-haiku-5-5` and `claude-sonnet-5-5`)
- `ANTHROPIC_API_KEY` (or `GOOGLE_API_KEY` if switching `LLM_PROVIDER=google_genai`)
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`

3. Run the offline test suite and linter (no API keys required):

```bash
pytest -v
ruff check .
```

---

## Running the CLI, Samples & Streamlit UI

Set `PYTHONPATH=src` before running module commands.

### Sample 1: Clear Request (`Data Analyst, Bangalore`)

Windows (PowerShell):
```powershell
$env:PYTHONPATH='src'
python -m scout.cli --role "Data Analyst" --location "Bangalore" --output-dir samples/clear_data_analyst_bangalore --save-sample --verbose
```

macOS / Linux (bash):
```bash
export PYTHONPATH=src
python -m scout.cli --role "Data Analyst" --location "Bangalore" --output-dir samples/clear_data_analyst_bangalore --save-sample --verbose
```

Observed live run ([samples/clear_data_analyst_bangalore/](samples/clear_data_analyst_bangalore/)):
- Resolved immediately (`route_clarity -> clear`, 0 pauses) to `country="in"`, `where="Bangalore"`.
- Fetched `154` deduplicated postings, filtered `79` relevant across `2` `Send` batches (`40` + `39`), found `8` disclosed salaries (`INR 1,525,000` median, `Low` confidence), and triggered `1` `verify_brief` retry (`issues=1`, `route_brief_valid -> rewrite`; specific mismatch reason not persisted in `trace.md`) before passing.

### Sample 2: Ambiguous Request (`Engineer, Texas`)

Windows (PowerShell):
```powershell
$env:PYTHONPATH='src'
python -m scout.cli --role "Engineer" --location "Texas" --output-dir samples/ambiguous_engineer_texas --save-sample --verbose
```

macOS / Linux (bash):
```bash
export PYTHONPATH=src
python -m scout.cli --role "Engineer" --location "Texas" --output-dir samples/ambiguous_engineer_texas --save-sample --verbose
```

Observed live run ([samples/ambiguous_engineer_texas/](samples/ambiguous_engineer_texas/)):
- Paused at `ask_user` (`round=1`, 3 targeted questions) and resumed on the same `thread_id` via `Command(resume=["Software Engineer", "Austin, TX", "Austin, TX"])`, recording clarifications and the repeated-location assumption in `RunNotes`.
- Fetched `180` deduplicated postings, filtered `163` relevant across `5` parallel `Send` batches (`40, 40, 40, 40, 3`), excluded `1` non-annual outlier, computed `USD 169,050` median across `32` disclosed postings (`High` confidence), and triggered `1` `verify_brief` retry (`issues=1`, `route_brief_valid -> rewrite`; specific mismatch reason not persisted in `trace.md`) before passing.

### CLI Flags
- `--role`, `--location`: required hiring role and target geography.
- `--seniority`, `--remote` (`remote|hybrid|onsite|any`), `--currency`: optional request constraints.
- `--replay`: read Adzuna search responses only from `.cache/` (zero live Adzuna network requests). Note: `.cache/` is gitignored and no sample caches are committed, so on a fresh clone `--replay` will raise a cache miss until at least one live run populates `.cache/`; `--replay` also covers Adzuna HTTP responses only—LLM steps still require `ANTHROPIC_API_KEY` (use `pytest -v` for fully offline checks).
- `--verbose`: stream live `[node]` and `[route]` updates during execution.
- `--output-dir <path>`: write `brief.json`, `brief.md`, and `trace.md` (defaults to `output/run-<thread_id[:8]>`).
- `--save-sample`: also export `request.json`, `clarifications.json` (if paused), and trimmed `raw_postings.json`.
- `--thread-id <id>`: optional LangGraph checkpoint thread ID.

### Streamlit Web UI

Windows (PowerShell):
```powershell
pip install -r requirements-ui.txt
$env:PYTHONPATH='src'
streamlit run src/scout/app.py
```

macOS / Linux (bash):
```bash
pip install -r requirements-ui.txt
export PYTHONPATH=src
streamlit run src/scout/app.py
```

---

## Evaluation Mapping

See [docs/graph.md](docs/graph.md) for the raw Mermaid export from `build_graph().get_graph().draw_mermaid()`.

| Evaluation Area | Key Files |
| :--- | :--- |
| Graph Architecture & State Design | [src/scout/graph.py](src/scout/graph.py), [src/scout/state.py](src/scout/state.py), [src/scout/schemas.py](src/scout/schemas.py), [src/scout/routing.py](src/scout/routing.py), [docs/graph.md](docs/graph.md) |
| Human-in-the-Loop Pause & Edge Cases | [src/scout/nodes/intake.py](src/scout/nodes/intake.py), [src/scout/cli.py](src/scout/cli.py), [tests/test_interrupt_resume.py](tests/test_interrupt_resume.py), [tests/test_edge_cases.py](tests/test_edge_cases.py) |
| Output Quality & Grounded Analytics | [src/scout/analytics/salary.py](src/scout/analytics/salary.py), [src/scout/analytics/skills.py](src/scout/analytics/skills.py), [src/scout/analytics/confidence.py](src/scout/analytics/confidence.py), [src/scout/analytics/dedupe.py](src/scout/analytics/dedupe.py), [src/scout/nodes/brief.py](src/scout/nodes/brief.py), [tests/test_analytics.py](tests/test_analytics.py), [tests/test_brief.py](tests/test_brief.py) |
| Prompting & Structured Output | [src/scout/llm.py](src/scout/llm.py), [src/scout/prompts/](src/scout/prompts/), [src/scout/nodes/search.py](src/scout/nodes/search.py), [src/scout/nodes/analysis.py](src/scout/nodes/analysis.py) |
| Adzuna Integration & Resilience | [src/scout/tools/adzuna.py](src/scout/tools/adzuna.py), [tests/fake_jobs.py](tests/fake_jobs.py), [tests/test_adzuna_tool.py](tests/test_adzuna_tool.py) |
| Sample Runs & Write-Up | [samples/](samples/), [docs/WRITEUP.md](docs/WRITEUP.md) |
| Streamlit UI | [src/scout/app.py](src/scout/app.py), [tests/test_ui.py](tests/test_ui.py), [requirements-ui.txt](requirements-ui.txt) |

---

## Known Limitations

- **Truncated descriptions in Adzuna search results:** Adzuna's search endpoint truncates `description` at 500 characters in observed search responses (measured min/median/max = 500 characters across every posting in both committed `raw_postings.json` samples), so skills mentioned later in long job descriptions are missed.
- **No supply-side data:** Adzuna reflects open job postings (employer demand), not candidate supply, application volume, or talent pool availability. Every brief explicitly states this in `RunNotes.assumptions`.
- **Predicted salaries:** Adzuna flags modeled salary estimates with `salary_is_predicted="1"`. We exclude predicted values from disclosed pay percentiles, which can leave `disclosed_count` small even when total volume is high.
- **Loose keyword matching in job-board search:** Adzuna `what` queries match broadly across titles and descriptions; `filter_relevance` and `extract_batch` filter out off-target postings, reducing final `relevant_count` below `total_fetched`.
- **In-memory checkpointer (`MemorySaver`):** Paused threads live in process memory within a single CLI or cached Streamlit session rather than persisting across separate OS process restarts (swapping in `SqliteSaver` or `PostgresSaver` in `build_graph` would enable cross-process resume).
- **Salary stats on small `n` and disclosure representativeness:** Markets with low pay disclosure (e.g., `8` disclosed out of `79` in the Bangalore sample) yield `Low` confidence and wider dispersion; furthermore, confidence tags reflect sample size and IQR stability, not whether salary-disclosing postings are representative of non-disclosing roles (e.g., `32` disclosed of `163` relevant postings in the Texas sample).
- **`>200`-postings coverage:** The `>200`-postings parallel `Send` fan-out path (`EXTRACT_BATCH_SIZE = 40`) is covered in automated tests ([tests/test_analysis.py](tests/test_analysis.py), [tests/test_edge_cases.py](tests/test_edge_cases.py)), whereas the two committed live samples contain `79` and `163` relevant postings.
