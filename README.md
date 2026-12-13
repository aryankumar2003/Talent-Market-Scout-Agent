# Talent Market Scout Agent

A human-in-the-loop **LangGraph** and **LangChain** agent that turns a hiring request into an evidence-backed talent market brief using live job postings from the Adzuna API.

Every number in the final brief (demand volume, employer concentration, posting age, annual compensation percentiles, skill shares, and confidence tags) is computed deterministically in pure Python ([src/scout/analytics/](src/scout/analytics/)) and verified against fetched postings ([verify_brief](src/scout/nodes/brief.py)), while LLMs handle ambiguity detection, tool-calling query selection, per-posting fact extraction, skill synonym clustering, and structured narrative synthesis.

---

## System Architecture

```mermaid
flowchart LR
    subgraph UI["Interfaces (Thin Entrypoints)"]
        CLI["CLI: src/scout/cli.py\n(--role, --location, --verbose, --replay)"]
        ST["Optional Streamlit UI: src/scout/app.py\n(feat/streamlit-ui branch)"]
        RUNNER["Shared Runner: step_graph()\n(stream_mode='updates' + Command resume)"]
        CLI --> RUNNER
        ST --> RUNNER
    end

    subgraph GRAPH["LangGraph Orchestrator (src/scout/graph.py)"]
        STATE["ScoutState (TypedDict)\nmerge_postings | add_messages | operator.add"]
        CP["MemorySaver Checkpointer\n(JsonPlusSerializer + thread_id)"]
        NODES["Nodes: intake | search | analysis | brief"]
        ROUTERS["Pure Routers (src/scout/routing.py)\nroute_clarity | route_enough | fan_out_batches | route_brief_valid"]
        RUNNER <--> CP
        CP <--> NODES
        NODES <--> STATE
        NODES --> ROUTERS
    end

    subgraph LLM_LAYER["LLM Layer (src/scout/llm.py + prompts/)"]
        STRONG["Strong Tier (MODEL_STRONG)\nassess_request, merge_answers, plan_search,\nbroaden, cluster_skills, write_brief"]
        FAST["Fast Tier (MODEL_FAST)\nfetch (bind_tools), filter_relevance,\nextract_batch (parallel Send)"]
        GUARD["invoke_structured()\n.with_retry() + fallback_model"]
        STRONG --> GUARD
        FAST --> GUARD
    end

    subgraph TOOLS["Job Search & Resilience (src/scout/tools/adzuna.py)"]
        TOOL["@tool search_jobs\n(response_format='content_and_artifact')"]
        CLIENT["AdzunaClient / FakeJobsClient\n(httpx timeouts + tenacity backoff + secret scrubbing)"]
        CACHE[("SHA-256 Disk Cache\n.cache/ (--replay offline)")]
        TOOL --> CLIENT
        CLIENT <--> CACHE
    end

    subgraph ANALYTICS["Deterministic Analytics (No LLM / No LangGraph)"]
        DEDUPE["dedupe.py\nID + normalized signature"]
        SAL["salary.py\nmidpoints, country floors, 10x outlier filter, P25/50/75"]
        SKILLS["skills.py\nsymbol-safe norm, aliases, once-per-posting sets"]
        CONF["confidence.py\nHigh / Medium / Low thresholds"]
    end

    subgraph OUT["Outputs"]
        ART["brief.json | brief.md | trace.md\n(+ optional sample artifacts)"]
    end

    NODES <--> LLM_LAYER
    NODES <--> TOOL
    NODES --> ANALYTICS
    RUNNER --> OUT
```

### Key Architectural Boundaries
- **LLMs read and write; Python computes and routes:** All conditional branching ([src/scout/routing.py](src/scout/routing.py)) consists of pure functions over state with zero LLM calls. All counts, percentiles, shares, and confidence tags live in [src/scout/analytics/](src/scout/analytics/) with zero LLM or LangGraph imports.
- **Tool-calling vs. structured output isolation:** `bind_tools` is used exclusively inside `fetch_node`, while `with_structured_output` (using native `method="json_schema"` for Anthropic `ChatAnthropic`) is used everywhere else—never both on the same call.
- **Lean LLM context via `content_and_artifact`:** `search_jobs` returns only a one-line summary (`fetched=X, new_after_dedupe=Y, total_available=Z`) to the model while full normalized `Posting` records travel inside `ToolMessage.artifact` to `collect_dedupe`.

---

## End-to-End Execution Flow

```mermaid
flowchart TD
    START(["Start (HiringRequest)"]) --> INTAKE["intake\nNormalize inputs, init counters"]
    INTAKE --> ASSESS["assess_request (Strong LLM)\nRole family + supported Adzuna country guard"]

    ASSESS --> R_CLARITY{"route_clarity\nClear & supported country,\nor round >= 2?"}
    R_CLARITY -->|"unclear & round < 2"| ASK["ask_user\ninterrupt() ONLY (no LLM)"]
    ASK -.->|"Command(resume=answers)"| MERGE["merge_answers (Strong LLM)\nPair Q&A, update request & assumptions"]
    MERGE --> ASSESS

    R_CLARITY -->|"clear (or cap reached)"| PLAN["plan_search (Strong LLM)\nTitle variants, max_days_old, target_postings"]
    PLAN --> FETCH["fetch (Fast LLM + bind_tools)\nBounded loop: max 8 calls/round, 6 pages, 50/page"]
    FETCH --> COLLECT["collect_dedupe (Code)\nExtract ToolMessage artifacts into raw_postings"]
    COLLECT --> FILTER["filter_relevance (Fast LLM)\nTitle-level batch pass (100/batch)"]

    FILTER --> R_ENOUGH{"route_enough\nrelevant >= 30\nor retry_count >= 2?"}
    R_ENOUGH -->|"too few & retries left"| BROADEN["broaden (Strong LLM + Code)\nRetry 1: title variants, drop seniority, widen days\nRetry 2: widen location (city -> region -> country)"]
    BROADEN --> FETCH

    R_ENOUGH -->|"enough (or cap reached)"| DISPATCH["dispatch (Code)\nPrepare 40-posting batches"]
    DISPATCH -->|"fan_out_batches: 0 relevant"| AGG["aggregate\n1 LLM skill-cluster call + deterministic Stats"]
    DISPATCH -->|"fan_out_batches: Send x N"| EXTRACT["extract_batch (Fast LLM, parallel)\nExtract facts, validate IDs, re-queue missing"]
    EXTRACT --> AGG

    AGG --> WRITE["write_brief (Strong LLM)\nFacts sheet -> BriefDraft (or insufficient_data if 0)"]
    WRITE --> VERIFY["verify_brief (Code)\nCheck numbers, metric_key, confidence, evidence_ids"]
    VERIFY --> R_BRIEF{"route_brief_valid\nMismatch & attempts <= 1?"}
    R_BRIEF -->|"rewrite (max 1 retry)"| WRITE
    R_BRIEF -->|"render (or template-repaired)"| RENDER["render (Code)\nFormat brief.json & brief.md"]
    RENDER --> END_NODE(["End"])
```

---

## Pipeline Details

### 1. Intake & Human-in-the-Loop Clarification (`src/scout/nodes/intake.py`)
- **Operational clarity:** A request is treated as clear only when the role maps to one job title family **and** the location resolves to one of the 19 supported Adzuna country codes (`at`, `au`, `be`, `br`, `ca`, `ch`, `de`, `es`, `fr`, `gb`, `in`, `it`, `mx`, `nl`, `nz`, `pl`, `sg`, `us`, `za`) plus a specific `where` query.
- **Deterministic country guard:** Even if an LLM marks an unsupported country (e.g., `"jp"`) as clear, `_apply_country_guard` overrides `is_clear=False` and prompts for a supported market.
- **Safe `interrupt()` placement:** LangGraph restarts an interrupted node from line 1 on resume, so `ask_user_node` contains **only** `interrupt({"questions": ..., "round": ...})` with zero LLM calls. Clarification loops back through `route_clarity` and is capped at **2 rounds** (`MAX_CLARIFICATION_ROUNDS = 2`), after which the agent records an assumption and proceeds.

### 2. Bounded Search & Broadening Ladder (`src/scout/nodes/search.py`, `src/scout/tools/adzuna.py`)
- **Hard caps:** `MAX_TOOL_CALLS_PER_ROUND = 8`, `MAX_PAGES_PER_VARIANT = 6`, `RESULTS_PER_PAGE = 50`.
- **Deduplication (`analytics/dedupe.py`):** The `raw_postings` reducer (`merge_postings`) deduplicates first by Adzuna `id` (coercing mixed string/integer IDs) and second by normalized `(title, company, location)` signature.
- **Broaden ladder (`broaden_node`):** Triggered by `route_enough` when `relevant_count < 30` and `retry_count < 2`:
  - **Retry 1:** Adds LLM-proposed title synonyms, drops seniority constraints, and widens `max_days_old` (e.g., `30 -> 60`).
  - **Retry 2:** Widens `where` geographically (`city -> state/region -> country`) and sets `max_days_old >= 90`.
  - Every broadening step is appended to `assumptions` so scope changes remain visible in `RunNotes`.
- **API resilience:** `AdzunaClient` uses `httpx` timeouts, `tenacity` exponential backoff on HTTP `429`, `5xx`, and timeouts, SHA-256 disk caching in `.cache/`, `--replay` offline mode, and secret scrubbing so `app_id` / `app_key` never leak into errors, cache files, or `redirect_url` (`utm_source`).

### 3. Parallel Extraction & Deterministic Analytics (`src/scout/nodes/analysis.py`, `src/scout/analytics/`)
- **Parallel `Send` extraction:** `fan_out_batches` splits relevant postings into uniform 40-posting batches (`EXTRACT_BATCH_SIZE = 40`). Each `extract_batch` worker extracts `relevant`, `raw_skills`, `seniority`, and `remote_flag`, validates returned IDs against its input batch, re-queues any omitted IDs once, and falls back safely if a batch or ID fails persistently.
- **Skill canonicalization (`analytics/skills.py`):** Lowercases and cleans raw skills while preserving symbolic tech tokens (`c++`, `c#`, `.net`, `node.js`, `ci/cd`), applies `SEED_SKILL_ALIASES` (`postgres -> postgresql`, `js -> javascript`, `k8s -> kubernetes`, etc.), runs **one** post-fan-in LLM clustering call (`SkillClusterMap`) over the top ~80 normalized terms, and counts each canonical skill **at most once per posting** using sets.
- **Compensation (`analytics/salary.py`):** Uses midpoint `(salary_min + salary_max) / 2` in local currency (no FX conversion), separates `salary_is_predicted=True` estimates into `predicted_only_count`, excludes hourly/monthly values below per-country annual floors (`COUNTRY_ANNUAL_SALARY_FLOOR`) and single outliers above `10x` the median of remaining disclosed postings, and computes `P25`, `median`, `P75`, and `IQR/median`.
- **Confidence thresholds (`analytics/confidence.py`):**
  - `High`: `n >= 30` and stable (`salary_iqr_over_median <= 0.50` for salary metrics).
  - `Medium`: `10 <= n < 30`, or `n >= 30` with unstable dispersion (`IQR/median > 0.50`).
  - `Low`: `n < 10`, or `disclosed_count == 0` (including predicted-only salaries).

### 4. Brief Synthesis, Grounding Check & Output (`src/scout/nodes/brief.py`)
- **Facts sheet & `RunNotes`:** The strong LLM generates only `BriefDraft` (`summary`, `insights`, `recommendations`, `hiring_outlook`) from the computed `Stats` facts sheet, while code assembles `status` and `RunNotes` (clarifications, fetched/relevant/analysed counts, broaden retries, assumptions including demand-only disclosure, and errors).
- **Zero & thin data:** When `relevant_count == 0`, `write_brief` outputs `status="insufficient_data"` with `hiring_outlook=None` and `recommendations=None`. When `1 <= relevant_count < 10`, all insights carry `Low` confidence and `hiring_outlook.reason` must state the thin evidence.
- **Verification loop (`verify_brief`):** Extracts numbers (handling commas, `k`/`M` suffixes, and percentage rounding) and checks every insight's `metric_key`, `n_postings`, `confidence`, and `evidence_ids` against `Stats`. On mismatch, it routes back to `write_brief` once with targeted feedback; if mismatches persist after retry, only the failing field(s) are replaced with deterministic facts-sheet templates and a run note is added.

---

## Project Layout

```text
├── README.md
├── .env.example
├── requirements.txt            # Core CLI & LangGraph dependencies
├── requirements-ui.txt         # Optional Streamlit UI extension
├── pyproject.toml              # Pytest & Ruff configuration
├── docs/
│   ├── graph.md                # Mermaid graph exported via draw_mermaid()
│   └── WRITEUP.md              # Technical write-up draft
├── samples/
│   ├── clear_data_analyst_bangalore/
│   └── ambiguous_engineer_texas/
├── src/scout/
│   ├── config.py               # Typed Settings loaded from .env
│   ├── schemas.py              # Pydantic v2 domain & Adzuna models
│   ├── state.py                # ScoutState, BatchTaskState, reducers
│   ├── routing.py              # Pure conditional edge & Send functions
│   ├── llm.py                  # Provider-agnostic model factory + retries
│   ├── graph.py                # StateGraph wiring + MemorySaver
│   ├── cli.py                  # CLI entrypoint, step_graph, trace.md writer
│   ├── app.py                  # Optional Streamlit UI (feat/streamlit-ui)
│   ├── tools/adzuna.py         # AdzunaClient, cache/replay, @tool search_jobs
│   ├── analytics/              # dedupe.py, salary.py, skills.py, confidence.py
│   ├── nodes/                  # intake.py, search.py, analysis.py, brief.py
│   └── prompts/                # One prompt module per LLM step
└── tests/                      # 89 offline unit, integration & UI tests
```

---

## Local Setup

1. Create and activate a Python 3.12 virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Configure environment variables:

```powershell
copy .env.example .env
```

Set your credentials in `.env` (gitignored):
- `LLM_PROVIDER=anthropic` (or `google_genai`)
- `MODEL_FAST` and `MODEL_STRONG` (defaults in `.env.example`: `claude-haiku-5-5` and `claude-sonnet-5-5`)
- `ANTHROPIC_API_KEY` (or `GOOGLE_API_KEY` if switching provider)
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`

3. Run tests and linter (offline, no API keys required):

```powershell
pytest -v
ruff check .
```

---

## Running the Samples & CLI Flags

Set `PYTHONPATH=src` before running module commands.

### Sample 1: Clear Request (`Data Analyst, Bangalore`)

```powershell
$env:PYTHONPATH='src'
python -m scout.cli --role "Data Analyst" --location "Bangalore" --output-dir samples/clear_data_analyst_bangalore --save-sample --verbose
```

Observed live run ([samples/clear_data_analyst_bangalore/](samples/clear_data_analyst_bangalore/)):
- Resolved immediately (`route_clarity -> clear`, 0 pauses) to `country="in"`, `where="Bangalore"`.
- Fetched `154` deduplicated postings, filtered `79` relevant, analysed `79` across 2 `Send` batches (`40` + `39`), `8` disclosed salaries (`INR 1,525,000` median, `Low` confidence), and passed `verify_brief` after 1 targeted rewrite.

### Sample 2: Ambiguous Request (`Engineer, Texas`)

```powershell
$env:PYTHONPATH='src'
python -m scout.cli --role "Engineer" --location "Texas" --output-dir samples/ambiguous_engineer_texas --save-sample --verbose
```

Observed live run ([samples/ambiguous_engineer_texas/](samples/ambiguous_engineer_texas/)):
- Paused at `ask_user` (`round=1`, 3 targeted questions), resumed on the same `thread_id` with `Command(resume=["Software Engineer", "Austin, TX", ...])`.
- Fetched `180` deduplicated postings, filtered `163` relevant, analysed `163` across 5 parallel `Send` batches (`40, 40, 40, 40, 3`), excluded `1` non-annual outlier, computed `USD 169,050` median across `32` disclosed postings (`High` confidence), and passed `verify_brief` after 1 rewrite.

### CLI Flags
- `--role`, `--location`: required hiring role and target geography.
- `--seniority`, `--remote` (`remote|hybrid|onsite|any`), `--currency`: optional request constraints.
- `--replay`: read only from `.cache/` (zero live Adzuna network requests).
- `--verbose`: stream live `[node]` and `[route]` updates during execution.
- `--output-dir <path>`: write `brief.json`, `brief.md`, and `trace.md` (defaults to `output/run-<thread_id>`).
- `--save-sample`: also export `request.json`, `clarifications.json` (if paused), and trimmed `raw_postings.json`.
- `--thread-id <id>`: optional LangGraph checkpoint thread ID.

### Optional Streamlit UI (`feat/streamlit-ui` branch)

An optional local web UI sits on top of `step_graph` and `MemorySaver` (`@st.cache_resource`), supporting live routing logs, interactive HITL clarification forms, evidence inspection, and JSON/Markdown downloads:

```powershell
pip install -r requirements-ui.txt
$env:PYTHONPATH='src'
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
| Optional UI (`feat/streamlit-ui`) | [src/scout/app.py](src/scout/app.py), [tests/test_ui.py](tests/test_ui.py), [requirements-ui.txt](requirements-ui.txt) |

---

## Known Limitations

- **Truncated descriptions in Adzuna search results:** Adzuna's search endpoint truncates `description` around ~500 characters, so skills mentioned near the bottom of long job descriptions are missed.
- **No supply-side data:** Adzuna reflects open job postings (employer demand), not candidate supply, application volume, or talent pool availability. Every brief explicitly states this in `RunNotes.assumptions`.
- **Predicted salaries:** Adzuna flags modeled salary estimates with `salary_is_predicted="1"`. We exclude predicted values from disclosed pay percentiles, which can leave `disclosed_count` small even when total volume is high.
- **Loose keyword matching in job-board search:** Adzuna `what` queries match broadly across titles and descriptions; `filter_relevance` and `extract_batch` filter out off-target postings, reducing final `relevant_count` below `total_fetched`.
- **In-memory checkpointer (`MemorySaver`):** Paused threads live in process memory within a single CLI or cached Streamlit session rather than persisting across separate OS process restarts (swapping in `SqliteSaver` or `PostgresSaver` in `build_graph` would enable cross-process resume).
- **Salary stats on small `n`:** Markets with low pay disclosure (e.g., 8 disclosed out of 79 in the Bangalore sample) yield `Low` confidence and wider dispersion; percentiles on small samples are directional rather than definitive benchmarks.
