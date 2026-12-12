# Talent Market Scout Agent

A CLI-based, human-in-the-loop LangGraph and LangChain agent that turns a hiring request into an evidence-backed talent market brief using live job postings from the Adzuna API.

Every numeric claim in the final brief is computed in deterministic Python (`analytics/`) and verified against real fetched postings (`verify_brief`), while LLMs handle ambiguity detection, tool-calling search selection, per-posting skill/seniority extraction, synonym clustering, and structured narrative synthesis.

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

## Running the Samples

Set `PYTHONPATH=src` (or run from an environment with `src` on `PYTHONPATH`).

### Sample 1: Clear Request (No Pause)

```powershell
$env:PYTHONPATH='src'
python -m scout.cli --role "Data Analyst" --location "Bangalore" --output-dir samples/clear_data_analyst_bangalore --save-sample --verbose
```

Expected behavior: resolves immediately to `country="in"`, `where="Bangalore"` (`route_clarity -> clear`), skips `ask_user`, fetches postings, runs parallel `extract_batch` workers, computes `Stats`, verifies the brief, and writes `brief.json`, `brief.md`, `trace.md`, `request.json`, and `raw_postings.json`.

### Sample 2: Ambiguous Request (Pauses & Resumes)

```powershell
$env:PYTHONPATH='src'
python -m scout.cli --role "Engineer" --location "Texas" --output-dir samples/ambiguous_engineer_texas --save-sample --verbose
```

Expected behavior: pauses at `ask_user` via LangGraph `interrupt()` and prints targeted questions (engineering discipline, city vs. statewide Texas, optional preferences). After entering answers at the CLI prompt, it resumes on the exact same `thread_id` via `Command(resume=...)` and saves `clarifications.json` alongside `brief.*`, `trace.md`, `request.json`, and `raw_postings.json`.

### Replay & Cache Flags
- `--replay`: uses cached Adzuna responses in `.cache/` only without making live Adzuna network requests.
- `--verbose`: streams live node execution and conditional routing decisions to stdout.
- `--output-dir <path>`: overrides the default `output/run-<thread_id>` directory.

### Optional Streamlit UI (`feat/streamlit-ui` branch)

An optional local web UI sits on top of the same LangGraph `step_graph` runner and `MemorySaver` checkpointer:

```powershell
pip install -r requirements-ui.txt
$env:PYTHONPATH='src'
streamlit run src/scout/app.py
```

## Architecture & Evaluation Mapping

See [docs/graph.md](docs/graph.md) for the live Mermaid diagram generated via `graph.get_graph().draw_mermaid()`.

| Evaluation Area | Key Files |
| :--- | :--- |
| Graph Architecture & State Design | [src/scout/graph.py](src/scout/graph.py), [src/scout/state.py](src/scout/state.py), [src/scout/schemas.py](src/scout/schemas.py), [src/scout/routing.py](src/scout/routing.py), [docs/graph.md](docs/graph.md) |
| Human-in-the-Loop Pause & Edge Cases | [src/scout/nodes/intake.py](src/scout/nodes/intake.py), [src/scout/cli.py](src/scout/cli.py), [tests/test_interrupt_resume.py](tests/test_interrupt_resume.py), [tests/test_edge_cases.py](tests/test_edge_cases.py) |
| Output Quality & Grounded Analytics | [src/scout/analytics/salary.py](src/scout/analytics/salary.py), [src/scout/analytics/skills.py](src/scout/analytics/skills.py), [src/scout/analytics/confidence.py](src/scout/analytics/confidence.py), [src/scout/analytics/dedupe.py](src/scout/analytics/dedupe.py), [src/scout/nodes/brief.py](src/scout/nodes/brief.py), [tests/test_analytics.py](tests/test_analytics.py), [tests/test_brief.py](tests/test_brief.py) |
| Prompting & Structured Output | [src/scout/llm.py](src/scout/llm.py), [src/scout/prompts/](src/scout/prompts/), [src/scout/nodes/search.py](src/scout/nodes/search.py), [src/scout/nodes/analysis.py](src/scout/nodes/analysis.py) |
| Adzuna Integration & Resilience | [src/scout/tools/adzuna.py](src/scout/tools/adzuna.py), [tests/fake_jobs.py](tests/fake_jobs.py), [tests/test_adzuna_tool.py](tests/test_adzuna_tool.py) |
| Sample Runs & Write-Up | [samples/](samples/), [docs/WRITEUP.md](docs/WRITEUP.md) |

## Design Decisions

- **LLM reads and writes; Python computes and routes:** Conditional edges (`route_clarity`, `route_enough`, `route_brief_valid`) are pure state functions in `routing.py`, and all salary percentiles, skill counts, employer shares, and confidence tags are computed deterministically in `analytics/`.
- **Clean `interrupt()` boundary:** `ask_user` contains only LangGraph's `interrupt()` call reading `pending_questions` from state; LLM work stays in `assess_request` and `merge_answers` so resuming never re-executes LLM calls. Clarification loops are capped at 2 rounds via `route_clarity`.
- **`content_and_artifact` tool pattern:** `search_jobs` returns a one-line count summary (`fetched`, `new_after_dedupe`, `total_available`) to the LLM while carrying normalized `Posting` objects in `ToolMessage.artifact` for `collect_dedupe` to merge and deduplicate into state.
- **Uniform `Send` batch extraction + re-queue:** Relevant postings are fanned out in 40-posting batches via LangGraph `Send`; `extract_batch` validates returned IDs against each batch, re-queues omitted postings once, and feeds a single post-fan-in LLM skill-clustering call (`top_normalized_skills` + `SEED_SKILL_ALIASES`).
- **Numeric grounding check (`verify_brief`):** Extracts numbers and insight attributions (`metric_key`, `confidence`, `n_postings`, `evidence_ids`) from the generated brief, retrying once with mismatch feedback before repairing any still-ungrounded fields with deterministic facts-sheet templates.

## Known Limitations

- **Truncated descriptions in Adzuna search results:** Adzuna's search endpoint truncates `description` around ~500 characters, so skills mentioned near the bottom of long job descriptions are missed.
- **No supply-side data:** Adzuna reflects open job postings (employer demand), not candidate supply, application volume, or talent pool availability. Every brief explicitly notes this in `RunNotes.assumptions`.
- **Predicted salaries:** Adzuna flags modeled salary estimates with `salary_is_predicted="1"`. We exclude predicted values from disclosed pay percentiles, which can leave `disclosed_count` small even when total volume is high.
- **Loose keyword matching in job-board search:** Adzuna `what` queries match broadly across titles and descriptions; `filter_relevance` and `extract_batch` filter out off-target postings, reducing final `relevant_count` below `total_fetched`.
- **In-memory checkpointer (`MemorySaver`):** Paused threads live in process memory within a single CLI session rather than persisting across separate OS process restarts (swapping in `SqliteSaver` or `PostgresSaver` in `build_graph` would enable cross-process resume).
- **Salary stats on small `n`:** Markets with low pay disclosure (e.g., 8 disclosed out of 79 in our Bangalore sample) yield `Low` confidence and wider dispersion; percentiles on small samples are directional rather than definitive benchmarks.
