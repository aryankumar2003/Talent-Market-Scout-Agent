# Talent Market Scout Agent

A CLI-based, human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief using live job postings from the Adzuna API.

## Local Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Fill in `ANTHROPIC_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in `.env` before running live queries.

## Project Status

Currently at **Phase 0 (Scaffold)**. Modules for schemas, analytics, Adzuna tools, LangGraph workflow, and CLI will be added in subsequent phases.

## Checks

```powershell
pytest
ruff check .
```
