"""Runtime configuration loader for the Talent Market Scout Agent.

Purpose: Loads environment variables from `.env` and exposes typed runtime settings.
Inputs: Process environment variables and an optional `.env` file in the working directory.
Outputs: Immutable `Settings` object consumed by the LLM factory, API client, and CLI.
Why it exists: Centralizes configuration and secrets lookup without hardcoding model IDs
or credentials inside application logic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Operational defaults that do not hide secrets or model IDs.
DEFAULT_LLM_PROVIDER = "anthropic"
DEFAULT_ADZUNA_COUNTRY = "us"
DEFAULT_CACHE_DIR = ".cache"
DEFAULT_OUTPUT_DIR = "output"

# Supported Adzuna country codes (lowercase ISO-style codes used in Adzuna API paths).
SUPPORTED_ADZUNA_COUNTRIES: frozenset[str] = frozenset(
    {
        "at",
        "au",
        "be",
        "br",
        "ca",
        "ch",
        "de",
        "es",
        "fr",
        "gb",
        "in",
        "it",
        "mx",
        "nl",
        "nz",
        "pl",
        "sg",
        "us",
        "za",
    }
)


@dataclass(frozen=True)
class Settings:
    """Typed application settings loaded from environment variables."""

    llm_provider: str
    model_fast: str | None
    model_strong: str | None
    anthropic_api_key: str | None
    google_api_key: str | None
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    adzuna_default_country: str
    cache_dir: Path
    output_dir: Path

    def require_llm_config(self) -> tuple[str, str, str]:
        """Validate that LLM provider, model IDs, and API key are configured."""
        missing: list[str] = []
        if not self.model_fast:
            missing.append("MODEL_FAST")
        if not self.model_strong:
            missing.append("MODEL_STRONG")
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            missing.append("ANTHROPIC_API_KEY")
        if self.llm_provider == "google_genai" and not self.google_api_key:
            missing.append("GOOGLE_API_KEY")
        if missing:
            names = ", ".join(missing)
            raise ValueError(f"Missing required LLM configuration in .env: {names}")
        return self.llm_provider, self.model_fast or "", self.model_strong or ""

    def require_adzuna_credentials(self) -> tuple[str, str]:
        """Validate that Adzuna API credentials are present before making live calls."""
        missing: list[str] = []
        if not self.adzuna_app_id:
            missing.append("ADZUNA_APP_ID")
        if not self.adzuna_app_key:
            missing.append("ADZUNA_APP_KEY")
        if missing:
            names = ", ".join(missing)
            raise ValueError(f"Missing required Adzuna credentials in .env: {names}")
        return self.adzuna_app_id or "", self.adzuna_app_key or ""


def load_settings(env_file: Path | str | None = None) -> Settings:
    """Load `.env` (if present) and return a `Settings` instance.

    Does not raise on missing API keys so offline unit tests and `--replay` runs
    can import and configure the package without live credentials.
    """
    load_dotenv(dotenv_path=env_file, override=False)

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip(),
        model_fast=_clean_optional(os.getenv("MODEL_FAST")),
        model_strong=_clean_optional(os.getenv("MODEL_STRONG")),
        anthropic_api_key=_clean_optional(os.getenv("ANTHROPIC_API_KEY")),
        google_api_key=_clean_optional(os.getenv("GOOGLE_API_KEY")),
        adzuna_app_id=_clean_optional(os.getenv("ADZUNA_APP_ID")),
        adzuna_app_key=_clean_optional(os.getenv("ADZUNA_APP_KEY")),
        adzuna_default_country=os.getenv(
            "ADZUNA_DEFAULT_COUNTRY", DEFAULT_ADZUNA_COUNTRY
        )
        .strip()
        .lower(),
        cache_dir=Path(os.getenv("SCOUT_CACHE_DIR", DEFAULT_CACHE_DIR)),
        output_dir=Path(os.getenv("SCOUT_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)),
    )


def _clean_optional(value: str | None) -> str | None:
    """Normalize blank strings to None so missing `.env` keys are detected reliably."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None
