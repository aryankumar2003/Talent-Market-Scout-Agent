"""Provider-agnostic LLM factory and structured-output invocation helpers.

Purpose: Instantiates fast and strong chat models from environment settings and
wraps structured output calls with retries and optional fallback models.
Inputs: `Settings` (from `config.py`), model tier ("fast" | "strong"), and Pydantic schemas.
Outputs: Configured `BaseChatModel` instances and validated Pydantic structured outputs.
Why it exists: Keeps model IDs out of source code and centralizes retry/fallback behavior
so nodes never duplicate provider setup or malformed-JSON handling.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from scout.config import Settings, load_settings

ModelTier = Literal["fast", "strong"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)


def create_chat_model(
    tier: ModelTier,
    settings: Settings | None = None,
    *,
    temperature: float | None = 0.0,
) -> BaseChatModel:
    """Create a chat model for the requested tier using env-configured model IDs."""
    cfg = settings or load_settings()
    provider, fast_model, strong_model = cfg.require_llm_config()
    model_name = fast_model if tier == "fast" else strong_model

    if provider == "anthropic":
        # Claude 5.5 models reject explicit `temperature` in /v1/messages; omit via None.
        return ChatAnthropic(
            model=model_name,
            anthropic_api_key=cfg.anthropic_api_key,
            temperature=None,
            max_retries=2,
        )

    if provider == "google_genai":
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=cfg.google_api_key,
            temperature=0.0 if temperature is None else temperature,
            max_retries=2,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")


def invoke_structured(
    model: Any,
    schema: type[SchemaT],
    messages: Sequence[BaseMessage | tuple[str, str]],
    *,
    fallback_model: Any | None = None,
    max_attempts: int = 2,
) -> SchemaT:
    """Invoke a model with structured Pydantic output, `.with_retry()`, and fallback.

    Supports both LangChain `BaseChatModel` runnables and minimal test stubs that
    expose `.with_structured_output(schema)`.
    """
    candidates = [model] if fallback_model is None else [model, fallback_model]
    last_error: Exception | None = None

    for candidate in candidates:
        if isinstance(candidate, ChatAnthropic):
            # Anthropic Sonnet 5.5 warns/fails on forced tool calling; use native json_schema.
            runnable = candidate.with_structured_output(schema, method="json_schema")
        else:
            runnable = candidate.with_structured_output(schema)
        if hasattr(runnable, "with_retry"):
            runnable = runnable.with_retry(stop_after_attempt=max(1, max_attempts))
        try:
            result = runnable.invoke(list(messages))
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except (ValidationError, OutputParserException, ValueError, TypeError) as exc:
            last_error = exc
            continue

    assert last_error is not None
    raise last_error
