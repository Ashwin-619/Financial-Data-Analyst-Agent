"""Unified LLM interface with Pydantic v2 structured output and MOCK_LLM support."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def is_mock_llm() -> bool:
    """Return True when LLM calls should use deterministic local mocks."""
    return os.getenv("MOCK_LLM", "true").strip().lower() in {"1", "true", "yes", "on"}


def _build_chat_model():
    """Instantiate the configured LangChain chat model for live execution."""
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key or api_key == "your-openai-api-key-here":
            # TODO: Configure OPENAI_API_KEY in .env before setting MOCK_LLM=false.
            raise RuntimeError(
                "OPENAI_API_KEY is missing. Set MOCK_LLM=true for local execution "
                "or provide a valid OPENAI_API_KEY."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key)

    # TODO: Add additional LLM providers (e.g., Anthropic, Gemini) in Phase 2.
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")


async def invoke_structured_llm(
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    mock_factory: Callable[[], T],
) -> T:
    """Invoke the LLM with a Pydantic v2 schema, or return a deterministic mock.

    Args:
        schema: Pydantic v2 BaseModel class defining the structured output contract.
        system_prompt: System instruction guiding the model behavior.
        user_prompt: Task-specific user prompt containing context and inputs.
        mock_factory: Zero-argument callable returning a validated schema instance
            when MOCK_LLM=true.
    """
    if is_mock_llm():
        result = mock_factory()
        return schema.model_validate(result)

    model = _build_chat_model()
    structured_model = model.with_structured_output(schema)
    response = await structured_model.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    if isinstance(response, schema):
        return response
    return schema.model_validate(response)


async def invoke_text_llm(
    system_prompt: str,
    user_prompt: str,
    mock_factory: Callable[[], str],
) -> str:
    """Invoke the LLM for free-form text generation, or return a deterministic mock."""
    if is_mock_llm():
        return mock_factory()

    model = _build_chat_model()
    response = await model.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    content = response.content
    return content if isinstance(content, str) else str(content)
