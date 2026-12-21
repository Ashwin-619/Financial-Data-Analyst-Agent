"""Unified LLM interface with Pydantic v2 structured output support."""

from __future__ import annotations

import os
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def _build_chat_model():
    """Instantiate the configured LangChain chat model for live execution."""
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key or api_key == "your-openai-api-key-here":
            # TODO: Configure OPENAI_API_KEY in .env before running live LLM calls.
            raise RuntimeError(
                "OPENAI_API_KEY is missing. Provide a valid OPENAI_API_KEY in your environment or .env."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key)

    # TODO: Add additional LLM providers (e.g., Anthropic, Gemini) in Phase 2.
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")


async def invoke_structured_llm(
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
) -> T:
    """Invoke the LLM with a Pydantic v2 schema.

    Args:
        schema: Pydantic v2 BaseModel class defining the structured output contract.
        system_prompt: System instruction guiding the model behavior.
        user_prompt: Task-specific user prompt containing context and inputs.
    """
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
) -> str:
    """Invoke the LLM for free-form text generation."""
    model = _build_chat_model()
    response = await model.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    content = response.content
    return content if isinstance(content, str) else str(content)
