"""Query routing, HITL clarification, and subtask planning nodes."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.llm import invoke_structured_llm
from app.state import FinancialGraphState, SubTask


class QueryRoutingOutput(BaseModel):
    """Structured extraction of scope and ambiguity from the user query."""

    tickers: list[str] = Field(
        default_factory=list,
        description="Normalized uppercase equity ticker symbols referenced in the query.",
    )
    as_of_date: str = Field(
        description="ISO-8601 YYYY-MM-DD anti-lookahead cutoff date for all data retrieval.",
    )
    clarification_needed: bool = Field(
        default=False,
        description="True when tickers or analytical intent are too ambiguous to proceed.",
    )
    clarification_prompt: str | None = Field(
        default=None,
        description="Concise question for the user when clarification_needed is True.",
    )


class PlannedSubTask(BaseModel):
    """Single specialist agent task in the execution plan."""

    agent: Literal["quant", "filing", "market"]
    objective: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ExecutionPlan(BaseModel):
    """Structured multi-agent plan fanned out via Send()."""

    tasks: list[PlannedSubTask] = Field(min_length=1)


async def query_router_node(state: FinancialGraphState) -> dict[str, Any]:
    """Extract tickers and anti-lookahead as_of_date, flagging ambiguity for HITL."""
    query = state.get("query", "").strip()
    explicit_as_of = state.get("as_of_date")

    system_prompt = (
        "You are a financial query router. Extract equity ticker symbols and an ISO-8601 "
        "YYYY-MM-DD as_of_date cutoff. Set clarification_needed=true if no target ticker "
        "or company can be identified unambiguously."
    )
    user_prompt = (
        f"Query: {query}\n"
        f"Provided as_of_date: {explicit_as_of or 'none'}\n"
        f"Default date if unspecified: {date.today().isoformat()}"
    )

    parsed = await invoke_structured_llm(
        schema=QueryRoutingOutput,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )

    tickers = state.get("tickers") or parsed.tickers
    as_of_date = explicit_as_of or parsed.as_of_date
    clarification_needed = parsed.clarification_needed if not tickers else False

    return {
        "tickers": [t.upper() for t in tickers],
        "as_of_date": as_of_date,
        "clarification_needed": clarification_needed,
        "clarification_prompt": parsed.clarification_prompt if clarification_needed else None,
        "retry_count": state.get("retry_count", 0),
    }


async def hitl_clarify_node(state: FinancialGraphState) -> dict[str, Any]:
    """Incorporate human-in-the-loop clarification after graph resumption."""
    clarification = (state.get("user_clarification") or "").strip()
    combined_query = f"{state.get('query', '').strip()} | Clarification: {clarification}".strip()
    explicit_as_of = state.get("as_of_date")

    resolved = await invoke_structured_llm(
        schema=QueryRoutingOutput,
        system_prompt=(
            "You are a financial query router resolving a clarified user query. "
            "Extract equity ticker symbols and an ISO-8601 YYYY-MM-DD as_of_date cutoff."
        ),
        user_prompt=(
            f"Query: {combined_query}\n"
            f"Provided as_of_date: {explicit_as_of or 'none'}\n"
            f"Default date if unspecified: {date.today().isoformat()}"
        ),
    )

    tickers = state.get("tickers") or resolved.tickers
    return {
        "query": combined_query,
        "tickers": [t.upper() for t in tickers],
        "as_of_date": explicit_as_of or resolved.as_of_date,
        "clarification_needed": False,
        "clarification_prompt": None,
    }


async def planner_node(state: FinancialGraphState) -> dict[str, Any]:
    """Decompose the financial query into typed SubTask items for parallel Send()."""
    query = state.get("query", "")
    tickers = state.get("tickers", [])
    as_of_date = state.get("as_of_date") or date.today().isoformat()

    system_prompt = (
        "You are a senior financial research planner. Break the user request into "
        "specialist subtasks across 'quant' (financial statement calculations), "
        "'filing' (SEC 10-K/10-Q evidence), and 'market' (prices, returns, transcripts)."
    )
    user_prompt = (
        f"Query: {query}\nTickers: {tickers}\nAnti-lookahead as_of_date: {as_of_date}"
    )

    plan = await invoke_structured_llm(
        schema=ExecutionPlan,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )

    subtasks: list[SubTask] = [
        SubTask(
            task_id=f"{task.agent}-{idx + 1}",
            agent=task.agent,
            objective=task.objective,
            tickers=tickers,
            as_of_date=as_of_date,
            parameters=task.parameters,
        )
        for idx, task in enumerate(plan.tasks)
    ]

    return {"subtasks": subtasks}
