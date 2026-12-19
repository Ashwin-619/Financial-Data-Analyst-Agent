"""Query routing, HITL clarification, and subtask planning nodes."""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.llm import invoke_structured_llm
from app.state import FinancialGraphState, SubTask

_KNOWN_TICKERS = {
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "GOOG",
    "AMZN",
    "META",
    "TSLA",
    "JPM",
    "GS",
    "BRK.B",
    "SPY",
}
_STOP_WORDS = {
    "A",
    "AN",
    "AND",
    "AS",
    "AT",
    "BY",
    "FOR",
    "FROM",
    "IN",
    "IS",
    "OF",
    "ON",
    "OR",
    "SEC",
    "THE",
    "TO",
    "US",
    "VS",
    "YOY",
    "QOQ",
    "EPS",
    "FCF",
    "PE",
    "ROE",
    "ROIC",
    "EBITDA",
}
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_TICKER_RE = re.compile(r"\$?([A-Z]{1,5}(?:\.[A-Z])?)\b")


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


def _deterministic_route(query: str, explicit_as_of: str | None = None) -> QueryRoutingOutput:
    """Extract tickers and as_of_date deterministically for MOCK_LLM=true."""
    date_match = _DATE_RE.search(query)
    as_of_date = explicit_as_of or (date_match.group(1) if date_match else date.today().isoformat())

    extracted: list[str] = []
    for match in _TICKER_RE.finditer(query):
        symbol = match.group(1)
        if symbol in _STOP_WORDS:
            continue
        if symbol in _KNOWN_TICKERS or match.group(0).startswith("$"):
            if symbol not in extracted:
                extracted.append(symbol)

    if not extracted:
        return QueryRoutingOutput(
            tickers=[],
            as_of_date=as_of_date,
            clarification_needed=True,
            clarification_prompt=(
                "Please specify one or more equity ticker symbols (e.g., AAPL, MSFT, NVDA) "
                "and optionally an as_of_date (YYYY-MM-DD) for the analysis."
            ),
        )

    return QueryRoutingOutput(
        tickers=extracted,
        as_of_date=as_of_date,
        clarification_needed=False,
        clarification_prompt=None,
    )


async def query_router_node(state: FinancialGraphState) -> dict[str, Any]:
    """Extract tickers and anti-lookahead as_of_date, flagging ambiguity for HITL."""
    query = state.get("query", "").strip()
    explicit_as_of = state.get("as_of_date")

    system_prompt = (
        "You are a financial query router. Extract equity ticker symbols and an ISO-8601 "
        "YYYY-MM-DD as_of_date cutoff. Set clarification_needed=true if no target ticker "
        "or company can be identified unambiguously."
    )
    user_prompt = f"Query: {query}\nProvided as_of_date: {explicit_as_of or 'none'}"

    parsed = await invoke_structured_llm(
        schema=QueryRoutingOutput,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mock_factory=lambda: _deterministic_route(query, explicit_as_of),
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
    resolved = _deterministic_route(combined_query, state.get("as_of_date"))

    tickers = state.get("tickers") or resolved.tickers or ["AAPL"]
    return {
        "query": combined_query,
        "tickers": [t.upper() for t in tickers],
        "as_of_date": resolved.as_of_date,
        "clarification_needed": False,
        "clarification_prompt": None,
    }


async def planner_node(state: FinancialGraphState) -> dict[str, Any]:
    """Decompose the financial query into typed SubTask items for parallel Send()."""
    query = state.get("query", "")
    tickers = state.get("tickers", [])
    as_of_date = state.get("as_of_date") or date.today().isoformat()

    def _mock_plan() -> ExecutionPlan:
        return ExecutionPlan(
            tasks=[
                PlannedSubTask(
                    agent="quant",
                    objective=f"Compute financial ratios, margins, and YoY growth for {', '.join(tickers)}",
                    parameters={"metrics": ["revenue_growth_yoy", "gross_margin", "operating_margin"]},
                ),
                PlannedSubTask(
                    agent="filing",
                    objective=f"Retrieve and verify 10-K/10-Q disclosures for {', '.join(tickers)} up to {as_of_date}",
                    parameters={"form_types": ["10-K", "10-Q"]},
                ),
                PlannedSubTask(
                    agent="market",
                    objective=f"Fetch point-in-time prices, volatility, and news/transcripts for {', '.join(tickers)}",
                    parameters={"lookback_days": 90},
                ),
            ]
        )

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
        mock_factory=_mock_plan,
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
