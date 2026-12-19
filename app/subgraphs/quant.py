"""Quantitative analysis subgraph: schema_lookup -> code_writer -> sandbox_executor."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from typing import Any, TypedDict

import pandas as pd
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.llm import invoke_structured_llm
from app.state import Citation, FinancialGraphState, QuantResult, SubTask

_MAX_SANDBOX_RETRIES = 3

# Deterministic mock quarterly fundamentals with explicit reported_date for anti-lookahead filtering
_MOCK_FUNDAMENTALS_ROWS: list[dict[str, Any]] = [
    {"ticker": "AAPL", "fiscal_period": "2024-Q3", "reported_date": "2024-08-02", "revenue_usd_m": 85777.0, "gross_profit_usd_m": 39678.0, "operating_income_usd_m": 25352.0},
    {"ticker": "AAPL", "fiscal_period": "2024-Q4", "reported_date": "2024-11-01", "revenue_usd_m": 94930.0, "gross_profit_usd_m": 43879.0, "operating_income_usd_m": 29591.0},
    {"ticker": "AAPL", "fiscal_period": "2025-Q2", "reported_date": "2025-05-02", "revenue_usd_m": 95359.0, "gross_profit_usd_m": 44867.0, "operating_income_usd_m": 29589.0},
    {"ticker": "AAPL", "fiscal_period": "2025-Q3", "reported_date": "2025-08-01", "revenue_usd_m": 94036.0, "gross_profit_usd_m": 43718.0, "operating_income_usd_m": 28202.0},
    {"ticker": "AAPL", "fiscal_period": "2026-Q1", "reported_date": "2026-01-30", "revenue_usd_m": 124300.0, "gross_profit_usd_m": 58275.0, "operating_income_usd_m": 42832.0},
    {"ticker": "MSFT", "fiscal_period": "2024-Q3", "reported_date": "2024-10-30", "revenue_usd_m": 65585.0, "gross_profit_usd_m": 45496.0, "operating_income_usd_m": 30552.0},
    {"ticker": "MSFT", "fiscal_period": "2025-Q2", "reported_date": "2025-04-30", "revenue_usd_m": 70066.0, "gross_profit_usd_m": 48120.0, "operating_income_usd_m": 32000.0},
    {"ticker": "MSFT", "fiscal_period": "2025-Q3", "reported_date": "2025-07-30", "revenue_usd_m": 76441.0, "gross_profit_usd_m": 52400.0, "operating_income_usd_m": 34323.0},
    {"ticker": "NVDA", "fiscal_period": "2025-Q2", "reported_date": "2025-05-28", "revenue_usd_m": 44062.0, "gross_profit_usd_m": 31020.0, "operating_income_usd_m": 25800.0},
    {"ticker": "NVDA", "fiscal_period": "2025-Q3", "reported_date": "2025-08-27", "revenue_usd_m": 46743.0, "gross_profit_usd_m": 33850.0, "operating_income_usd_m": 28440.0},
]


class QuantSubgraphState(TypedDict, total=False):
    """Internal state for the quantitative sandbox subgraph."""

    task_id: str
    objective: str
    tickers: list[str]
    as_of_date: str
    schema_context: str
    filtered_records: list[dict[str, Any]]
    generated_code: str
    execution_error: str | None
    execution_retries: int
    execution_success: bool
    quant_results: list[QuantResult]
    citations: list[Citation]
    errors: list[str]


class GeneratedQuantCode(BaseModel):
    """Pydantic v2 contract for Pandas analysis code emitted by code_writer."""

    rationale: str = Field(description="Brief explanation of the metric formulas.")
    python_code: str = Field(
        description=(
            "Pure Pandas script operating on DataFrame `df` and assigning a list of "
            "dicts to `results` with keys: ticker, metric_name, value, unit."
        )
    )


def _fetch_point_in_time_fundamentals(
    tickers: list[str],
    as_of_date: str,
) -> list[dict[str, Any]]:
    """Return mock fundamentals strictly filtered by reported_date <= as_of_date."""
    upper_tickers = {t.upper() for t in tickers}
    return [
        row
        for row in _MOCK_FUNDAMENTALS_ROWS
        if row["ticker"] in upper_tickers and row["reported_date"] <= as_of_date
    ]


async def schema_lookup_node(state: QuantSubgraphState) -> dict[str, Any]:
    """Load table schema and anti-lookahead filtered records for requested tickers."""
    tickers = state.get("tickers", [])
    as_of_date = state["as_of_date"]
    records = _fetch_point_in_time_fundamentals(tickers, as_of_date)

    # Fallback deterministic synthetic row if an unknown ticker is queried in Phase 1
    if not records and tickers:
        for ticker in tickers:
            records.extend(
                [
                    {
                        "ticker": ticker,
                        "fiscal_period": "2024-Q3",
                        "reported_date": min(as_of_date, "2024-09-30"),
                        "revenue_usd_m": 10000.0,
                        "gross_profit_usd_m": 4500.0,
                        "operating_income_usd_m": 2200.0,
                    },
                    {
                        "ticker": ticker,
                        "fiscal_period": "2025-Q3",
                        "reported_date": min(as_of_date, "2025-09-30"),
                        "revenue_usd_m": 11200.0,
                        "gross_profit_usd_m": 5264.0,
                        "operating_income_usd_m": 2688.0,
                    },
                ]
            )

    df = pd.DataFrame(records)
    schema_lines = [f"- {col}: {dtype}" for col, dtype in df.dtypes.items()] if not df.empty else []
    schema_context = (
        f"DataFrame `df` columns (filtered by reported_date <= {as_of_date}):\n"
        + "\n".join(schema_lines)
    )
    return {
        "filtered_records": records,
        "schema_context": schema_context,
        "execution_retries": state.get("execution_retries", 0),
        "execution_success": False,
    }


async def code_writer_node(state: QuantSubgraphState) -> dict[str, Any]:
    """Generate deterministic Pandas calculation code using Pydantic v2 structured output."""
    schema_context = state.get("schema_context", "")
    objective = state.get("objective", "")
    last_error = state.get("execution_error")

    def _mock_code() -> GeneratedQuantCode:
        code = (
            "results = []\n"
            "for ticker, grp in df.sort_values('reported_date').groupby('ticker'):\n"
            "    latest = grp.iloc[-1]\n"
            "    gross_margin = round((latest['gross_profit_usd_m'] / latest['revenue_usd_m']) * 100, 2)\n"
            "    op_margin = round((latest['operating_income_usd_m'] / latest['revenue_usd_m']) * 100, 2)\n"
            "    results.append({'ticker': ticker, 'metric_name': 'gross_margin_pct', 'value': float(gross_margin), 'unit': '%'})\n"
            "    results.append({'ticker': ticker, 'metric_name': 'operating_margin_pct', 'value': float(op_margin), 'unit': '%'})\n"
            "    if len(grp) >= 2:\n"
            "        prev = grp.iloc[0]\n"
            "        rev_growth = round(((latest['revenue_usd_m'] - prev['revenue_usd_m']) / prev['revenue_usd_m']) * 100, 2)\n"
            "        results.append({'ticker': ticker, 'metric_name': 'revenue_growth_pct', 'value': float(rev_growth), 'unit': '%'})\n"
            "    print(f\"{ticker} ({latest['fiscal_period']}): GM={gross_margin}%, OM={op_margin}%\")\n"
        )
        return GeneratedQuantCode(
            rationale="Compute latest gross margin, operating margin, and period revenue growth.",
            python_code=code,
        )

    system_prompt = (
        "You write safe, pure-Pandas Python snippets. Only use `df` (already loaded) and `pd`. "
        "Assign output to `results` as a list of dicts with keys: ticker, metric_name, value, unit."
    )
    user_prompt = (
        f"Objective: {objective}\n{schema_context}\n"
        + (f"Previous sandbox error to fix:\n{last_error}" if last_error else "")
    )

    generated = await invoke_structured_llm(
        schema=GeneratedQuantCode,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mock_factory=_mock_code,
    )
    return {"generated_code": generated.python_code}


async def sandbox_executor_node(state: QuantSubgraphState) -> dict[str, Any]:
    """Execute generated Pandas code in a stubbed Docker/E2B sandbox interface."""
    code = state.get("generated_code", "")
    records = state.get("filtered_records", [])
    retries = state.get("execution_retries", 0)
    as_of_date = state["as_of_date"]
    task_id = state.get("task_id", "quant-1")

    # TODO: Replace local restricted exec with isolated E2B / Docker microVM execution in Phase 2.
    safe_builtins = {
        "len": len,
        "round": round,
        "float": float,
        "int": int,
        "str": str,
        "min": min,
        "max": max,
        "sum": sum,
        "print": print,
        "sorted": sorted,
        "list": list,
        "dict": dict,
    }
    df = pd.DataFrame(records)
    sandbox_env: dict[str, Any] = {"__builtins__": safe_builtins, "pd": pd, "df": df, "results": []}
    stdout_buf = io.StringIO()

    try:
        with redirect_stdout(stdout_buf):
            exec(compile(code, "<quant_sandbox>", "exec"), sandbox_env, sandbox_env)  # noqa: S102
        raw_results = sandbox_env.get("results", [])
        if not isinstance(raw_results, list) or not raw_results:
            raise ValueError("Sandbox code did not populate a non-empty `results` list.")
    except Exception as exc:
        next_retry = retries + 1
        return {
            "execution_success": False,
            "execution_retries": next_retry,
            "execution_error": f"{type(exc).__name__}: {exc}",
            "errors": [f"[quant:{task_id}] attempt {next_retry} failed: {exc}"]
            if next_retry >= _MAX_SANDBOX_RETRIES
            else [],
        }

    stdout_text = stdout_buf.getvalue().strip()
    quant_results: list[QuantResult] = []
    citations: list[Citation] = []

    for idx, item in enumerate(raw_results):
        ticker = str(item.get("ticker", "UNKNOWN")).upper()
        metric_name = str(item.get("metric_name", f"metric_{idx}"))
        quant_results.append(
            QuantResult(
                task_id=task_id,
                ticker=ticker,
                metric_name=metric_name,
                value=item.get("value"),
                unit=str(item.get("unit", "")),
                code_executed=code,
                stdout=stdout_text,
                as_of_date=as_of_date,
                success=True,
                error=None,
            )
        )

    for ticker in sorted({r["ticker"] for r in quant_results}):
        latest_date = max(
            (row["reported_date"] for row in records if row["ticker"] == ticker),
            default=as_of_date,
        )
        citations.append(
            Citation(
                source_id=f"quant-{ticker}-{as_of_date}",
                source_type="quant_table",
                ticker=ticker,
                title=f"{ticker} Point-in-Time Fundamentals Table (as of {as_of_date})",
                published_or_filing_date=latest_date,
                excerpt=stdout_text or f"Calculated financial metrics for {ticker}.",
                url=f"internal://fundamentals/{ticker}?as_of={as_of_date}",
            )
        )

    return {
        "execution_success": True,
        "execution_error": None,
        "quant_results": quant_results,
        "citations": citations,
    }


def _route_after_sandbox(state: QuantSubgraphState) -> str:
    """Retry code_writer up to 3 times on sandbox execution error."""
    if state.get("execution_success"):
        return END
    if state.get("execution_retries", 0) < _MAX_SANDBOX_RETRIES:
        return "code_writer"
    return END


def build_quant_subgraph():
    """Build and compile the quantitative analysis subgraph."""
    builder = StateGraph(QuantSubgraphState)
    builder.add_node("schema_lookup", schema_lookup_node)
    builder.add_node("code_writer", code_writer_node)
    builder.add_node("sandbox_executor", sandbox_executor_node)

    builder.add_edge(START, "schema_lookup")
    builder.add_edge("schema_lookup", "code_writer")
    builder.add_edge("code_writer", "sandbox_executor")
    builder.add_conditional_edges(
        "sandbox_executor",
        _route_after_sandbox,
        {"code_writer": "code_writer", END: END},
    )
    return builder.compile()


quant_subgraph = build_quant_subgraph()


async def run_quant_subgraph(
    state: FinancialGraphState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Parent-graph node adapter invoking quant_subgraph and returning additive deltas."""
    subtask: SubTask | None = next(
        (t for t in state.get("subtasks", []) if t["agent"] == "quant"),
        None,
    )
    sub_input: QuantSubgraphState = {
        "task_id": subtask["task_id"] if subtask else "quant-1",
        "objective": subtask["objective"] if subtask else state.get("query", ""),
        "tickers": (subtask["tickers"] if subtask else state.get("tickers", [])) or ["AAPL"],
        "as_of_date": subtask["as_of_date"] if subtask else state["as_of_date"],
    }
    output = await quant_subgraph.ainvoke(sub_input, config=config)
    return {
        "quant_results": output.get("quant_results", []),
        "citations": output.get("citations", []),
        "errors": output.get("errors", []),
    }
