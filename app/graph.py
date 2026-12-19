"""Parent LangGraph StateGraph wiring and async checkpointer configuration."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.nodes.auditor import (
    auditor_node,
    caveat_wrapper_node,
    export_node,
    synthesizer_node,
)
from app.nodes.router import hitl_clarify_node, planner_node, query_router_node
from app.state import FinancialGraphState
from app.subgraphs.filing import run_filing_subgraph
from app.subgraphs.market import run_market_subgraph
from app.subgraphs.quant import run_quant_subgraph


def _route_after_query(state: FinancialGraphState) -> Literal["hitl_clarify", "planner"]:
    """Route ambiguous queries to HITL clarification, otherwise to planner."""
    return "hitl_clarify" if state.get("clarification_needed") else "planner"


def _fan_out_subtasks(state: FinancialGraphState) -> list[Send]:
    """Fan out typed SubTask payloads to specialist subgraphs via Send()."""
    subtasks = state.get("subtasks", [])
    if not subtasks:
        return [
            Send(
                agent,
                {
                    "query": state.get("query", ""),
                    "tickers": state.get("tickers", []),
                    "as_of_date": state.get("as_of_date", ""),
                    "subtasks": [],
                },
            )
            for agent in ("quant", "filing", "market")
        ]

    return [
        Send(
            subtask["agent"],
            {
                "query": state.get("query", ""),
                "tickers": subtask["tickers"],
                "as_of_date": subtask["as_of_date"],
                "subtasks": [subtask],
            },
        )
        for subtask in subtasks
    ]


def _route_after_auditor(
    state: FinancialGraphState,
) -> list[Send] | Literal["caveat_wrapper", "export"]:
    """Route to export on pass, targeted retry via Send() on recoverable failure, or caveat_wrapper."""
    if state.get("audit_passed"):
        return "export"

    retry_targets = state.get("retry_targets", [])
    if retry_targets:
        return [
            Send(
                target,
                {
                    "query": state.get("query", ""),
                    "tickers": state.get("tickers", []),
                    "as_of_date": state.get("as_of_date", ""),
                    "subtasks": [
                        t for t in state.get("subtasks", []) if t["agent"] == target
                    ],
                },
            )
            for target in retry_targets
        ]

    return "caveat_wrapper"


def build_financial_graph(checkpointer: BaseCheckpointSaver[Any] | None = None):
    """Build and compile the parent Financial Data Analysis StateGraph."""
    builder = StateGraph(FinancialGraphState)

    builder.add_node("query_router", query_router_node)
    builder.add_node("hitl_clarify", hitl_clarify_node)
    builder.add_node("planner", planner_node)
    builder.add_node("quant", run_quant_subgraph)
    builder.add_node("filing", run_filing_subgraph)
    builder.add_node("market", run_market_subgraph)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("auditor", auditor_node)
    builder.add_node("caveat_wrapper", caveat_wrapper_node)
    builder.add_node("export", export_node)

    builder.add_edge(START, "query_router")
    builder.add_conditional_edges(
        "query_router",
        _route_after_query,
        {"hitl_clarify": "hitl_clarify", "planner": "planner"},
    )
    builder.add_edge("hitl_clarify", "planner")
    builder.add_conditional_edges(
        "planner",
        _fan_out_subtasks,
        ["quant", "filing", "market"],
    )

    builder.add_edge("quant", "synthesizer")
    builder.add_edge("filing", "synthesizer")
    builder.add_edge("market", "synthesizer")
    builder.add_edge("synthesizer", "auditor")

    builder.add_conditional_edges(
        "auditor",
        _route_after_auditor,
        ["quant", "filing", "market", "caveat_wrapper", "export"],
    )
    builder.add_edge("caveat_wrapper", "export")
    builder.add_edge("export", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(
        checkpointer=active_checkpointer,
        interrupt_before=["hitl_clarify"],
    )


@asynccontextmanager
async def managed_financial_graph() -> AsyncIterator[Any]:
    """Async context manager yielding a compiled graph with MemorySaver or AsyncPostgresSaver."""
    backend = os.getenv("CHECKPOINTER_BACKEND", "memory").strip().lower()

    if backend == "postgres":
        postgres_uri = os.getenv("POSTGRES_URI", "").strip()
        if not postgres_uri:
            # TODO: Set POSTGRES_URI when enabling CHECKPOINTER_BACKEND=postgres.
            raise RuntimeError("POSTGRES_URI must be set when CHECKPOINTER_BACKEND=postgres.")
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(postgres_uri) as checkpointer:
            await checkpointer.setup()
            yield build_financial_graph(checkpointer=checkpointer)
        return

    yield build_financial_graph(checkpointer=MemorySaver())
