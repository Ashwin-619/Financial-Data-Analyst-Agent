"""Async FastAPI server streaming Multi-Agent Financial Analysis events via SSE."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.graph import managed_financial_graph
from app.llm import is_mock_llm

load_dotenv()


class AnalyzeRequest(BaseModel):
    """Pydantic v2 request payload for the /analyze streaming endpoint."""

    query: str = Field(min_length=1, description="Financial research question.")
    tickers: list[str] | None = Field(
        default=None,
        description="Optional explicit ticker overrides (e.g., ['AAPL', 'MSFT']).",
    )
    as_of_date: str | None = Field(
        default=None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Optional ISO-8601 YYYY-MM-DD anti-lookahead cutoff date.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Thread identifier for checkpointing and HITL resumption.",
    )
    user_clarification: str | None = Field(
        default=None,
        description="Clarification text to resume an interrupted HITL thread.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and tear down the compiled LangGraph instance and checkpointer."""
    async with managed_financial_graph() as graph:
        app.state.graph = graph
        yield


app = FastAPI(
    title="Multi-Agent Financial Data Analysis System",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Return service health and current execution mode."""
    return {"status": "ok", "mock_llm": is_mock_llm()}


def _json_dumps(payload: Any) -> str:
    """Serialize event payloads safely for SSE transport."""
    return json.dumps(payload, default=str)


@app.post("/analyze")
async def analyze(payload: AnalyzeRequest, request: Request) -> EventSourceResponse:
    """Execute or resume a financial analysis workflow and stream node events via SSE."""
    graph = request.app.state.graph
    thread_id = payload.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    async def event_stream() -> AsyncIterator[dict[str, str]]:
        yield {
            "event": "session",
            "data": _json_dumps({"thread_id": thread_id, "mock_llm": is_mock_llm()}),
        }

        try:
            if payload.user_clarification is not None:
                await graph.aupdate_state(
                    config,
                    {"user_clarification": payload.user_clarification},
                )
                graph_input: dict[str, Any] | None = None
            else:
                graph_input = {"query": payload.query}
                if payload.tickers:
                    graph_input["tickers"] = [t.upper() for t in payload.tickers]
                if payload.as_of_date:
                    graph_input["as_of_date"] = payload.as_of_date

            async for event in graph.astream_events(graph_input, config=config, version="v2"):
                if await request.is_disconnected():
                    break

                kind = event.get("event")
                name = event.get("name", "")
                if kind == "on_chain_start" and name:
                    yield {
                        "event": "node_start",
                        "data": _json_dumps({"node": name}),
                    }
                elif kind == "on_chain_end" and name:
                    yield {
                        "event": "node_end",
                        "data": _json_dumps({"node": name}),
                    }

            snapshot = await graph.aget_state(config)
            if snapshot.next and "hitl_clarify" in snapshot.next:
                yield {
                    "event": "hitl_interrupt",
                    "data": _json_dumps(
                        {
                            "thread_id": thread_id,
                            "clarification_prompt": snapshot.values.get("clarification_prompt"),
                        }
                    ),
                }
            else:
                yield {
                    "event": "completed",
                    "data": _json_dumps(
                        {
                            "thread_id": thread_id,
                            "export_payload": snapshot.values.get("export_payload", {}),
                        }
                    ),
                }
        except Exception as exc:
            yield {
                "event": "error",
                "data": _json_dumps({"thread_id": thread_id, "error": str(exc)}),
            }

    return EventSourceResponse(event_stream())
