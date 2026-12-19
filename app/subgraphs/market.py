"""Market intelligence subgraph: price_fetcher -> news_and_transcript_node."""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.state import Citation, FinancialGraphState, MarketSnapshot, SubTask

_MOCK_PRICE_BARS: list[dict[str, Any]] = [
    {"ticker": "AAPL", "published_date": "2025-09-29", "close_price": 254.43, "period_return_pct": 12.8, "volatility_annualized_pct": 21.4},
    {"ticker": "AAPL", "published_date": "2026-02-15", "close_price": 280.10, "period_return_pct": 18.2, "volatility_annualized_pct": 22.0},
    {"ticker": "MSFT", "published_date": "2025-09-29", "close_price": 514.60, "period_return_pct": 15.4, "volatility_annualized_pct": 19.8},
    {"ticker": "NVDA", "published_date": "2025-09-29", "close_price": 181.85, "period_return_pct": 29.6, "volatility_annualized_pct": 38.5},
]

_MOCK_NEWS_AND_TRANSCRIPTS: list[dict[str, Any]] = [
    {
        "item_id": "aapl-news-20250918",
        "ticker": "AAPL",
        "published_date": "2025-09-18",
        "kind": "news",
        "headline": "Apple Services recurring revenue accelerates ahead of holiday cycle",
        "transcript_quote": "Management highlighted double-digit Services growth and record active installed base.",
        "url": "https://example.com/news/aapl-2025-09-18",
    },
    {
        "item_id": "aapl-news-20260205",
        "ticker": "AAPL",
        "published_date": "2026-02-05",
        "kind": "news",
        "headline": "FUTURE-DATED NEWS: Must be filtered out when as_of_date < 2026-02-05",
        "transcript_quote": "Future-dated transcript quote.",
        "url": "https://example.com/news/aapl-2026-02-05",
    },
    {
        "item_id": "msft-call-20250730",
        "ticker": "MSFT",
        "published_date": "2025-07-30",
        "kind": "transcript",
        "headline": "Microsoft Q4 FY25 Earnings Call: Azure AI contribution expands",
        "transcript_quote": "CFO noted strong commercial bookings and disciplined operating leverage offsetting AI capex.",
        "url": "https://example.com/transcripts/msft-2025-07-30",
    },
    {
        "item_id": "nvda-call-20250827",
        "ticker": "NVDA",
        "published_date": "2025-08-27",
        "kind": "transcript",
        "headline": "NVIDIA Q2 FY26 Earnings Call: Blackwell production ramp on schedule",
        "transcript_quote": "Data center compute and networking demand exceeded supply across hyperscale customers.",
        "url": "https://example.com/transcripts/nvda-2025-08-27",
    },
]


class MarketSubgraphState(TypedDict, total=False):
    """Internal state for the market prices and news/transcripts subgraph."""

    task_id: str
    tickers: list[str]
    as_of_date: str
    price_by_ticker: dict[str, dict[str, Any]]
    market_data: list[MarketSnapshot]
    citations: list[Citation]
    errors: list[str]


async def price_fetcher_node(state: MarketSubgraphState) -> dict[str, Any]:
    """Fetch point-in-time market prices strictly filtered by published_date <= as_of_date."""
    tickers = [t.upper() for t in state.get("tickers", [])]
    as_of_date = state["as_of_date"]

    # TODO: Integrate Polygon / Yahoo Finance / Alpaca historical bars adapter in Phase 2.
    price_by_ticker: dict[str, dict[str, Any]] = {}
    for ticker in tickers:
        eligible = [
            bar
            for bar in _MOCK_PRICE_BARS
            if bar["ticker"] == ticker and bar["published_date"] <= as_of_date
        ]
        if eligible:
            latest = max(eligible, key=lambda b: b["published_date"])
        else:
            latest = {
                "ticker": ticker,
                "published_date": as_of_date,
                "close_price": 150.0,
                "period_return_pct": 8.5,
                "volatility_annualized_pct": 22.0,
            }
        price_by_ticker[ticker] = latest

    return {"price_by_ticker": price_by_ticker}


async def news_and_transcript_node(state: MarketSubgraphState) -> dict[str, Any]:
    """Retrieve news & earnings transcripts strictly filtered by published_date <= as_of_date."""
    tickers = [t.upper() for t in state.get("tickers", [])]
    as_of_date = state["as_of_date"]
    task_id = state.get("task_id", "market-1")
    price_by_ticker = state.get("price_by_ticker", {})

    # TODO: Replace mock feed with SEC/earnings call transcript & news API adapter in Phase 2.
    snapshots: list[MarketSnapshot] = []
    citations: list[Citation] = []

    for ticker in tickers:
        price = price_by_ticker.get(ticker, {})
        eligible_items = [
            item
            for item in _MOCK_NEWS_AND_TRANSCRIPTS
            if item["ticker"] == ticker and item["published_date"] <= as_of_date
        ]
        headlines = [
            {"date": item["published_date"], "headline": item["headline"], "kind": item["kind"]}
            for item in eligible_items
        ]
        transcript_highlights = [item["transcript_quote"] for item in eligible_items]

        snapshots.append(
            MarketSnapshot(
                task_id=task_id,
                ticker=ticker,
                as_of_date=as_of_date,
                close_price=price.get("close_price"),
                period_return_pct=price.get("period_return_pct"),
                volatility_annualized_pct=price.get("volatility_annualized_pct"),
                headlines=headlines,
                transcript_highlights=transcript_highlights,
            )
        )

        citations.append(
            Citation(
                source_id=f"market-price-{ticker}-{as_of_date}",
                source_type="market_price",
                ticker=ticker,
                title=f"{ticker} Point-in-Time Market Price & Volatility",
                published_or_filing_date=str(price.get("published_date", as_of_date)),
                excerpt=(
                    f"Close ${price.get('close_price')}, period return "
                    f"{price.get('period_return_pct')}%, annualized vol "
                    f"{price.get('volatility_annualized_pct')}%."
                ),
                url=f"internal://market/prices/{ticker}?as_of={as_of_date}",
            )
        )

        for item in eligible_items:
            citations.append(
                Citation(
                    source_id=f"market-{item['item_id']}",
                    source_type="news_transcript",
                    ticker=ticker,
                    title=item["headline"],
                    published_or_filing_date=item["published_date"],
                    excerpt=item["transcript_quote"],
                    url=item["url"],
                )
            )

    return {"market_data": snapshots, "citations": citations}


def build_market_subgraph():
    """Build and compile the market intelligence subgraph."""
    builder = StateGraph(MarketSubgraphState)
    builder.add_node("price_fetcher", price_fetcher_node)
    builder.add_node("news_and_transcript_node", news_and_transcript_node)

    builder.add_edge(START, "price_fetcher")
    builder.add_edge("price_fetcher", "news_and_transcript_node")
    builder.add_edge("news_and_transcript_node", END)
    return builder.compile()


market_subgraph = build_market_subgraph()


async def run_market_subgraph(
    state: FinancialGraphState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Parent-graph node adapter invoking market_subgraph and returning additive deltas."""
    subtask: SubTask | None = next(
        (t for t in state.get("subtasks", []) if t["agent"] == "market"),
        None,
    )
    sub_input: MarketSubgraphState = {
        "task_id": subtask["task_id"] if subtask else "market-1",
        "tickers": (subtask["tickers"] if subtask else state.get("tickers", [])) or ["AAPL"],
        "as_of_date": subtask["as_of_date"] if subtask else state["as_of_date"],
    }
    output = await market_subgraph.ainvoke(sub_input, config=config)
    return {
        "market_data": output.get("market_data", []),
        "citations": output.get("citations", []),
        "errors": output.get("errors", []),
    }
