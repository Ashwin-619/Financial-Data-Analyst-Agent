"""TypedDict state schemas and reducers for the Financial Data Analysis graph."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict


class Citation(TypedDict):
    """Source attribution for a quantitative metric, filing claim, or market event."""

    source_id: str
    source_type: Literal["quant_table", "sec_filing", "market_price", "news_transcript"]
    ticker: str
    title: str
    published_or_filing_date: str  # ISO-8601 YYYY-MM-DD
    excerpt: str
    url: str


class AuditIssue(TypedDict):
    """Structured discrepancy or validation failure surfaced by the auditor."""

    issue_id: str
    severity: Literal["critical", "warning"]
    category: Literal[
        "missing_citation",
        "numeric_mismatch",
        "contradiction",
        "lookahead_violation",
        "execution_error",
    ]
    target_agent: Literal["quant", "filing", "market", "synthesizer"]
    description: str
    expected_value: str | None
    observed_value: str | None


class SubTask(TypedDict):
    """Typed unit of work dispatched to a specialist subgraph via Send()."""

    task_id: str
    agent: Literal["quant", "filing", "market"]
    objective: str
    tickers: list[str]
    as_of_date: str  # ISO-8601 YYYY-MM-DD
    parameters: dict[str, Any]


class QuantResult(TypedDict):
    """Structured output produced by the quantitative sandbox subgraph."""

    task_id: str
    ticker: str
    metric_name: str
    value: float | dict[str, Any] | None
    unit: str
    code_executed: str
    stdout: str
    as_of_date: str
    success: bool
    error: str | None


class FilingClaim(TypedDict):
    """Verified claim extracted from SEC filings filtered by as_of_date."""

    task_id: str
    ticker: str
    form_type: str
    filing_date: str  # ISO-8601 YYYY-MM-DD
    section: str
    claim_text: str
    relevance_score: float
    citation_id: str


class MarketSnapshot(TypedDict):
    """Point-in-time market price and news/transcript summary."""

    task_id: str
    ticker: str
    as_of_date: str
    close_price: float | None
    period_return_pct: float | None
    volatility_annualized_pct: float | None
    headlines: list[dict[str, str]]
    transcript_highlights: list[str]


class FinancialGraphState(TypedDict, total=False):
    """Root state shared across the parent financial analysis StateGraph."""

    # Request & routing fields
    query: str
    tickers: list[str]
    as_of_date: str  # ISO-8601 YYYY-MM-DD anti-lookahead cutoff
    clarification_needed: bool
    clarification_prompt: str | None
    user_clarification: str | None
    subtasks: list[SubTask]

    # Parallel subgraph outputs (additive reducers prevent concurrent overwrite conflicts)
    quant_results: Annotated[list[QuantResult], operator.add]
    filing_claims: Annotated[list[FilingClaim], operator.add]
    market_data: Annotated[list[MarketSnapshot], operator.add]
    citations: Annotated[list[Citation], operator.add]
    errors: Annotated[list[str], operator.add]

    # Synthesis, auditing & retry control
    draft_report: str
    audit_issues: Annotated[list[AuditIssue], operator.add]
    audit_passed: bool
    retry_count: int
    retry_targets: list[Literal["quant", "filing", "market"]]
    caveat_notes: list[str]
    final_report: str
    export_payload: dict[str, Any]
