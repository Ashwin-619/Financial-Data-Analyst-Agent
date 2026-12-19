"""SEC filing analysis subgraph: query_rewriter -> hybrid_retriever -> relevance_grader -> claim_extractor."""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.llm import invoke_structured_llm
from app.state import Citation, FilingClaim, FinancialGraphState, SubTask

# Mock SEC filing passages with explicit filing_date for strict anti-lookahead filtering
_MOCK_FILING_CORPUS: list[dict[str, Any]] = [
    {
        "doc_id": "aapl-10q-2025q3",
        "ticker": "AAPL",
        "form_type": "10-Q",
        "filing_date": "2025-08-01",
        "section": "MD&A",
        "text": (
            "Apple Inc. reported Q3 FY2025 revenue of $94,036 million and gross profit of "
            "$43,718 million (46.49% gross margin), supported by Services expansion and "
            "favorable product mix."
        ),
        "url": "https://www.sec.gov/Archives/edgar/data/320193/aapl-20250801.htm",
    },
    {
        "doc_id": "aapl-10k-2024",
        "ticker": "AAPL",
        "form_type": "10-K",
        "filing_date": "2024-11-01",
        "section": "Risk Factors",
        "text": (
            "Supply chain concentration in Asia-Pacific and foreign currency headwinds "
            "remain material risks to hardware gross margins and quarterly shipment timing."
        ),
        "url": "https://www.sec.gov/Archives/edgar/data/320193/aapl-20241101.htm",
    },
    {
        "doc_id": "aapl-10q-2026q1",
        "ticker": "AAPL",
        "form_type": "10-Q",
        "filing_date": "2026-01-30",
        "section": "MD&A",
        "text": (
            "FUTURE-DATED FILING: Apple Q1 FY2026 revenue reached $124,300 million; "
            "must be excluded when as_of_date < 2026-01-30."
        ),
        "url": "https://www.sec.gov/Archives/edgar/data/320193/aapl-20260130.htm",
    },
    {
        "doc_id": "msft-10k-2025",
        "ticker": "MSFT",
        "form_type": "10-K",
        "filing_date": "2025-07-30",
        "section": "MD&A",
        "text": (
            "Microsoft Intelligent Cloud and Azure AI workloads drove FY2025 Q4 revenue to "
            "$76,441 million with gross margin of 68.55%, alongside elevated capital "
            "expenditures for AI datacenter capacity."
        ),
        "url": "https://www.sec.gov/Archives/edgar/data/789019/msft-20250730.htm",
    },
    {
        "doc_id": "nvda-10q-2025q3",
        "ticker": "NVDA",
        "form_type": "10-Q",
        "filing_date": "2025-08-27",
        "section": "MD&A",
        "text": (
            "NVIDIA Data Center demand drove quarterly revenue to $46,743 million with "
            "72.42% gross margin as Blackwell architecture shipments ramped."
        ),
        "url": "https://www.sec.gov/Archives/edgar/data/1045810/nvda-20250827.htm",
    },
]


class FilingSubgraphState(TypedDict, total=False):
    """Internal state for the SEC filing retrieval and extraction subgraph."""

    task_id: str
    objective: str
    tickers: list[str]
    as_of_date: str
    rewritten_queries: list[str]
    retrieved_docs: list[dict[str, Any]]
    graded_docs: list[dict[str, Any]]
    filing_claims: list[FilingClaim]
    citations: list[Citation]
    errors: list[str]


class RewrittenQueries(BaseModel):
    """Expanded semantic and lexical queries for hybrid SEC filing retrieval."""

    queries: list[str] = Field(min_length=1)


class DocumentGrade(BaseModel):
    """Relevance assessment for a single retrieved filing passage."""

    doc_id: str
    relevant: bool
    score: float = Field(ge=0.0, le=1.0)


class RelevanceGrades(BaseModel):
    """Batch relevance grading output."""

    grades: list[DocumentGrade]


class ExtractedClaimItem(BaseModel):
    """Single factual claim grounded in a graded SEC filing passage."""

    doc_id: str
    ticker: str
    claim_text: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class ExtractedClaims(BaseModel):
    """Structured claims extracted from verified SEC filings."""

    claims: list[ExtractedClaimItem]


async def query_rewriter_node(state: FilingSubgraphState) -> dict[str, Any]:
    """Rewrite the research objective into filing-specific lexical and semantic queries."""
    objective = state.get("objective", "")
    tickers = state.get("tickers", [])

    def _mock_rewrite() -> RewrittenQueries:
        queries = [f"{t} MD&A revenue gross margin risk factors" for t in tickers]
        queries.append(objective)
        return RewrittenQueries(queries=queries)

    parsed = await invoke_structured_llm(
        schema=RewrittenQueries,
        system_prompt=(
            "Rewrite the financial research objective into targeted SEC 10-K/10-Q "
            "search queries covering MD&A, Risk Factors, and financial notes."
        ),
        user_prompt=f"Objective: {objective}\nTickers: {tickers}",
        mock_factory=_mock_rewrite,
    )
    return {"rewritten_queries": parsed.queries}


async def hybrid_retriever_node(state: FilingSubgraphState) -> dict[str, Any]:
    """Retrieve SEC filing chunks strictly enforcing filing_date <= as_of_date."""
    tickers = {t.upper() for t in state.get("tickers", [])}
    as_of_date = state["as_of_date"]

    # TODO: Replace mock corpus filter with hybrid vector + BM25 search (e.g., pgvector/Qdrant) in Phase 2.
    # Anti-lookahead invariant: NEVER surface filings published after as_of_date.
    filtered = [
        doc
        for doc in _MOCK_FILING_CORPUS
        if doc["ticker"] in tickers and doc["filing_date"] <= as_of_date
    ]

    if not filtered and tickers:
        for ticker in sorted(tickers):
            filtered.append(
                {
                    "doc_id": f"{ticker.lower()}-10k-mock",
                    "ticker": ticker,
                    "form_type": "10-K",
                    "filing_date": min(as_of_date, "2025-06-30"),
                    "section": "MD&A",
                    "text": (
                        f"{ticker} reported steady top-line growth and disciplined operating "
                        f"expense management through {as_of_date}."
                    ),
                    "url": f"https://www.sec.gov/edgar/searchedgar/companysearch?ticker={ticker}",
                }
            )

    return {"retrieved_docs": filtered}


async def relevance_grader_node(state: FilingSubgraphState) -> dict[str, Any]:
    """Filter retrieved filing chunks using structured relevance grading."""
    docs = state.get("retrieved_docs", [])
    objective = state.get("objective", "")

    if not docs:
        return {"graded_docs": []}

    def _mock_grades() -> RelevanceGrades:
        return RelevanceGrades(
            grades=[
                DocumentGrade(doc_id=d["doc_id"], relevant=True, score=0.92)
                for d in docs
            ]
        )

    doc_summary = "\n".join(
        f"[{d['doc_id']}] ({d['ticker']} {d['form_type']} {d['filing_date']}): {d['text']}"
        for d in docs
    )
    graded = await invoke_structured_llm(
        schema=RelevanceGrades,
        system_prompt="Grade each SEC filing excerpt for relevance to the objective.",
        user_prompt=f"Objective: {objective}\n\nExcerpts:\n{doc_summary}",
        mock_factory=_mock_grades,
    )
    relevant_scores = {g.doc_id: g.score for g in graded.grades if g.relevant}
    graded_docs = [
        {**d, "relevance_score": relevant_scores[d["doc_id"]]}
        for d in docs
        if d["doc_id"] in relevant_scores
    ]
    return {"graded_docs": graded_docs}


async def claim_extractor_node(state: FilingSubgraphState) -> dict[str, Any]:
    """Extract cited factual claims from graded SEC filing excerpts."""
    graded_docs = state.get("graded_docs", [])
    task_id = state.get("task_id", "filing-1")

    if not graded_docs:
        return {
            "filing_claims": [],
            "citations": [],
            "errors": [f"[filing:{task_id}] No filings available on or before {state['as_of_date']}."],
        }

    def _mock_claims() -> ExtractedClaims:
        return ExtractedClaims(
            claims=[
                ExtractedClaimItem(
                    doc_id=d["doc_id"],
                    ticker=d["ticker"],
                    claim_text=d["text"],
                    relevance_score=float(d.get("relevance_score", 0.9)),
                )
                for d in graded_docs
            ]
        )

    doc_context = "\n".join(
        f"[{d['doc_id']}] {d['ticker']} {d['form_type']} ({d['filing_date']}): {d['text']}"
        for d in graded_docs
    )
    extracted = await invoke_structured_llm(
        schema=ExtractedClaims,
        system_prompt="Extract concise, verifiable factual claims grounded strictly in the provided SEC filings.",
        user_prompt=f"Excerpts:\n{doc_context}",
        mock_factory=_mock_claims,
    )

    docs_by_id = {d["doc_id"]: d for d in graded_docs}
    claims: list[FilingClaim] = []
    citations: list[Citation] = []
    seen_citations: set[str] = set()

    for item in extracted.claims:
        doc = docs_by_id.get(item.doc_id)
        if not doc:
            continue
        citation_id = f"filing-{doc['doc_id']}"
        claims.append(
            FilingClaim(
                task_id=task_id,
                ticker=doc["ticker"],
                form_type=doc["form_type"],
                filing_date=doc["filing_date"],
                section=doc["section"],
                claim_text=item.claim_text,
                relevance_score=item.relevance_score,
                citation_id=citation_id,
            )
        )
        if citation_id not in seen_citations:
            seen_citations.add(citation_id)
            citations.append(
                Citation(
                    source_id=citation_id,
                    source_type="sec_filing",
                    ticker=doc["ticker"],
                    title=f"{doc['ticker']} Form {doc['form_type']} ({doc['section']})",
                    published_or_filing_date=doc["filing_date"],
                    excerpt=doc["text"],
                    url=doc["url"],
                )
            )

    return {"filing_claims": claims, "citations": citations}


def build_filing_subgraph():
    """Build and compile the SEC filing analysis subgraph."""
    builder = StateGraph(FilingSubgraphState)
    builder.add_node("query_rewriter", query_rewriter_node)
    builder.add_node("hybrid_retriever", hybrid_retriever_node)
    builder.add_node("relevance_grader", relevance_grader_node)
    builder.add_node("claim_extractor", claim_extractor_node)

    builder.add_edge(START, "query_rewriter")
    builder.add_edge("query_rewriter", "hybrid_retriever")
    builder.add_edge("hybrid_retriever", "relevance_grader")
    builder.add_edge("relevance_grader", "claim_extractor")
    builder.add_edge("claim_extractor", END)
    return builder.compile()


filing_subgraph = build_filing_subgraph()


async def run_filing_subgraph(
    state: FinancialGraphState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Parent-graph node adapter invoking filing_subgraph and returning additive deltas."""
    subtask: SubTask | None = next(
        (t for t in state.get("subtasks", []) if t["agent"] == "filing"),
        None,
    )
    sub_input: FilingSubgraphState = {
        "task_id": subtask["task_id"] if subtask else "filing-1",
        "objective": subtask["objective"] if subtask else state.get("query", ""),
        "tickers": (subtask["tickers"] if subtask else state.get("tickers", [])) or ["AAPL"],
        "as_of_date": subtask["as_of_date"] if subtask else state["as_of_date"],
    }
    output = await filing_subgraph.ainvoke(sub_input, config=config)
    return {
        "filing_claims": output.get("filing_claims", []),
        "citations": output.get("citations", []),
        "errors": output.get("errors", []),
    }
