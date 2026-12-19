"""Synthesis, deterministic + LLM auditing, caveat fallback, and export nodes."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.llm import invoke_structured_llm, invoke_text_llm
from app.state import AuditIssue, Citation, FinancialGraphState

_MAX_AUDIT_RETRIES = 3
_CITATION_REF_RE = re.compile(r"\[([a-z]+-[a-zA-Z0-9._-]+)\]")


class DetectedContradiction(BaseModel):
    """Single cross-source contradiction identified by the auditor LLM."""

    severity: Literal["critical", "warning"]
    target_agent: Literal["quant", "filing", "market", "synthesizer"]
    description: str
    expected_value: str | None = None
    observed_value: str | None = None


class ContradictionReport(BaseModel):
    """Pydantic v2 structured output for cross-source contradiction detection."""

    contradictions: list[DetectedContradiction] = Field(default_factory=list)


def _format_mock_draft(state: FinancialGraphState) -> str:
    """Build a deterministic, citation-grounded markdown report when MOCK_LLM=true."""
    tickers = state.get("tickers", [])
    as_of_date = state.get("as_of_date", "")
    quant_results = state.get("quant_results", [])
    filing_claims = state.get("filing_claims", [])
    market_data = state.get("market_data", [])

    lines: list[str] = [
        f"# Financial Analysis Report ({', '.join(tickers)})",
        f"**As-of Date (Anti-Lookahead Cutoff):** `{as_of_date}`",
        "",
        "## 1. Quantitative Metrics",
    ]
    if quant_results:
        for res in quant_results:
            cite_id = f"quant-{res['ticker']}-{as_of_date}"
            lines.append(
                f"- **{res['ticker']} — {res['metric_name']}**: {res['value']}{res['unit']} [{cite_id}]"
            )
    else:
        lines.append("- No quantitative metrics available.")

    lines.extend(["", "## 2. SEC Filing Evidence"])
    if filing_claims:
        for claim in filing_claims:
            lines.append(
                f"- **{claim['ticker']} ({claim['form_type']}, {claim['filing_date']}, "
                f"{claim['section']})**: {claim['claim_text']} [{claim['citation_id']}]"
            )
    else:
        lines.append("- No SEC filing claims retrieved.")

    lines.extend(["", "## 3. Market & Transcript Intelligence"])
    if market_data:
        for snap in market_data:
            cite_id = f"market-price-{snap['ticker']}-{as_of_date}"
            lines.append(
                f"- **{snap['ticker']}**: Close `${snap['close_price']}`, "
                f"Period Return `{snap['period_return_pct']}%`, "
                f"Annualized Vol `{snap['volatility_annualized_pct']}%` [{cite_id}]"
            )
            for quote in snap.get("transcript_highlights", []):
                lines.append(f"  - Transcript/News: {quote}")
    else:
        lines.append("- No market data available.")

    return "\n".join(lines)


async def synthesizer_node(state: FinancialGraphState) -> dict[str, Any]:
    """Synthesize quant, filing, and market evidence into a cited draft report."""
    system_prompt = (
        "You are a senior equity research analyst. Synthesize the quantitative results, "
        "SEC filing claims, and market snapshots into a concise, decision-grade markdown "
        "report. Cite every factual claim using exact [source_id] brackets."
    )
    user_prompt = (
        f"Query: {state.get('query')}\n"
        f"Tickers: {state.get('tickers')}\n"
        f"As-of Date: {state.get('as_of_date')}\n"
        f"Quant Results: {state.get('quant_results', [])}\n"
        f"Filing Claims: {state.get('filing_claims', [])}\n"
        f"Market Data: {state.get('market_data', [])}\n"
        f"Citations: {state.get('citations', [])}"
    )

    draft = await invoke_text_llm(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mock_factory=lambda: _format_mock_draft(state),
    )
    return {"draft_report": draft}


def _run_deterministic_audit(state: FinancialGraphState) -> list[AuditIssue]:
    """Perform deterministic citation, numeric grounding, and anti-lookahead checks."""
    issues: list[AuditIssue] = []
    draft = state.get("draft_report", "")
    as_of_date = state.get("as_of_date", "")
    citations = state.get("citations", [])
    quant_results = state.get("quant_results", [])
    errors = state.get("errors", [])

    known_ids = {c["source_id"] for c in citations}
    referenced_ids = set(_CITATION_REF_RE.findall(draft))

    if not citations:
        issues.append(
            AuditIssue(
                issue_id="det-no-citations",
                severity="critical",
                category="missing_citation",
                target_agent="filing",
                description="No source citations were produced by any specialist subgraph.",
                expected_value=">=1 citation",
                observed_value="0",
            )
        )

    missing_refs = sorted(referenced_ids - known_ids)
    if missing_refs:
        issues.append(
            AuditIssue(
                issue_id="det-dangling-citation",
                severity="critical",
                category="missing_citation",
                target_agent="synthesizer",
                description=f"Draft cites unknown source IDs: {', '.join(missing_refs)}",
                expected_value="valid source_ids",
                observed_value=", ".join(missing_refs),
            )
        )

    for cite in citations:
        if as_of_date and cite["published_or_filing_date"] > as_of_date:
            issues.append(
                AuditIssue(
                    issue_id=f"det-lookahead-{cite['source_id']}",
                    severity="critical",
                    category="lookahead_violation",
                    target_agent="filing" if cite["source_type"] == "sec_filing" else "market",
                    description=(
                        f"Source {cite['source_id']} dated {cite['published_or_filing_date']} "
                        f"exceeds as_of_date {as_of_date}."
                    ),
                    expected_value=f"<= {as_of_date}",
                    observed_value=cite["published_or_filing_date"],
                )
            )

    for qres in quant_results:
        if qres.get("success") and qres.get("value") is not None:
            val_str = str(qres["value"])
            if val_str not in draft:
                issues.append(
                    AuditIssue(
                        issue_id=f"det-numeric-{qres['ticker']}-{qres['metric_name']}",
                        severity="warning",
                        category="numeric_mismatch",
                        target_agent="quant",
                        description=(
                            f"Quant metric {qres['ticker']} {qres['metric_name']}={val_str} "
                            "not reflected verbatim in draft report."
                        ),
                        expected_value=val_str,
                        observed_value="missing",
                    )
                )

    if errors:
        issues.append(
            AuditIssue(
                issue_id="det-upstream-errors",
                severity="warning",
                category="execution_error",
                target_agent="quant",
                description=f"Subgraph reported execution warnings: {'; '.join(errors)}",
                expected_value="0 errors",
                observed_value=str(len(errors)),
            )
        )

    return issues


async def auditor_node(state: FinancialGraphState) -> dict[str, Any]:
    """Audit draft_report with deterministic checks and structured contradiction detection."""
    det_issues = _run_deterministic_audit(state)

    contradiction_report = await invoke_structured_llm(
        schema=ContradictionReport,
        system_prompt=(
            "You are a financial compliance auditor. Check for contradictions between "
            "quantitative calculations, SEC filing claims, market data, and the draft report."
        ),
        user_prompt=(
            f"Draft Report:\n{state.get('draft_report', '')}\n\n"
            f"Quant: {state.get('quant_results', [])}\n"
            f"Filings: {state.get('filing_claims', [])}\n"
            f"Market: {state.get('market_data', [])}"
        ),
        mock_factory=lambda: ContradictionReport(contradictions=[]),
    )

    llm_issues: list[AuditIssue] = [
        AuditIssue(
            issue_id=f"llm-contradiction-{idx + 1}",
            severity=item.severity,
            category="contradiction",
            target_agent=item.target_agent,
            description=item.description,
            expected_value=item.expected_value,
            observed_value=item.observed_value,
        )
        for idx, item in enumerate(contradiction_report.contradictions)
    ]

    all_issues = det_issues + llm_issues
    critical_issues = [i for i in all_issues if i["severity"] == "critical"]
    audit_passed = len(critical_issues) == 0

    current_retries = state.get("retry_count", 0)
    retry_targets: list[Literal["quant", "filing", "market"]] = []
    next_retry_count = current_retries

    if not audit_passed and current_retries < _MAX_AUDIT_RETRIES:
        next_retry_count = current_retries + 1
        raw_targets = {
            i["target_agent"]
            for i in critical_issues
            if i["target_agent"] in {"quant", "filing", "market"}
        }
        retry_targets = sorted(raw_targets) if raw_targets else ["quant", "filing"]  # type: ignore[assignment]

    return {
        "audit_issues": all_issues,
        "audit_passed": audit_passed,
        "retry_count": next_retry_count,
        "retry_targets": retry_targets,
    }


async def caveat_wrapper_node(state: FinancialGraphState) -> dict[str, Any]:
    """Attach explicit caveat disclosures when audit issues persist after max retries."""
    issues = state.get("audit_issues", [])
    caveat_notes = [f"[{i['severity'].upper()}] {i['category']}: {i['description']}" for i in issues]
    banner_lines = [
        "> [!WARNING]",
        f"> Automated audit did not fully clear after {_MAX_AUDIT_RETRIES} targeted retries. "
        "Review the caveats below before relying on this output:",
        *[f"> - {note}" for note in caveat_notes],
        "",
    ]
    wrapped_report = "\n".join(banner_lines) + state.get("draft_report", "")
    return {
        "caveat_notes": caveat_notes,
        "final_report": wrapped_report,
    }


async def export_node(state: FinancialGraphState) -> dict[str, Any]:
    """Finalize the report and assemble a deduplicated JSON export payload."""
    final_report = state.get("final_report") or state.get("draft_report", "")
    seen: set[str] = set()
    unique_citations: list[Citation] = []
    for cite in state.get("citations", []):
        if cite["source_id"] not in seen:
            seen.add(cite["source_id"])
            unique_citations.append(cite)

    payload = {
        "query": state.get("query"),
        "tickers": state.get("tickers", []),
        "as_of_date": state.get("as_of_date"),
        "audit_passed": state.get("audit_passed", False),
        "retry_count": state.get("retry_count", 0),
        "caveat_notes": state.get("caveat_notes", []),
        "citation_count": len(unique_citations),
        "citations": unique_citations,
        "quant_results": state.get("quant_results", []),
        "report_markdown": final_report,
    }
    return {
        "final_report": final_report,
        "export_payload": payload,
    }
