"""Render structured analysis data into the final Markdown report."""

from __future__ import annotations

from datetime import datetime
from typing import Any


def render_report(
    *,
    query: str,
    summary: str,
    findings: list[dict[str, Any]],
    statistics: list[dict[str, Any]],
    trends: list[dict[str, Any]],
    challenges: list[dict[str, Any]],
    opportunities: list[dict[str, Any]],
    sources: list[dict[str, str]],
) -> str:
    """Assemble the final Markdown research report.

    Args:
        query:         The original research topic.
        summary:       Executive summary text.
        findings:      Key findings (fact + sources).
        statistics:    Extracted statistics.
        trends:        Detected trends.
        challenges:    Identified challenges.
        opportunities: Surfaced opportunities.
        sources:       Deduplicated source list (title + url).

    Returns:
        A complete Markdown string with the required sections.
    """
    lines: list[str] = []

    # --- Title block -----------------------------------------------------
    lines.append(f"# Research Report: {query}")
    lines.append("")
    lines.append(f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ")
    lines.append(f"_Sources analysed: {len(sources)}_")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Executive Summary ----------------------------------------------
    lines.append("# Executive Summary")
    lines.append("")
    lines.append(summary or "_No summary available._")
    lines.append("")

    # --- Key Findings ----------------------------------------------------
    lines.append("# Key Findings")
    lines.append("")
    if findings:
        for i, f in enumerate(findings, start=1):
            lines.append(f"{i}. {f.get('fact', '')}")
            srcs = f.get("sources") or []
            if srcs:
                lines.append(f"   - Sources: {_format_sources(srcs)}")
            lines.append("")
    else:
        lines.append("_No key findings identified._")
        lines.append("")

    # --- Important Statistics -------------------------------------------
    lines.append("# Important Statistics")
    lines.append("")
    if statistics:
        lines.append("| # | Metric | Value | Year | Source |")
        lines.append("|---|--------|-------|------|--------|")
        for i, s in enumerate(statistics, start=1):
            metric = _escape_md(s.get("metric", ""))
            value = _escape_md(s.get("value", ""))
            year = _escape_md(str(s.get("year") or ""))
            source = _escape_md(s.get("source", ""))
            lines.append(f"| {i} | {metric} | {value} | {year} | {source} |")
        lines.append("")
    else:
        lines.append("_No statistics identified._")
        lines.append("")

    # --- Industry Trends ------------------------------------------------
    lines.append("# Industry Trends")
    lines.append("")
    if trends:
        for t in trends:
            direction = t.get("direction", "")
            lines.append(f"### {t.get('trend', '')} ({direction})")
            lines.append("")
            lines.append(t.get("description", ""))
            srcs = t.get("sources") or []
            if srcs:
                lines.append("")
                lines.append(f"Sources: {_format_sources(srcs)}")
            lines.append("")
    else:
        lines.append("_No trends identified._")
        lines.append("")

    # --- Challenges -----------------------------------------------------
    lines.append("# Challenges")
    lines.append("")
    if challenges:
        for i, c in enumerate(challenges, start=1):
            lines.append(f"{i}. **{c.get('challenge', '')}**")
            impact = c.get("impact")
            if impact:
                lines.append(f"   - Impact: {impact}")
            srcs = c.get("sources") or []
            if srcs:
                lines.append(f"   - Sources: {_format_sources(srcs)}")
            lines.append("")
    else:
        lines.append("_No challenges identified._")
        lines.append("")

    # --- Opportunities --------------------------------------------------
    lines.append("# Opportunities")
    lines.append("")
    if opportunities:
        for i, o in enumerate(opportunities, start=1):
            lines.append(f"{i}. **{o.get('opportunity', '')}**")
            rationale = o.get("rationale")
            if rationale:
                lines.append(f"   - Rationale: {rationale}")
            srcs = o.get("sources") or []
            if srcs:
                lines.append(f"   - Sources: {_format_sources(srcs)}")
            lines.append("")
    else:
        lines.append("_No opportunities identified._")
        lines.append("")

    # --- References -----------------------------------------------------
    lines.append("# References")
    lines.append("")
    if sources:
        for i, s in enumerate(sources, start=1):
            title = s.get("title", "Untitled")
            url = s.get("url", "")
            lines.append(f"{i}. [{title}]({url})")
        lines.append("")
    else:
        lines.append("_No sources._")
        lines.append("")

    return "\n".join(lines)


def _format_sources(urls: list[str]) -> str:
    """Render a list of source URLs as a comma-separated Markdown list."""
    return ", ".join(urls)


def _escape_md(text: str) -> str:
    """Escape pipe characters so table cells render correctly."""
    return text.replace("|", "\\|").replace("\n", " ")
