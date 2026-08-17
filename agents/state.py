"""Shared state object that flows through the multi-agent pipeline.

Each agent reads from and writes to a :class:`ResearchState` instance,
enabling clean data hand-off without tight coupling between agents.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tools.models import SearchResponse, SearchResult


@dataclass
class ResearchState:
    """Mutable state container for the research-to-PDF pipeline.

    Attributes:
        query:             The original research query.
        search_response:   Raw response from the web search.
        unique_sources:    De-duplicated source list.
        analysis:          Dict of findings / statistics / trends / challenges /
                           opportunities / summary extracted by ResearchAgent.
        verified_analysis: Analysis dict with fact-check annotations.
        markdown_report:   Full Markdown report string produced by WriterAgent.
        reviewed_report:   Markdown after quality review by ReviewerAgent.
        pdf_path:          Filesystem path of the final PDF.
        errors:            Accumulated errors per agent.
    """

    query: str = ""
    search_response: SearchResponse | None = None
    unique_sources: list[SearchResult] | None = None
    analysis: dict[str, Any] | None = None
    verified_analysis: dict[str, Any] | None = None
    markdown_report: str | None = None
    reviewed_report: str | None = None
    pdf_path: Path | None = None
    errors: dict[str, str] = field(default_factory=dict)
