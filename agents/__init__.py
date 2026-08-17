"""AI Research Employee agents — multi-agent pipeline.

Agents (in pipeline order):

1. :class:`SearchAgent`       — web search via Tavily
2. :class:`ResearchAgent`     — LLM-based source analysis & extraction
3. :class:`FactCheckerAgent`  — fact verification against sources
4. :class:`WriterAgent`       — Markdown report generation
5. :class:`ReviewerAgent`     — quality review & polish
6. :class:`PdfAgent`          — PDF report generation
7. :class:`ManagerAgent`      — top-level orchestrator
"""

from __future__ import annotations

from .manager_agent import ManagerAgent
from .research_agent import ResearchAgent
from .search_agent import SearchAgent
from .fact_checker_agent import FactCheckerAgent
from .writer_agent import WriterAgent
from .reviewer_agent import ReviewerAgent
from .pdf_agent import PdfAgent
from .state import ResearchState

__all__ = [
    "ManagerAgent",
    "SearchAgent",
    "ResearchAgent",
    "FactCheckerAgent",
    "WriterAgent",
    "ReviewerAgent",
    "PdfAgent",
    "ResearchState",
]
