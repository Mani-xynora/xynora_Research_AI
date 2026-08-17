"""WriterAgent — produces the final Markdown report.

Single responsibility: accept the verified analysis and produce a polished,
well-structured Markdown research report.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from agents.base import BaseAgent
from agents.report_renderer import render_report
from agents.state import ResearchState
from config import PROJECT_ROOT, Settings, load_settings
from tools import sanitize_filename

logger = logging.getLogger(__name__)


class WriterAgent(BaseAgent):
    """Write a structured Markdown report from the verified analysis.

    Two modes:
      1. **Structured render** (default) — uses :func:`render_report` to
         assemble deterministic Markdown from the analysis dict.
      2. **LLM polish** (optional) — delegates the writing to the LLM for
         a more narrative style.  Controlled via config.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(name="WriterAgent")
        self.settings: Settings = settings or load_settings()

    def run(self, state: ResearchState) -> ResearchState:
        """Write the Markdown report into ``state.markdown_report``.

        Args:
            state: Pipeline state with ``verified_analysis`` or ``analysis``.

        Returns:
            Updated state with ``markdown_report`` populated.
        """
        analysis = state.verified_analysis or state.analysis
        if not analysis:
            state.errors["WriterAgent"] = "No analysis data to write."
            return state

        query = state.query
        sources = [
            {"title": s.title, "url": s.url}
            for s in (state.unique_sources or [])
        ]

        logger.info("[%s] writing report for: %r", self.name, query)

        report: str = render_report(
            query=query,
            summary=analysis.get("summary", ""),
            findings=analysis.get("findings", []),
            statistics=analysis.get("statistics", []),
            trends=analysis.get("trends", []),
            challenges=analysis.get("challenges", []),
            opportunities=analysis.get("opportunities", []),
            sources=sources,
        )

        # Persist to reports/.
        self._save_report(query, report)

        state.markdown_report = report
        logger.info("[%s] report written (%d chars).", self.name, len(report))
        return state

    def _save_report(self, query: str, report: str) -> Path:
        """Write the Markdown report to ``reports/``."""
        reports_dir = PROJECT_ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = sanitize_filename(query)
        path = reports_dir / f"{ts}_report_{safe}.md"
        path.write_text(report, encoding="utf-8")
        logger.info("[%s] report saved: %s", self.name, path)
        return path
