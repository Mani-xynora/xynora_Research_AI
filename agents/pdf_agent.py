"""PdfAgent — generates a professional PDF from a Markdown report.

Single responsibility: accept a Markdown report string and convert it to a
PDF using the :class:`PDFReport` tool.
"""

from __future__ import annotations

import logging
from pathlib import Path

from agents.base import BaseAgent
from agents.state import ResearchState
from config import Settings, load_settings
from tools.report_generator import PDFReport

logger = logging.getLogger(__name__)


class PdfAgent(BaseAgent):
    """Generate a professional PDF report from the reviewed or raw Markdown.

    The PDF includes:
      - Title page (with title, subtitle, author, date)
      - Table of Contents
      - Running headers (report title)
      - Footers with page numbers
      - The full report content rendered from Markdown
    """

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(name="PdfAgent")
        self.settings: Settings = settings or load_settings()

    def run(
        self,
        state: ResearchState,
        *,
        author: str | None = None,
        subtitle: str | None = None,
    ) -> ResearchState:
        """Generate a PDF from the report in ``state``.

        Args:
            state:    Pipeline state containing ``reviewed_report`` or
                      ``markdown_report``.
            author:   Optional author name for the title page.
            subtitle: Optional subtitle for the title page.

        Returns:
            Updated state with ``pdf_path`` populated.
        """
        content = state.reviewed_report or state.markdown_report
        if not content:
            state.errors["PdfAgent"] = "No report content to render as PDF."
            return state

        title = f"Research Report: {state.query}"
        output_dir = Path("output")
        output_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in title)[:80].strip().replace(" ", "_")
        output_path = output_dir / f"{safe}.pdf"

        logger.info("[%s] generating PDF: %s", self.name, output_path)

        try:
            report_tool = PDFReport(settings=self.settings.report)
            pdf_path: Path = report_tool.build(
                title=title,
                content=content,
                subtitle=subtitle,
                author=author,
                output_path=output_path,
            )
            state.pdf_path = pdf_path
            logger.info("[%s] PDF saved: %s", self.name, pdf_path)
        except Exception as exc:
            state.errors["PdfAgent"] = f"PDF generation failed: {exc}"
            logger.error("[%s] %s", self.name, exc)

        return state
