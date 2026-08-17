from __future__ import annotations

import logging
from pathlib import Path

from tools.report_generator import PDFReport

logger = logging.getLogger(__name__)


class ExportService:
    def __init__(self) -> None:
        self._pdf_tool: PDFReport = PDFReport()

    def export_pdf(self, title: str, content: str, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        path = self._pdf_tool.build(
            title=title,
            content=content,
            output_path=output_path,
        )
        logger.info("PDF exported: %s", path)
        return path

    @staticmethod
    def export_markdown(content: str, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        logger.info("Markdown exported: %s", output_path)
        return output_path
