"""Tools available to the AI Research Employee."""

from __future__ import annotations

from .models import SearchResponse, SearchResult
from .report_generator import PDFReport
from .web_search import WebSearchTool

__all__ = [
    "WebSearchTool",
    "SearchResponse",
    "SearchResult",
    "PDFReport",
    "sanitize_filename",
]


def sanitize_filename(text: str, max_len: int = 60) -> str:
    return "".join(c if c.isalnum() or c in " -_" else "_" for c in text).strip().replace(" ", "_")[:max_len]
