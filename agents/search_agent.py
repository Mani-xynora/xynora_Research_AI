"""SearchAgent — responsible for web search via Tavily.

Single responsibility: accept a query, fetch the top N results, and return
a structured :class:`SearchResponse`.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from agents.base import BaseAgent, RetryExhausted
from agents.state import ResearchState
from config import PROJECT_ROOT, Settings, load_settings
from tools.models import SearchResponse
from tools import sanitize_filename
from tools.web_search import WebSearchTool

logger = logging.getLogger(__name__)


class SearchAgent(BaseAgent):
    """Performs web search for a given query.

    Delegates to :class:`WebSearchTool` (Tavily) and persists the raw
    response to ``reports/``.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(name="SearchAgent")
        self.settings: Settings = settings or load_settings()
        self._tool: WebSearchTool = WebSearchTool(settings=self.settings)

    def run(self, state: ResearchState) -> ResearchState:
        """Execute the web search step.

        Args:
            state: Pipeline state containing the query.

        Returns:
            Updated state with ``search_response`` populated.
        """
        query = state.query
        if not query:
            state.errors["SearchAgent"] = "No query provided."
            return state

        logger.info("[%s] searching: %r", self.name, query)

        try:
            response: SearchResponse = self._run_with_retry(
                self._tool.search,
                query=query,
                max_results=self.settings.search.max_results,
            )
        except RetryExhausted as exc:
            state.errors["SearchAgent"] = f"Search failed after retries: {exc}"
            logger.error("[%s] %s", self.name, state.errors["SearchAgent"])
            return state
        except Exception as exc:
            state.errors["SearchAgent"] = f"Search failed: {exc}"
            logger.error("[%s] %s", self.name, state.errors["SearchAgent"])
            return state

        state.search_response = response
        self._save_raw(response)
        logger.info("[%s] %d results found.", self.name, len(response.results))
        return state

    async def run_async(self, state: ResearchState) -> ResearchState:
        """Async variant of :meth:`run`."""
        query = state.query
        if not query:
            state.errors["SearchAgent"] = "No query provided."
            return state

        logger.info("[%s] searching (async): %r", self.name, query)

        try:
            response: SearchResponse = await self._run_with_retry_async(
                self._tool.search_async,
                query=query,
                max_results=self.settings.search.max_results,
            )
        except RetryExhausted as exc:
            state.errors["SearchAgent"] = f"Search failed after retries: {exc}"
            logger.error("[%s] %s", self.name, state.errors["SearchAgent"])
            return state
        except Exception as exc:
            state.errors["SearchAgent"] = f"Search failed: {exc}"
            logger.error("[%s] %s", self.name, state.errors["SearchAgent"])
            return state

        state.search_response = response
        self._save_raw(response)
        logger.info("[%s] %d results found.", self.name, len(response.results))
        return state

    def _save_raw(self, response: SearchResponse) -> Path:
        """Persist the raw API response as JSON for audit."""
        reports_dir = PROJECT_ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = sanitize_filename(response.query)
        path = reports_dir / f"{ts}_search_{safe}.json"
        path.write_text(json.dumps(response.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path
