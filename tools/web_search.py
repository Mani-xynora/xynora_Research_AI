"""Web search tool backed by the Tavily Search API.

This module exposes a single :class:`WebSearchTool` class that performs a web
search via Tavily, extracts the top ``max_results`` results (title, URL and
content), and returns them as structured JSON (:class:`SearchResponse`).

Both sync and async search methods are provided.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from tavily import TavilyClient

from config import Settings, load_settings
from tools.models import SearchResponse, SearchResult

logger = logging.getLogger(__name__)


class WebSearchTool:
    """Perform web searches using the Tavily API (sync and async).

    Example:
        >>> tool = WebSearchTool()
        >>> response = tool.search("Latest advances in LLMs")
        >>> print(response.to_json())
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialise the tool with configuration and a Tavily client.

        Args:
            settings: Optional pre-loaded settings. When ``None`` the settings
                are loaded from ``config/settings.yaml`` and the environment.
        """
        self.settings: Settings = settings or load_settings()

        if not self.settings.tavily_api_key:
            raise ValueError(
                "TAVILY_API_KEY is not set. "
                "Provide it via the .env file or an environment variable."
            )

        self._client: TavilyClient = TavilyClient(api_key=self.settings.tavily_api_key)
        logger.info("WebSearchTool initialised (max_results=%d).", self.settings.search.max_results)

    def search(self, query: str, max_results: int | None = None) -> SearchResponse:
        """Search the web for ``query`` and return structured results (sync).

        Args:
            query:       The natural-language search query.
            max_results: Override the configured maximum number of results.

        Returns:
            A :class:`SearchResponse` containing the query, an optional
            synthesised answer, and up to ``max_results`` results.
        """
        limit = max_results or self.settings.search.max_results
        logger.info("Searching Tavily for: %r (limit=%d)", query, limit)

        raw: dict[str, Any] = self._client.search(
            query=query,
            max_results=limit,
            include_answer=self.settings.search.include_answer,
            search_depth=self.settings.search.search_depth,
            topic=self.settings.search.topic,
        )

        return self._build_response(query, raw)

    async def search_async(self, query: str, max_results: int | None = None) -> SearchResponse:
        """Search the web for ``query`` and return structured results (async).

        The underlying Tavily SDK is synchronous, so the call is offloaded to a
        thread pool via ``asyncio.to_thread`` to avoid blocking the event loop.

        Args:
            query:       The natural-language search query.
            max_results: Override the configured maximum number of results.

        Returns:
            A :class:`SearchResponse` containing the query, an optional
            synthesised answer, and up to ``max_results`` results.
        """
        limit = max_results or self.settings.search.max_results
        logger.info("Searching Tavily (async) for: %r (limit=%d)", query, limit)

        raw: dict[str, Any] = await asyncio.to_thread(
            self._client.search,
            query=query,
            max_results=limit,
            include_answer=self.settings.search.include_answer,
            search_depth=self.settings.search.search_depth,
            topic=self.settings.search.topic,
        )

        return self._build_response(query, raw)

    def _build_response(self, query: str, raw: dict[str, Any]) -> SearchResponse:
        """Build a typed SearchResponse from the raw API result."""
        results: list[SearchResult] = [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                content=item.get("content", ""),
            )
            for item in raw.get("results", [])
        ]
        response = SearchResponse(
            query=query,
            answer=raw.get("answer"),
            results=results,
        )
        logger.info("Search completed: %d results returned.", len(results))
        return response



