"""ResearchAgent — responsible for source analysis.

Single responsibility: accept search results, de-duplicate sources, run LLM
extraction (findings, statistics, trends, challenges, opportunities,
executive summary), and return structured analysis.
"""

from __future__ import annotations

import logging

from agents.base import BaseAgent
from agents.prompts import (
    COMBINED_EXTRACTION_PROMPT,
    sources_user_prompt,
)
from agents.state import ResearchState
from config import Settings, load_settings
from tools.dedup import deduplicate
from tools.llm_client import LLMClient
from tools.models import SearchResult

logger = logging.getLogger(__name__)


class ResearchAgent(BaseAgent):
    """Analyse de-duplicated search results via LLM.

    Extracts key findings, statistics, trends, challenges, opportunities,
    and an executive summary from the source content.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(name="ResearchAgent")
        self.settings: Settings = settings or load_settings()
        self.llm: LLMClient = LLMClient(settings=self.settings.llm)

    def run(self, state: ResearchState) -> ResearchState:
        """Analyse the search results in ``state``.

        Args:
            state: Pipeline state containing ``search_response``.

        Returns:
            Updated state with ``unique_sources`` and ``analysis`` populated.
        """
        if state.search_response is None:
            state.errors["ResearchAgent"] = "No search results to analyse."
            return state

        query = state.search_response.query
        logger.info("[%s] analysing: %r", self.name, query)

        # De-duplicate.
        unique: list[SearchResult] = deduplicate(
            state.search_response.results,
            threshold=self.settings.analyst.dedup_threshold,
        )[: self.settings.analyst.max_sources]

        if not unique:
            logger.warning("[%s] no unique sources; returning empty analysis.", self.name)
            state.unique_sources = []
            state.analysis = self._empty_analysis()
            return state

        state.unique_sources = unique
        sources_text = self._format_sources(unique)

        # Single combined extraction call (replaces 5 ext + 1 summary).
        messages = [
            {"role": "system", "content": COMBINED_EXTRACTION_PROMPT},
            {"role": "user", "content": sources_user_prompt(query, sources_text)},
        ]
        try:
            data = self.llm.chat_json(messages)
        except Exception as exc:
            logger.error("[%s] combined extraction failed: %s", self.name, exc)
            state.analysis = self._empty_analysis()
            return state

        bundle = {
            "findings": data.get("findings", []),
            "statistics": data.get("statistics", []),
            "trends": data.get("trends", []),
            "challenges": data.get("challenges", []),
            "opportunities": data.get("opportunities", []),
            "summary": str(data.get("summary", "Executive summary could not be generated.")).strip(),
        }
        state.analysis = bundle
        logger.info("[%s] analysis complete (%d findings, %d stats, %d trends, %d challenges, %d opps).",
                    self.name, len(bundle["findings"]), len(bundle["statistics"]),
                    len(bundle["trends"]), len(bundle["challenges"]), len(bundle["opportunities"]))
        return state

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _format_sources(self, sources: list[SearchResult]) -> str:
        """Concatenate sources into a single text block, capped by char budget."""
        budget = self.settings.llm.max_source_chars
        chunks: list[str] = []
        used = 0
        for idx, src in enumerate(sources, start=1):
            content = src.content.strip()
            chunk = f"[{idx}] Title: {src.title}\nURL: {src.url}\nContent: {content}\n"
            if used + len(chunk) > budget:
                remaining = budget - used
                if remaining > 200:
                    chunks.append(chunk[:remaining] + "...\n")
                break
            chunks.append(chunk)
            used += len(chunk)
        return "\n".join(chunks)

    @staticmethod
    def _empty_analysis() -> dict:
        return {
            "findings": [],
            "statistics": [],
            "trends": [],
            "challenges": [],
            "opportunities": [],
            "summary": "No data to analyse.",
        }
