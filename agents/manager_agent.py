"""ManagerAgent — orchestrates the entire research-to-PDF pipeline.

The manager owns one instance of each sub-agent and provides convenience
methods to run the full pipeline or individual stages.
"""

from __future__ import annotations

import asyncio
import logging

from agents.base import BaseAgent
from agents.fact_checker_agent import FactCheckerAgent
from agents.pdf_agent import PdfAgent
from agents.research_agent import ResearchAgent
from agents.reviewer_agent import ReviewerAgent
from agents.search_agent import SearchAgent
from agents.state import ResearchState
from agents.writer_agent import WriterAgent
from config import Settings, load_settings

logger = logging.getLogger(__name__)


class ManagerAgent(BaseAgent):
    """Top-level orchestrator for the multi-agent research pipeline.

    Owns sub-agents and runs them in a configurable sequence.

    Pipeline steps (in order):
        1. :class:`SearchAgent`      — web search
        2. :class:`ResearchAgent`    — source analysis & extraction
        3. :class:`FactCheckerAgent` — fact verification
        4. :class:`WriterAgent`      — Markdown report writing
        5. :class:`ReviewerAgent`    — quality review
        6. :class:`PdfAgent`         — PDF generation
    """

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(name="ManagerAgent")
        self.settings: Settings = settings or load_settings()

        # Instantiate all sub-agents once.
        self.search_agent = SearchAgent(settings=self.settings)
        self.research_agent = ResearchAgent(settings=self.settings)
        self.fact_checker = FactCheckerAgent(settings=self.settings)
        self.writer = WriterAgent(settings=self.settings)
        self.reviewer = ReviewerAgent(settings=self.settings)
        self.pdf_agent = PdfAgent(settings=self.settings)

        logger.info("ManagerAgent initialised with 6 sub-agents.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        query: str,
        *,
        analyze: bool = True,
        fact_check: bool = True,
        review: bool = True,
        pdf: bool = False,
        author: str | None = None,
        subtitle: str | None = None,
        initial_state: ResearchState | None = None,
    ) -> ResearchState:
        """Run the research pipeline synchronously.

        Args:
            query:         The research query / topic.
            analyze:       Run ResearchAgent (source analysis).
            fact_check:    Run FactCheckerAgent (verification).
            review:        Run ReviewerAgent (quality review).
            pdf:           Generate a PDF via PdfAgent.
            author:        Author name for the PDF title page.
            subtitle:      Subtitle for the PDF title page.
            initial_state: Pre-populated state (e.g. with search results).
                           When provided, the search step is skipped.

        Returns:
            The final :class:`ResearchState` after all requested stages.
        """
        state = initial_state or ResearchState(query=query)
        skip_search = initial_state is not None and initial_state.search_response is not None
        return self._run_pipeline(state, analyze, fact_check, review, pdf, author, subtitle, skip_search)

    async def run_async(
        self,
        query: str,
        *,
        analyze: bool = True,
        fact_check: bool = True,
        review: bool = True,
        pdf: bool = False,
        author: str | None = None,
        subtitle: str | None = None,
        initial_state: ResearchState | None = None,
    ) -> ResearchState:
        """Run the research pipeline asynchronously.

        Network-bound steps (search, LLM calls) are truly async; local
        processing steps are offloaded to threads.

        Args:
            initial_state: Pre-populated state (e.g. with search results).
                           When provided, the search step is skipped.
        """
        state = initial_state or ResearchState(query=query)
        skip_search = initial_state is not None and initial_state.search_response is not None

        # Step 1: Search (skipped if initial_state provided).
        if not skip_search:
            state = await self.search_agent.run_async(state)
        if not state.search_response:
            logger.warning("[Manager] Search failed; aborting pipeline.")
            return state

        # Steps 2–5: can run concurrently where possible, but each depends
        # on the previous output so we run them sequentially.
        if analyze:
            state = await asyncio.to_thread(self.research_agent.run, state)
            if not state.analysis:
                logger.warning("[Manager] Analysis returned empty; skipping fact-check / writer.")

        if fact_check and state.analysis:
            state = await asyncio.to_thread(self.fact_checker.run, state)

        if analyze:
            state = await asyncio.to_thread(self.writer.run, state)

        if review and state.markdown_report:
            state = await asyncio.to_thread(self.reviewer.run, state)

        if pdf:
            state = await asyncio.to_thread(
                self.pdf_agent.run, state, author=author, subtitle=subtitle
            )

        return state

    # ------------------------------------------------------------------
    # Internal pipeline
    # ------------------------------------------------------------------

    def _run_pipeline(
        self,
        state: ResearchState,
        analyze: bool,
        fact_check: bool,
        review: bool,
        pdf: bool,
        author: str | None,
        subtitle: str | None,
        skip_search: bool = False,
    ) -> ResearchState:
        """Execute the sequential sync pipeline."""
        # Step 1 — always (unless search results are already provided).
        if not skip_search:
            state = self.search_agent.run(state)
            if not state.search_response:
                logger.warning("[Manager] Search failed; aborting pipeline.")
                return state

        # Step 2 — analysis.
        if analyze:
            state = self.research_agent.run(state)

        # Step 3 — fact-check.
        if fact_check and state.analysis:
            state = self.fact_checker.run(state)

        # Step 4 — write report.
        if analyze:
            state = self.writer.run(state)

        # Step 5 — review.
        if review and state.markdown_report:
            state = self.reviewer.run(state)

        # Step 6 — PDF.
        if pdf:
            state = self.pdf_agent.run(state, author=author, subtitle=subtitle)

        return state

    def summarize(self, state: ResearchState) -> str:
        """Produce a human-readable summary of the pipeline results."""
        lines = [f"Query: {state.query}", ""]

        if state.search_response:
            lines.append(f"Search: {len(state.search_response.results)} results")
        if state.analysis:
            a = state.analysis
            lines.append(
                f"Analysis: {len(a.get('findings', []))} findings, "
                f"{len(a.get('statistics', []))} stats, "
                f"{len(a.get('trends', []))} trends, "
                f"{len(a.get('challenges', []))} challenges, "
                f"{len(a.get('opportunities', []))} opportunities"
            )
        if state.verified_analysis:
            fc = state.verified_analysis.get("_fact_check", {})
            overall = fc.get("overall_confidence")
            confidence = f"{overall:.0%}" if isinstance(overall, (int, float)) else "?"
            lines.append(f"Fact-check: {fc.get('issues_found', '?')} issues, "
                         f"confidence {confidence}")
        if state.markdown_report:
            lines.append(f"Report: {len(state.markdown_report)} chars written")
        if state.reviewed_report:
            lines.append(f"Review: {len(state.reviewed_report)} chars after review")
        if state.pdf_path:
            lines.append(f"PDF: {state.pdf_path}")
        if state.errors:
            lines.append("")
            lines.append("Errors:")
            for agent, err in state.errors.items():
                lines.append(f"  - {agent}: {err}")

        return "\n".join(lines)
