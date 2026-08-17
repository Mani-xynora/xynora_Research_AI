"""ReviewerAgent — performs quality review on the draft report.

Single responsibility: accept a Markdown report, run an LLM quality review,
and produce an improved/refined version.
"""

from __future__ import annotations

import logging
from typing import Any

from agents.base import BaseAgent
from agents.state import ResearchState
from config import Settings, load_settings
from tools.llm_client import LLMClient

logger = logging.getLogger(__name__)

_REVIEW_SYSTEM_PROMPT = """You are a senior editor reviewing a research report.

Review the report for:
1. **Accuracy** — Are all claims supported by the cited sources?
2. **Completeness** — Are there gaps in the analysis?
3. **Clarity** — Is the writing clear and concise?
4. **Structure** — Does the report follow a logical flow?
5. **Grammar & style** — Are there any language issues?

Be constructive. Provide specific feedback and suggest concrete improvements.
Then produce a polished final version of the report that incorporates your
improvements.

Respond with a SINGLE valid JSON object — no markdown, no code fences.

Schema:
{
  "issues": [
    {"severity": "high|medium|low", "description": "...", "suggestion": "..."}
  ],
  "quality_score": 0.85,
  "summary": "<brief summary of review>",
  "final_report": "<the polished markdown report with all improvements applied>"
}"""


class ReviewerAgent(BaseAgent):
    """Review and refine the Markdown report.

    Uses the LLM to evaluate quality, identify issues, and produce an
    improved version.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(name="ReviewerAgent")
        self.settings: Settings = settings or load_settings()
        self.llm: LLMClient = LLMClient(settings=self.settings.llm)

    def run(self, state: ResearchState) -> ResearchState:
        """Review the report in ``state.markdown_report``.

        Args:
            state: Pipeline state with ``markdown_report``.

        Returns:
            Updated state with ``reviewed_report`` populated.
        """
        if not state.markdown_report:
            state.errors["ReviewerAgent"] = "No Markdown report to review."
            return state

        logger.info("[%s] reviewing report (%d chars)...",
                    self.name, len(state.markdown_report))

        messages = [
            {"role": "system", "content": _REVIEW_SYSTEM_PROMPT},
            {"role": "user", "content": f"Report to review:\n\n{state.markdown_report}"},
        ]

        try:
            result: dict[str, Any] = self.llm.chat_json(messages, max_tokens=4000)
        except Exception as exc:
            state.errors["ReviewerAgent"] = f"Review LLM call failed: {exc}"
            logger.error("[%s] %s", self.name, exc)
            # Graceful degradation: pass through the original report.
            state.reviewed_report = state.markdown_report
            return state

        score = result.get("quality_score", 0.0)
        issues = result.get("issues", [])
        logger.info(
            "[%s] review complete — quality: %.2f, issues: %d",
            self.name, score, len(issues),
        )

        state.reviewed_report = result.get("final_report") or state.markdown_report
        return state
