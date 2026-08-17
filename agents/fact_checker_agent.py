"""FactCheckerAgent — verifies extracted facts against source content.

Single responsibility: take the structured analysis and sources, run an LLM
fact-check pass, and return verified analysis with confidence annotations.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from agents.base import BaseAgent
from agents.state import ResearchState
from config import Settings, load_settings
from tools.llm_client import LLMClient

logger = logging.getLogger(__name__)

_FACT_CHECK_SYSTEM_PROMPT = """You are a meticulous fact-checker. Your job is to verify every claim in the provided analysis against the original source text.

For each finding/statistic:
1. Check if the claim is directly supported by the source content.
2. Flag any unsupported, exaggerated, or misattributed claims.
3. Provide a confidence score (0.0–1.0) for each item.
4. If possible, suggest corrections.

Respond with a SINGLE valid JSON object — no markdown, no code fences.

Schema:
{
  "verified_findings": [
    {
      "fact": "<original fact text>",
      "supported": true,
      "confidence": 0.95,
      "correction": "<null or correction if wrong>"
    }
  ],
  "verified_statistics": [
    {
      "metric": "<metric name>",
      "value": "<original value>",
      "supported": true,
      "confidence": 0.95,
      "correction": "<null or correction>"
    }
  ],
  "overall_confidence": 0.9,
  "issues_found": 0,
  "warnings": ["<any general warnings about source reliability>"]
}"""


class FactCheckerAgent(BaseAgent):
    """Verify extracted facts and statistics against the original sources.

    Uses the LLM to cross-reference each claim with source text and produce
    confidence scores.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(name="FactCheckerAgent")
        self.settings: Settings = settings or load_settings()
        self.llm: LLMClient = LLMClient(settings=self.settings.llm)

    def run(self, state: ResearchState) -> ResearchState:
        """Run fact-checking on the analysis in ``state``.

        Args:
            state: Pipeline state containing ``unique_sources`` and ``analysis``.

        Returns:
            Updated state with ``verified_analysis`` populated.
        """
        if not state.analysis or state.unique_sources is None:
            state.errors["FactCheckerAgent"] = "No analysis or sources to verify."
            return state

        logger.info("[%s] starting fact-check...", self.name)

        sources_text = "\n".join(
            f"[{i}] {s.title}\nURL: {s.url}\nContent: {s.content[:2000]}"
            for i, s in enumerate(state.unique_sources, start=1)
        )
        if any(len(s.content) > 2000 for s in state.unique_sources):
            logger.warning(
                "[%s] Some source contents exceed 2000 chars and were truncated for fact-checking",
                self.name,
            )

        user_message = (
            f"Analysis to verify:\n{json.dumps(state.analysis, indent=2, ensure_ascii=False)}\n\n"
            f"Original sources:\n{sources_text}"
        )

        messages = [
            {"role": "system", "content": _FACT_CHECK_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

        try:
            result: dict[str, Any] = self.llm.chat_json(messages)
        except Exception as exc:
            state.errors["FactCheckerAgent"] = f"Fact-check LLM call failed: {exc}"
            logger.error("[%s] %s", self.name, exc)
            # Graceful degradation: pass through with warning.
            state.verified_analysis = {
                **state.analysis,
                "_fact_check_warning": str(exc),
            }
            return state

        issues = result.get("issues_found", 0)
        confidence = result.get("overall_confidence", 0.0)
        logger.info("[%s] done — issues: %d, confidence: %.2f", self.name, issues, confidence)

        state.verified_analysis = {
            **state.analysis,
            "_fact_check": {
                "verified_findings": result.get("verified_findings", []),
                "verified_statistics": result.get("verified_statistics", []),
                "overall_confidence": confidence,
                "issues_found": issues,
                "warnings": result.get("warnings", []),
            },
        }
        return state
