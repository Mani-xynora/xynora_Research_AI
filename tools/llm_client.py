"""Gemini-powered LLM client with sync and async support.

A thin wrapper around the ``google-genai`` Python SDK that provides the
same ``LLMClient`` interface as before, so no other file needs to change.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from config import LLMSettings


class LLMQuotaExceededError(Exception):
    """Raised when the Gemini API quota is exhausted (HTTP 429)."""


class LLMCallError(Exception):
    """Raised for non-quota Gemini API failures (e.g. 400, 403, 500)."""

logger = logging.getLogger(__name__)


def _parse_retry_delay(error_text: str) -> float:
    """Extract retry_delay seconds from a ``ResourceExhausted`` error message."""
    m = re.search(r"retry in ([\d.]+)s", error_text)
    if m:
        return float(m.group(1)) + 2
    return 15.0


class LLMClient:
    """Gemini-powered chat-completion client with sync and async support.

    Example:
        >>> client = LLMClient()
        >>> text = client.chat([{"role": "user", "content": "Hello"}])
        >>> data = await client.chat_json_async([{"role": "user", "content": "..."}])
    """

    def __init__(self, settings: LLMSettings | None = None) -> None:
        """Configure the Gemini client.

        Args:
            settings: Optional pre-loaded LLM settings.  Reads
                      ``GEMINI_API_KEY`` from the environment by default.

        Raises:
            ValueError: If no API key is configured.
        """
        self.settings: LLMSettings = settings or LLMSettings()

        if not self.settings.api_key:
            raise ValueError(
                "No LLM API key found. Set GEMINI_API_KEY "
                "in your .env file or as an environment variable."
            )

        self._client = genai.Client(api_key=self.settings.api_key)

        logger.info("LLMClient initialised (model=%s).", self.settings.model)

    # ── Internal helpers ───────────────────────────────────────────────

    def _generation_config(self) -> genai_types.GenerateContentConfig:
        return genai_types.GenerateContentConfig(
            temperature=self.settings.temperature,
            max_output_tokens=self.settings.max_tokens,
        )

    def _call_gemini(self, prompt: str) -> str:
        """Sync Gemini call with error handling and automatic retry on quota."""
        import time as _time

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self._client.models.generate_content(
                    model=self.settings.model,
                    contents=prompt,
                    config=self._generation_config(),
                )
                return response.text
            except genai_errors.APIError as exc:
                if exc.code != 429:
                    logger.exception("Gemini API call failed")
                    raise LLMCallError(f"Gemini API call failed: {exc}") from exc
                if attempt == max_retries - 1:
                    logger.error(
                        "Gemini API quota still exhausted after %d retries", max_retries
                    )
                    raise LLMQuotaExceededError(
                        "Gemini API quota exceeded. Please wait a moment and try again."
                    ) from exc
                delay = _parse_retry_delay(str(exc))
                logger.warning(
                    "Gemini quota exceeded, retrying in %.1fs (attempt %d/%d)",
                    delay, attempt + 1, max_retries,
                )
                _time.sleep(delay)
            except Exception as exc:
                logger.exception("Gemini API call failed unexpectedly")
                raise RuntimeError(f"Gemini API call failed: {exc}") from exc

    async def _call_gemini_async(self, prompt: str) -> str:
        """Async Gemini call using the native async API."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await self._client.aio.models.generate_content(
                    model=self.settings.model,
                    contents=prompt,
                    config=self._generation_config(),
                )
                return response.text
            except genai_errors.APIError as exc:
                if exc.code != 429:
                    logger.exception("Gemini API call failed")
                    raise LLMCallError(f"Gemini API call failed: {exc}") from exc
                if attempt == max_retries - 1:
                    logger.error(
                        "Gemini API quota still exhausted after %d retries", max_retries
                    )
                    raise LLMQuotaExceededError(
                        "Gemini API quota exceeded. Please wait a moment and try again."
                    ) from exc
                delay = _parse_retry_delay(str(exc))
                logger.warning(
                    "Gemini quota exceeded, retrying in %.1fs (attempt %d/%d)",
                    delay, attempt + 1, max_retries,
                )
                await asyncio.sleep(delay)
            except Exception as exc:
                logger.exception("Gemini API call failed unexpectedly")
                raise RuntimeError(f"Gemini API call failed: {exc}") from exc

    # ── Public API ─────────────────────────────────────────────────────

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat request and return the text response (sync).

        Args:
            messages:    A list of chat message dicts.
            temperature: Override the configured temperature.
            max_tokens:  Override the configured max tokens.

        Returns:
            The model's reply as a string.
        """
        logger.debug("LLM chat request (%d messages).", len(messages))
        prompt = _messages_to_text(messages)
        return self._call_gemini(prompt)

    async def chat_async(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat request and return the text response (async).

        Args:
            messages:    A list of chat message dicts.
            temperature: Override the configured temperature.
            max_tokens:  Override the configured max tokens.

        Returns:
            The model's reply as a string.
        """
        logger.debug("LLM async chat request (%d messages).", len(messages))
        prompt = _messages_to_text(messages)
        return await self._call_gemini_async(prompt)

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Send a chat request expecting a JSON object (sync).

        Because Gemini does not have a native JSON mode, the model is
        instructed via the prompt to respond with valid JSON only.

        Args:
            messages:    A list of chat message dicts.
            temperature: Override the configured temperature.
            max_tokens:  Override the configured max tokens.

        Returns:
            The parsed JSON object as a dict.

        Raises:
            ValueError: If the response cannot be parsed as JSON.
        """
        logger.debug("LLM chat_json request (%d messages).", len(messages))
        prompt = _messages_to_text(messages)
        json_prompt = f"{prompt}\n\nRespond ONLY with valid JSON. No markdown, no explanation."
        raw = self._call_gemini(json_prompt)
        return self._parse_json(raw)

    async def chat_json_async(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Send a chat request expecting a JSON object (async).

        Args:
            messages:    A list of chat message dicts.
            temperature: Override the configured temperature.
            max_tokens:  Override the configured max tokens.

        Returns:
            The parsed JSON object as a dict.

        Raises:
            ValueError: If the response cannot be parsed as JSON.
        """
        logger.debug("LLM async chat_json request (%d messages).", len(messages))
        prompt = _messages_to_text(messages)
        json_prompt = f"{prompt}\n\nRespond ONLY with valid JSON. No markdown, no explanation."
        raw = await self._call_gemini_async(json_prompt)
        return self._parse_json(raw)

    # ── JSON parsing ───────────────────────────────────────────────────

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        """Parse JSON from an LLM response, with fallback extraction."""
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        logger.warning("LLM response was not valid JSON; attempting extraction.")

        for marker in ("```json", "```"):
            start = raw.find(marker)
            if start != -1:
                start = raw.index("\n", start) + 1
                end = raw.rfind("```")
                if end > start:
                    candidate = raw[start:end].strip()
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        raw = candidate
                        break

        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = raw[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                fixed = re.sub(r",\s*([\]}])", r"\1", candidate)
                try:
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    pass

        raise ValueError(f"Could not parse LLM response as JSON: {raw!r}")


def _messages_to_text(messages: list[dict[str, str]]) -> str:
    """Convert a chat message list to a single text prompt.

    System messages are prefixed, user messages concatenated.
    """
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            parts.append(f"Instructions:\n{content}")
        elif role == "user":
            parts.append(content)
    return "\n\n".join(parts)
