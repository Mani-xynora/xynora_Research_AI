"""Regression tests for the LLM model-name configuration audit.

The application is Gemini-only (``google-genai`` SDK). The single canonical
intended model is ``gemini-3.5-flash-lite``, defined in three consistent
places: the ``LLMSettings`` dataclass default, ``config/settings.yaml``, and
the YAML-loader fallback. These tests pin the precedence so a stale value
(historically ``gpt-4o-mini`` or ``gemini-2.0-flash-lite``) can never be sent
to the Gemini provider.

No external API calls are made; the Gemini SDK is mocked.
"""

from __future__ import annotations

import pathlib
import tempfile

import pytest

from config import LLMSettings, load_settings
from tools import llm_client as llm_client_module
from tools.llm_client import LLMClient

CANONICAL_MODEL = "gemini-3.5-flash-lite"
REPO_YAML = pathlib.Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


def test_shipped_settings_yaml_uses_canonical_model() -> None:
    text = REPO_YAML.read_text(encoding="utf-8")
    assert f'model: "{CANONICAL_MODEL}"' in text
    assert "gpt-4o-mini" not in text


def test_effective_runtime_model_is_canonical() -> None:
    settings = load_settings()
    assert settings.llm.model == CANONICAL_MODEL


def test_yaml_overrides_dataclass_default_deterministically(tmp_path) -> None:
    cfg = tmp_path / "settings.yaml"
    cfg.write_text('llm:\n  model: "gemini-3.5-flash-lite"\n  max_tokens: 4096\n', encoding="utf-8")
    settings = load_settings(path=cfg)
    assert settings.llm.model == CANONICAL_MODEL
    assert settings.llm.max_tokens == 4096


def test_missing_model_key_falls_back_to_canonical_not_openai(tmp_path) -> None:
    """The YAML-loader fallback must never select an OpenAI model name for the
    Gemini provider."""
    cfg = tmp_path / "settings.yaml"
    cfg.write_text("llm:\n  temperature: 0.1\n", encoding="utf-8")
    settings = load_settings(path=cfg)
    assert settings.llm.model == CANONICAL_MODEL


def test_dataclass_default_is_canonical() -> None:
    assert LLMSettings().model == CANONICAL_MODEL


def test_client_sends_settings_model_to_gemini_sdk(monkeypatch) -> None:
    captured: dict = {}

    class _FakeModels:
        def generate_content(self, *, model, contents, config=None):
            captured["model"] = model
            return type("R", (), {"text": "ok"})()

    class _FakeClient:
        def __init__(self, api_key=None) -> None:
            self.models = _FakeModels()

    monkeypatch.setattr(llm_client_module.genai, "Client", _FakeClient)

    client = LLMClient(settings=LLMSettings(api_key="k", model=CANONICAL_MODEL))
    client.chat([{"role": "user", "content": "hi"}])
    assert captured["model"] == CANONICAL_MODEL