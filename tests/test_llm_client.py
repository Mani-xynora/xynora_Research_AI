"""Regression tests for the migration off the legacy Gemini SDK.

The LLM abstraction now targets the supported ``google-genai`` package.
All Gemini interactions are mocked; no paid API calls are made.
"""

from __future__ import annotations

import pathlib
import re
import types as pytypes

import pytest

from config import LLMSettings
from google.genai import errors as genai_errors
from tools import llm_client as llm_client_module
from tools.llm_client import LLMClient, LLMCallError, LLMQuotaExceededError


# ── Helpers ────────────────────────────────────────────────────────────────

def _settings(**kwargs) -> LLMSettings:
    defaults = dict(
        api_key="test-api-key",
        model="gemini-test-model",
        temperature=0.7,
        max_tokens=321,
    )
    defaults.update(kwargs)
    return LLMSettings(**defaults)


class _SyncFakeModels:
    def __init__(self, response=None, error=None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return self.response


class _AsyncFakeModels:
    def __init__(self, response=None, error=None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    async def generate_content(self, *, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return self.response


class _FakeClient:
    def __init__(self, sync_models=None, async_models=None) -> None:
        self.models = sync_models or _SyncFakeModels()
        self.aio = pytypes.SimpleNamespace(models=async_models or _AsyncFakeModels())


# ── Client initialisation ──────────────────────────────────────────────────

def test_client_initializes_from_configured_env_key(monkeypatch) -> None:
    captured: dict = {}

    class _Recorder:
        def __init__(self, api_key=None) -> None:
            captured["api_key"] = api_key

    monkeypatch.setenv("GEMINI_API_KEY", "env-key-123")
    monkeypatch.setattr(llm_client_module.genai, "Client", _Recorder)

    LLMClient()

    assert captured["api_key"] == "env-key-123"


def test_missing_api_key_raises_configuration_error(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        LLMClient()


def test_explicit_key_is_forwarded_to_sdk(monkeypatch) -> None:
    captured: dict = {}

    class _Recorder:
        def __init__(self, api_key=None) -> None:
            captured["api_key"] = api_key

    monkeypatch.setattr(llm_client_module.genai, "Client", _Recorder)

    LLMClient(settings=_settings(api_key="explicit-key"))

    assert captured["api_key"] == "explicit-key"


# ── Sync generation ────────────────────────────────────────────────────────

def test_sync_chat_preserves_model_contents_and_config() -> None:
    settings = _settings()
    client = LLMClient(settings=settings)
    models = _SyncFakeModels(response=pytypes.SimpleNamespace(text="hello"))
    client._client = _FakeClient(sync_models=models)

    result = client.chat([{"role": "user", "content": "Hi"}])

    assert result == "hello"
    call = models.calls[0]
    assert call["model"] == "gemini-test-model"
    assert call["contents"] == "Hi"
    assert call["config"].temperature == 0.7
    assert call["config"].max_output_tokens == 321


def test_sync_chat_preserves_model_config_overrides_contract() -> None:
    """The public temperature/max_tokens overrides remain part of the contract.

    Behaviour matches the previous SDK version: overrides are accepted but the
    configured generation config is what the provider actually receives.
    """
    settings = _settings()
    client = LLMClient(settings=settings)
    models = _SyncFakeModels(response=pytypes.SimpleNamespace(text="hello"))
    client._client = _FakeClient(sync_models=models)

    client.chat([{"role": "user", "content": "Hi"}], temperature=0.1, max_tokens=99)

    call = models.calls[0]
    assert call["config"].temperature == 0.7
    assert call["config"].max_output_tokens == 321


def test_chat_json_appends_json_instruction_and_parses() -> None:
    settings = _settings()
    client = LLMClient(settings=settings)
    models = _SyncFakeModels(response=pytypes.SimpleNamespace(text='{"ok": true}'))
    client._client = _FakeClient(sync_models=models)

    result = client.chat_json([{"role": "user", "content": "return json"}])

    assert result == {"ok": True}
    assert "Respond ONLY with valid JSON" in models.calls[0]["contents"]


# ── Async generation ───────────────────────────────────────────────────────

async def test_async_chat_uses_native_async_interface() -> None:
    settings = _settings()
    client = LLMClient(settings=settings)
    models = _AsyncFakeModels(response=pytypes.SimpleNamespace(text="hello"))
    client._client = _FakeClient(async_models=models)

    result = await client.chat_async([{"role": "user", "content": "Hi"}])

    assert result == "hello"
    assert models.calls[0]["model"] == "gemini-test-model"
    assert models.calls[0]["contents"] == "Hi"
    assert models.calls[0]["config"].max_output_tokens == 321


async def test_async_chat_json_appends_json_instruction() -> None:
    settings = _settings()
    client = LLMClient(settings=settings)
    models = _AsyncFakeModels(response=pytypes.SimpleNamespace(text='{"ok": true}'))
    client._client = _FakeClient(async_models=models)

    result = await client.chat_json_async([{"role": "user", "content": "return json"}])

    assert result == {"ok": True}
    assert "Respond ONLY with valid JSON" in models.calls[0]["contents"]


# ── Error mapping ──────────────────────────────────────────────────────────

def test_quota_error_429_maps_to_quota_exceeded(monkeypatch) -> None:
    monkeypatch.setattr(llm_client_module, "_parse_retry_delay", lambda *a: 0.0)
    client = LLMClient(settings=_settings())
    err = genai_errors.ClientError(429, {"message": "quota exceeded, retry in 3s"})
    models = _SyncFakeModels(error=err)
    client._client = _FakeClient(sync_models=models)

    with pytest.raises(LLMQuotaExceededError):
        client.chat([{"role": "user", "content": "Hi"}])
    assert len(models.calls) == 3


async def test_quota_error_429_maps_to_quota_exceeded_async(monkeypatch) -> None:
    monkeypatch.setattr(llm_client_module, "_parse_retry_delay", lambda *a: 0.0)
    client = LLMClient(settings=_settings())
    err = genai_errors.ClientError(429, {"message": "quota exceeded"})
    models = _AsyncFakeModels(error=err)
    client._client = _FakeClient(async_models=models)

    with pytest.raises(LLMQuotaExceededError):
        await client.chat_async([{"role": "user", "content": "Hi"}])
    assert len(models.calls) == 3


def test_api_error_400_maps_to_llm_call_error() -> None:
    client = LLMClient(settings=_settings())
    err = genai_errors.ClientError(400, {"message": "bad request"})
    models = _SyncFakeModels(error=err)
    client._client = _FakeClient(sync_models=models)

    with pytest.raises(LLMCallError):
        client.chat([{"role": "user", "content": "Hi"}])


async def test_api_error_500_maps_to_llm_call_error_async() -> None:
    client = LLMClient(settings=_settings())
    err = genai_errors.ServerError(500, {"message": "server error"})
    models = _AsyncFakeModels(error=err)
    client._client = _FakeClient(async_models=models)

    with pytest.raises(LLMCallError):
        await client.chat_async([{"role": "user", "content": "Hi"}])


def test_unexpected_error_maps_to_runtime_error() -> None:
    client = LLMClient(settings=_settings())
    models = _SyncFakeModels(error=RuntimeError("boom"))
    client._client = _FakeClient(sync_models=models)

    with pytest.raises(RuntimeError, match="Gemini API call failed"):
        client.chat([{"role": "user", "content": "Hi"}])


# ── No deprecated package usage ────────────────────────────────────────────

def test_llm_client_module_uses_google_genai_only() -> None:
    source = pathlib.Path(llm_client_module.__file__).read_text(encoding="utf-8")
    assert "from google import genai" in source
    assert "generativeai" not in source


def test_no_project_code_imports_deprecated_package() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    scan_dirs = ["app", "agents", "tools", "tests", "config"]
    deprecated_import = re.compile(r"\b(?:from\s+google\.generativeai|import\s+google\.generativeai)\b")
    for dir_name in scan_dirs:
        for path in (root / dir_name).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            assert not deprecated_import.search(text), f"deprecated import in {path}"