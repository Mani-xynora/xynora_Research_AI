"""Regression tests for bugs fixed during the project-wide review."""

from __future__ import annotations

import pytest

from config import LLMSettings, Settings
from agents.manager_agent import ManagerAgent
from agents.state import ResearchState


# ── 1. ManagerAgent.summarize must not crash when fact-check data is missing ──

def test_summarize_graceful_when_confidence_missing() -> None:
    settings = Settings(
        tavily_api_key="dummy-key",
        password_reset_secret="test",
        llm=LLMSettings(api_key="dummy-key"),
    )
    manager = ManagerAgent(settings=settings)
    state = ResearchState(
        query="test query",
        verified_analysis={"_fact_check_warning": "LLM failed during fact-check"},
    )
    summary = manager.summarize(state)
    assert "Fact-check" in summary
    assert "?" in summary


def test_summarize_graceful_with_non_numeric_confidence() -> None:
    settings = Settings(
        tavily_api_key="dummy-key",
        password_reset_secret="test",
        llm=LLMSettings(api_key="dummy-key"),
    )
    manager = ManagerAgent(settings=settings)
    state = ResearchState(
        query="test query",
        verified_analysis={"_fact_check": {"overall_confidence": "unknown"}},
    )
    summary = manager.summarize(state)
    assert "confidence ?" in summary


def test_summarize_formats_numeric_confidence() -> None:
    settings = Settings(
        tavily_api_key="dummy-key",
        password_reset_secret="test",
        llm=LLMSettings(api_key="dummy-key"),
    )
    manager = ManagerAgent(settings=settings)
    state = ResearchState(
        query="test query",
        verified_analysis={"_fact_check": {"overall_confidence": 0.75}},
    )
    summary = manager.summarize(state)
    assert "confidence 75%" in summary


# ── 2. Deep search requires an LLM key; must not fall back to stub answers ──

async def test_deep_search_rejects_missing_llm_key(authenticated_client, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    resp = await authenticated_client.get("/api/search/deep", params={"q": "test"})
    assert resp.status_code == 400


async def test_deep_search_rejects_empty_query(authenticated_client) -> None:
    resp = await authenticated_client.get("/api/search/deep", params={"q": ""})
    assert resp.status_code == 422


# ── 3. SearchService must not hard-fail when TAVILY_API_KEY is missing ──

async def test_document_search_without_tavily_key(db_session) -> None:
    from app.models.db_models import UploadedDocument
    from app.services.search_service import SearchService

    settings = Settings(tavily_api_key="", password_reset_secret="test")
    service = SearchService(settings=settings)

    doc = UploadedDocument(
        filename="notes.pdf",
        original_name="notes.pdf",
        file_type="pdf",
        extracted_text="quarterly earnings report for 2026 with strong growth",
        word_count=10,
    )
    db_session.add(doc)
    await db_session.commit()

    results = await service.search_documents("earnings", db_session)
    assert len(results) == 1
    assert results[0].original_name == "notes.pdf"
    assert results[0].score == 1.0


async def test_web_search_without_tavily_key_returns_empty() -> None:
    from app.services.search_service import SearchService

    settings = Settings(tavily_api_key="", password_reset_secret="test")
    service = SearchService(settings=settings)
    response = await service.search_web_async("anything")
    assert response.results == []


async def test_combined_search_without_tavily_key_still_returns_documents(db_session) -> None:
    from app.models.db_models import UploadedDocument
    from app.services.search_service import SearchService

    settings = Settings(tavily_api_key="", password_reset_secret="test")
    service = SearchService(settings=settings)

    doc = UploadedDocument(
        filename="memo.docx",
        original_name="memo.docx",
        file_type="docx",
        extracted_text="the new policy covers remote work from home",
        word_count=8,
    )
    db_session.add(doc)
    await db_session.commit()

    response = await service.search_combined("policy", db_session)
    assert response.web_results == []
    assert len(response.document_results) == 1
    assert any(s.source_type == "document" for s in response.combined)


# ── 4. /output must not be publicly mounted ──

async def test_output_directory_not_publicly_served(client) -> None:
    resp = await client.get("/output/nonexistent.pdf")
    assert resp.status_code == 404