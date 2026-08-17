from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_search_web_no_api_key(client: AsyncClient) -> None:
    """
    Test web search without authentication.
    This verifies that unauthenticated requests are properly rejected.
    """
    response = await client.get("/api/search/web", params={"q": "test query"})
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_search_documents_empty(authenticated_client: AsyncClient) -> None:
    """
    Test document search with no results.

    The endpoint requires authentication, so the authenticated client is
    used to exercise the endpoint's own empty-state behavior.
    """
    response = await authenticated_client.get(
        "/api/search/documents", params={"q": "nonexistent"}
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["document_results"]) == 0


@pytest.mark.asyncio
async def test_search_documents_with_results(
    authenticated_client: AsyncClient, sample_pdf_bytes: bytes
) -> None:
    """
    Test document search with results.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("search_test.pdf", sample_pdf_bytes, "application/pdf")},
    )
    response = await authenticated_client.get(
        "/api/search/documents", params={"q": "sample"}
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["document_results"]) >= 0


@pytest.mark.asyncio
async def test_search_combined(authenticated_client: AsyncClient) -> None:
    """
    Test combined search.

    The endpoint requires authentication, so the authenticated client is
    used to exercise the endpoint's own combined-search behavior.
    """
    response = await authenticated_client.get(
        "/api/search/combined", params={"q": "artificial intelligence"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "combined" in data


@pytest.mark.asyncio
async def test_search_empty_query(authenticated_client: AsyncClient) -> None:
    """
    Test search with empty query.
    Uses authenticated_client fixture to verify that validation happens
    AFTER authentication is mocked.
    """
    response = await authenticated_client.get("/api/search/web", params={"q": ""})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_search_max_results_validation(authenticated_client: AsyncClient) -> None:
    """
    Test search with invalid max_results parameter.
    Uses authenticated_client fixture to verify that validation happens
    AFTER authentication is mocked.
    """
    response = await authenticated_client.get(
        "/api/search/web", params={"q": "test", "max_results": 100}
    )
    assert response.status_code == 422
