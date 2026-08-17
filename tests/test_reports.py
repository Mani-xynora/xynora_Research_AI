from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_generate_report_validation(authenticated_client: AsyncClient) -> None:
    """
    Test report generation with empty query.
    Uses authenticated_client fixture to verify that validation happens
    AFTER authentication is mocked.
    """
    response = await authenticated_client.post(
        "/api/reports/generate",
        json={"query": ""},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_list_reports_empty(authenticated_client: AsyncClient) -> None:
    """
    Test listing reports with no reports.

    The endpoint requires authentication, so the authenticated client is
    used to exercise the endpoint's own empty-state behavior.
    """
    response = await authenticated_client.get("/api/reports")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 0
    assert "pagination" in data
    assert data["pagination"]["total"] >= 0


@pytest.mark.asyncio
async def test_get_report_not_found(authenticated_client: AsyncClient) -> None:
    """
    Test retrieving non-existent report.

    The endpoint requires authentication, so the authenticated client is
    used to exercise the endpoint's own 404 behavior.
    """
    response = await authenticated_client.get("/api/reports/99999")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_export_pdf_not_found(authenticated_client: AsyncClient) -> None:
    """
    Test exporting non-existent report as PDF.

    The endpoint requires authentication, so the authenticated client is
    used to exercise the endpoint's own 404 behavior.
    """
    response = await authenticated_client.get("/api/reports/99999/export/pdf")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_export_markdown_not_found(authenticated_client: AsyncClient) -> None:
    """
    Test exporting non-existent report as Markdown.

    The endpoint requires authentication, so the authenticated client is
    used to exercise the endpoint's own 404 behavior.
    """
    response = await authenticated_client.get("/api/reports/99999/export/markdown")
    assert response.status_code == 404
