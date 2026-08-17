from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_upload_pdf(authenticated_client: AsyncClient, sample_pdf_bytes: bytes) -> None:
    """
    Test uploading a PDF file.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["original_name"] == "test.pdf"
    assert data["file_type"] == "pdf"
    assert data["id"] > 0


@pytest.mark.asyncio
async def test_upload_docx(authenticated_client: AsyncClient, sample_docx_bytes: bytes) -> None:
    """
    Test uploading a DOCX file.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={
            "file": ("report.docx", sample_docx_bytes,
                      "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        },
    )
    assert response.status_code == 201
    data = response.json()
    assert data["original_name"] == "report.docx"
    assert data["file_type"] == "docx"


@pytest.mark.asyncio
async def test_upload_unsupported_type(authenticated_client: AsyncClient) -> None:
    """
    Test uploading unsupported file type.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("test.txt", b"hello world", "text/plain")},
    )
    assert response.status_code == 400
    data = response.json()
    assert "UNSUPPORTED_FILE_TYPE" in data.get("code", "")


@pytest.mark.asyncio
async def test_list_documents(authenticated_client: AsyncClient, sample_pdf_bytes: bytes) -> None:
    """
    Test listing all documents.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("doc1.pdf", sample_pdf_bytes, "application/pdf")},
    )
    response = await authenticated_client.get("/api/documents")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1
    assert len(data["documents"]) >= 1


@pytest.mark.asyncio
async def test_get_document(authenticated_client: AsyncClient, sample_pdf_bytes: bytes) -> None:
    """
    Test retrieving a specific document.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    upload_resp = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("get_test.pdf", sample_pdf_bytes, "application/pdf")},
    )
    doc_id = upload_resp.json()["id"]

    response = await authenticated_client.get(f"/api/documents/{doc_id}")
    assert response.status_code == 200
    assert response.json()["id"] == doc_id


@pytest.mark.asyncio
async def test_get_document_not_found(authenticated_client: AsyncClient) -> None:
    """
    Test retrieving non-existent document.

    The endpoint requires authentication, so the authenticated client is
    used to exercise the endpoint's own 404 behavior.
    """
    response = await authenticated_client.get("/api/documents/99999")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_delete_document(authenticated_client: AsyncClient, sample_pdf_bytes: bytes) -> None:
    """
    Test deleting a document.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    upload_resp = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("del_test.pdf", sample_pdf_bytes, "application/pdf")},
    )
    doc_id = upload_resp.json()["id"]

    response = await authenticated_client.delete(f"/api/documents/{doc_id}")
    assert response.status_code == 204

    get_resp = await authenticated_client.get(f"/api/documents/{doc_id}")
    assert get_resp.status_code == 404


@pytest.mark.asyncio
async def test_magic_bytes_validation(authenticated_client: AsyncClient) -> None:
    """
    Test magic bytes validation.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    bad_pdf = b"not a real PDF file content"
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("fake.pdf", bad_pdf, "application/pdf")},
    )
    assert response.status_code == 422
    data = response.json()
    assert "magic" not in data.get("detail", "").lower()
