"""Document-upload security audit tests.

Documents the upload validation pipeline in ``DocumentService.process_upload``:

1. extension extraction (``Path(filename).suffix.lower()``),
2. strict extension allowlist (``SUPPORTED_EXTENSIONS`` = ``.pdf``/``.docx``)
   that rejects everything else with 400 BEFORE magic bytes are consulted,
3. magic-byte content validation for the two supported binary formats.

The magic-byte ``if magic is None: return True`` branch in
``_validate_magic_bytes`` is unreachable from the upload pipeline: any
extension that reaches the call has already passed the allowlist and is
guaranteed to be present in ``MAGIC_BYTES``. These tests pin down that
behavior and prove unknown/executable/double extensions, and content that
does not match the claimed extension, are all rejected.
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient

DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


@pytest.mark.asyncio
async def test_valid_pdf_uppercase_extension_accepted(
    authenticated_client: AsyncClient, sample_pdf_bytes: bytes
) -> None:
    """Extensions are normalized to lower case before the allowlist check."""
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("TEST.PDF", sample_pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 201
    assert response.json()["file_type"] == "pdf"


@pytest.mark.asyncio
async def test_valid_docx_accepted(
    authenticated_client: AsyncClient, sample_docx_bytes: bytes
) -> None:
    """Valid DOCX content with the supported extension is accepted."""
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("ok.docx", sample_docx_bytes, DOCX_MIME)},
    )
    assert response.status_code == 201
    assert response.json()["file_type"] == "docx"


@pytest.mark.asyncio
async def test_unknown_extension_rejected(
    authenticated_client: AsyncClient,
) -> None:
    """An unknown extension is rejected by the allowlist, never by magic bytes."""
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert response.status_code == 400
    assert "UNSUPPORTED_FILE_TYPE" in response.json().get("code", "")


@pytest.mark.asyncio
async def test_executable_extension_rejected(
    authenticated_client: AsyncClient,
) -> None:
    """Executable file types are not in the allowlist and are rejected."""
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("payload.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "UNSUPPORTED_FILE_TYPE" in response.json().get("code", "")


@pytest.mark.asyncio
async def test_double_extension_rejected(
    authenticated_client: AsyncClient,
) -> None:
    """file.pdf.exe parses to .exe, which fails the allowlist."""
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("evil.pdf.exe", b"%PDF fake", "application/pdf")},
    )
    assert response.status_code == 400
    assert "UNSUPPORTED_FILE_TYPE" in response.json().get("code", "")


@pytest.mark.asyncio
async def test_no_extension_rejected(authenticated_client: AsyncClient) -> None:
    """Files with no extension fail the allowlist."""
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("README", b"hello", "text/plain")},
    )
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_dotfile_rejected(authenticated_client: AsyncClient) -> None:
    """Leading-dot names have no extension and fail the allowlist."""
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": (".hidden", b"hello", "text/plain")},
    )
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_mime_spoofing_with_valid_content_accepted(
    authenticated_client: AsyncClient, sample_pdf_bytes: bytes
) -> None:
    """Client-provided content_type is attacker-controlled and is NOT trusted.

    Validation relies on the extension allowlist plus magic bytes; a lying
    content_type with valid content still passes because the actual bytes
    match the .pdf magic.
    """
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("mime.pdf", sample_pdf_bytes, "text/plain")},
    )
    assert response.status_code == 201


@pytest.mark.asyncio
async def test_pdf_magic_byte_spoofing_rejected(
    authenticated_client: AsyncClient,
) -> None:
    """Content that does not match .pdf magic bytes is rejected."""
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("fake.pdf", b"not a real PDF file content", "application/pdf")},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_docx_magic_byte_spoofing_rejected(
    authenticated_client: AsyncClient,
) -> None:
    """Content that does not match .docx (zip) magic bytes is rejected."""
    response = await authenticated_client.post(
        "/api/documents/upload",
        files={"file": ("fake.docx", b"not a zip at all", DOCX_MIME)},
    )
    assert response.status_code == 422