from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import APP_SETTINGS
from app.exceptions import FileTypeError, ValidationError
from app.models.db_models import UploadedDocument

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
}

MAGIC_BYTES: dict[str, bytes] = {
    ".pdf": b"%PDF",
    ".docx": b"PK\x03\x04",
}

MAX_FILE_SIZE = APP_SETTINGS.max_upload_size_mb * 1024 * 1024


class DocumentService:
    def __init__(self) -> None:
        self._upload_dir: Path = APP_SETTINGS.upload_dir
        self._upload_dir.mkdir(parents=True, exist_ok=True)

    async def process_upload(
        self, file: BinaryIO, filename: str, db: AsyncSession
    ) -> UploadedDocument:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise FileTypeError(list(SUPPORTED_EXTENSIONS.keys()))

        file_type = SUPPORTED_EXTENSIONS[ext]
        raw_data = file.read()

        if len(raw_data) > MAX_FILE_SIZE:
            raise ValidationError(f"File exceeds {APP_SETTINGS.max_upload_size_mb}MB limit")

        if not self._validate_magic_bytes(raw_data, ext):
            raise ValidationError(f"File content does not match expected type ({ext})")

        safe_name = self._safe_filename(filename)
        file_path = self._upload_dir / safe_name
        file_path.write_bytes(raw_data)

        file_size = file_path.stat().st_size
        extracted = self._extract_text(raw_data, file_type)
        word_count = len(extracted.split())

        doc = UploadedDocument(
            filename=safe_name,
            original_name=filename,
            file_type=file_type,
            file_size=file_size,
            extracted_text=extracted,
            word_count=word_count,
        )
        db.add(doc)
        await db.commit()
        await db.refresh(doc)
        logger.info("Document ingested: %s (%d words, %s)", filename, word_count, file_type)
        return doc

    async def delete_document(self, doc_id: int, db: AsyncSession) -> bool:
        result = await db.execute(
            select(UploadedDocument).where(UploadedDocument.id == doc_id)
        )
        doc = result.scalar_one_or_none()
        if not doc:
            return False

        file_path = self._upload_dir / doc.filename
        if file_path.exists():
            file_path.unlink()

        await db.execute(delete(UploadedDocument).where(UploadedDocument.id == doc_id))
        await db.commit()
        logger.info("Document deleted: id=%d name=%s", doc_id, doc.original_name)
        return True

    async def list_documents(self, db: AsyncSession) -> list[UploadedDocument]:
        result = await db.execute(
            select(UploadedDocument).order_by(UploadedDocument.uploaded_at.desc())
        )
        return list(result.scalars().all())

    async def get_document(self, doc_id: int, db: AsyncSession) -> UploadedDocument | None:
        result = await db.execute(
            select(UploadedDocument).where(UploadedDocument.id == doc_id)
        )
        return result.scalar_one_or_none()

    @staticmethod
    def _validate_magic_bytes(data: bytes, ext: str) -> bool:
        magic = MAGIC_BYTES.get(ext)
        if magic is None:
            return True
        return data[: len(magic)] == magic

    @staticmethod
    def _extract_text(data: bytes, file_type: str) -> str:
        if file_type == "pdf":
            return _extract_pdf_text(data)
        if file_type == "docx":
            return _extract_docx_text(data)
        return ""

    @staticmethod
    def _safe_filename(original: str) -> str:
        ext = Path(original).suffix
        return f"{uuid.uuid4().hex}{ext}"


def _extract_pdf_text(data: bytes) -> str:
    try:
        import fitz
    except ImportError:
        logger.warning("PyMuPDF not installed; PDF text extraction is limited.")
        return "[PDF text extraction requires PyMuPDF]"

    text_parts: list[str] = []
    doc = None
    try:
        doc = fitz.open(stream=data, filetype="pdf")
        for page in doc:
            text_parts.append(page.get_text())
    except Exception as exc:
        logger.error("PDF extraction failed: %s", exc)
        return f"[Error extracting PDF: {exc}]"
    finally:
        if doc is not None:
            doc.close()

    return "\n".join(text_parts)


def _extract_docx_text(data: bytes) -> str:
    try:
        from docx import Document
    except ImportError:
        logger.warning("python-docx not installed; DOCX text extraction is limited.")
        return "[DOCX text extraction requires python-docx]"

    text_parts: list[str] = []
    try:
        import io
        doc = Document(io.BytesIO(data))
        for para in doc.paragraphs:
            text_parts.append(para.text)
    except Exception as exc:
        logger.error("DOCX extraction failed: %s", exc)
        return f"[Error extracting DOCX: {exc}]"

    return "\n".join(text_parts)
