from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.exceptions import NotFoundError, ValidationError
from app.models.schemas import DocumentDetailOut, DocumentListResponse, DocumentOut, DocumentUpdateRequest
from app.routers.auth import get_current_user
from app.services.document_service import DocumentService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentOut, status_code=201)
async def upload_document(
    file: UploadFile,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> DocumentOut:
    if not file.filename:
        raise ValidationError("Filename is required.")

    svc = DocumentService()
    doc = await svc.process_upload(file.file, file.filename, db)
    return DocumentOut.model_validate(doc)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> DocumentListResponse:
    svc = DocumentService()
    docs = await svc.list_documents(db)
    return DocumentListResponse(
        documents=[DocumentOut.model_validate(d) for d in docs],
        total=len(docs),
    )


@router.get("/{doc_id}", response_model=DocumentDetailOut)
async def get_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> DocumentDetailOut:
    svc = DocumentService()
    doc = await svc.get_document(doc_id, db)
    if not doc:
        raise NotFoundError("Document", doc_id)
    return DocumentDetailOut.model_validate(doc)


@router.put("/{doc_id}", response_model=DocumentDetailOut)
async def update_document(
    doc_id: int,
    body: DocumentUpdateRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> DocumentDetailOut:
    svc = DocumentService()
    doc = await svc.get_document(doc_id, db)
    if not doc:
        raise NotFoundError("Document", doc_id)
    if body.original_name:
        doc.original_name = body.original_name
    if body.extracted_text is not None:
        doc.extracted_text = body.extracted_text
        doc.word_count = len(body.extracted_text.split())
    await db.commit()
    await db.refresh(doc)
    return DocumentDetailOut.model_validate(doc)


@router.delete("/{doc_id}", status_code=204)
async def delete_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> None:
    svc = DocumentService()
    if not await svc.delete_document(doc_id, db):
        raise NotFoundError("Document", doc_id)
