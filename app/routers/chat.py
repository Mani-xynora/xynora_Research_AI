from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import UploadedDocument
from app.models.schemas import ChatRequest, ChatResponse
from app.routers.auth import get_current_user
from config import load_settings
from tools.llm_client import LLMClient

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["Chat"])

_CHAT_SYSTEM_PROMPT = (
    "You are an AI research assistant. Answer the user's question using your "
    "knowledge and any provided context. If you use information from the provided "
    "context, cite the source. If you don't know, say so. Be concise and accurate."
)


@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> ChatResponse:
    settings = load_settings()
    llm = LLMClient(settings=settings.llm)

    context_parts: list[str] = []
    result = await db.execute(
        select(UploadedDocument)
        .order_by(UploadedDocument.uploaded_at.desc())
        .limit(5)
    )
    docs = list(result.scalars().all())

    for doc in docs:
        text = (doc.extracted_text or "").strip()
        if text:
            context_parts.append(f"[Document: {doc.original_name}]\n{text}")

    context = "\n\n".join(context_parts) if context_parts else ""

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _CHAT_SYSTEM_PROMPT},
    ]
    if context:
        messages.append({
            "role": "system",
            "content": f"Here are the uploaded documents you can reference to answer the user's question:\n\n{context}",
        })
    for msg in body.history:
        messages.append(msg)
    messages.append({"role": "user", "content": body.message})

    try:
        reply = await llm.chat_async(messages, max_tokens=4096)
    except Exception as exc:
        logger.error("Chat LLM call failed: %s", exc)
        reply = "I encountered an error processing your request. Please try again."

    sources = [
        {"title": doc.original_name, "type": "document", "id": doc.id}
        for doc in docs
    ]

    return ChatResponse(reply=reply or "", sources=sources)
