from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.schemas import CombinedSearchResponse, DeepSearchResponse
from app.routers.auth import get_current_user
from app.services.search_service import SearchService
from tools import SearchResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/search", tags=["Search"])


@router.get("/web", response_model=SearchResponse)
async def search_web(
    q: str = Query(..., min_length=1, max_length=500, description="The search query"),
    max_results: int = Query(3, ge=3, le=30),
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> SearchResponse:
    svc = SearchService()
    response = await svc.search_web_async(q, max_results=max_results)
    await svc.log_search(q, "web", len(response.results), db)
    return response


@router.get("/documents", response_model=CombinedSearchResponse)
async def search_documents(
    q: str = Query(..., min_length=1, max_length=500, description="Full-text search query"),
    max_results: int = Query(3, ge=3, le=30),
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> CombinedSearchResponse:
    svc = SearchService()
    results = await svc.search_documents(q, db, max_results=max_results)
    await svc.log_search(q, "documents", len(results), db)
    return CombinedSearchResponse(
        query=q,
        document_results=results,
    )


@router.get("/combined", response_model=CombinedSearchResponse)
async def search_combined(
    q: str = Query(..., min_length=1, max_length=500, description="The search query"),
    max_results: int = Query(3, ge=3, le=30),
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> CombinedSearchResponse:
    svc = SearchService()
    response = await svc.search_combined(q, db, max_results=max_results)
    await svc.log_search(q, "combined", len(response.combined), db)
    return response


@router.get("/deep", response_model=DeepSearchResponse)
async def deep_search_endpoint(
    q: str = Query(..., min_length=1, max_length=500, description="Research question"),
    max_hops: int = Query(2, ge=1, le=3),
    current_user: Any = Depends(get_current_user),
) -> DeepSearchResponse:
    from config import load_settings
    from deep_search import deep_search
    from tools.llm_client import LLMClient

    settings = load_settings()
    if not settings.llm.api_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is not configured; deep search requires an LLM.",
        )

    llm = LLMClient(settings=settings.llm)

    async def _llm(prompt: str) -> str:
        return await llm.chat_async([{"role": "user", "content": prompt}])

    try:
        result = await deep_search(q, max_hops=max_hops, llm=_llm)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return DeepSearchResponse(
        answer=result["answer"],
        sources=[{"index": s["index"], "url": s["url"], "title": s["title"]} for s in result["sources"]],
    )
