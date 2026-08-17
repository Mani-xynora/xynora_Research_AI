from __future__ import annotations

import asyncio
import logging

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import SearchHistory, UploadedDocument
from app.models.schemas import CombinedSource, CombinedSearchResponse, DocumentSearchResult
from config import Settings, load_settings
from tools import SearchResult, SearchResponse, WebSearchTool

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings: Settings = settings or load_settings()
        self._web_tool: WebSearchTool | None = None

    def _get_web_tool(self) -> WebSearchTool:
        if self._web_tool is None:
            self._web_tool = WebSearchTool(settings=self.settings)
        return self._web_tool

    async def search_web_async(self, query: str, max_results: int = 10) -> SearchResponse:
        try:
            return await self._get_web_tool().search_async(query, max_results=max_results)
        except Exception as exc:
            logger.warning("Web search (async) failed: %s", exc)
            return SearchResponse(query=query, results=[])

    async def search_documents(
        self, query: str, db: AsyncSession, max_results: int = 10
    ) -> list[DocumentSearchResult]:
        terms = query.lower().split()
        if not terms:
            return []

        filters = [UploadedDocument.extracted_text.ilike(f"%{t}%") for t in terms]
        result = await db.execute(
            select(UploadedDocument)
            .filter(or_(*filters))
            .order_by(UploadedDocument.word_count.desc())
            .limit(max_results)
        )
        docs = list(result.scalars().all())

        results: list[DocumentSearchResult] = []
        for doc in docs:
            text_lower = (doc.extracted_text or "").lower()
            matches = sum(1 for t in terms if t in text_lower)
            snippet = self._extract_snippet(doc.extracted_text or "", terms)
            results.append(
                DocumentSearchResult(
                    document_id=doc.id,
                    original_name=doc.original_name,
                    snippet=snippet,
                    score=matches / len(terms) if terms else 0.0,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        logger.info("Document search for %r: %d results.", query, len(results))
        return results

    async def search_combined(
        self, query: str, db: AsyncSession, max_results: int = 10
    ) -> CombinedSearchResponse:
        web_resp: SearchResponse
        doc_results: list[DocumentSearchResult]
        web_resp, doc_results = await asyncio.gather(
            self.search_web_async(query, max_results=max_results),
            self.search_documents(query, db, max_results=max_results),
        )

        combined: list[CombinedSource] = []
        for r in web_resp.results:
            combined.append(
                CombinedSource(source_type="web", title=r.title, url=r.url, content=r.content[:500])
            )
        for d in doc_results:
            combined.append(
                CombinedSource(
                    source_type="document",
                    title=d.original_name,
                    url=f"/api/documents/{d.document_id}",
                    content=d.snippet,
                    document_id=d.document_id,
                )
            )

        return CombinedSearchResponse(
            query=query,
            web_results=web_resp.results,
            document_results=doc_results,
            combined=combined,
        )

    async def log_search(
        self, query: str, source_type: str, results_count: int, db: AsyncSession
    ) -> None:
        entry = SearchHistory(
            query=query,
            source_type=source_type,
            results_count=results_count,
        )
        db.add(entry)
        await db.commit()

    @staticmethod
    def _extract_snippet(text: str, terms: list[str], context: int = 100) -> str:
        lower = text.lower()
        best_pos = len(text)
        for t in terms:
            pos = lower.find(t)
            if pos != -1 and pos < best_pos:
                best_pos = pos
        if best_pos == len(text):
            return text[:200]
        start = max(0, best_pos - context)
        end = min(len(text), best_pos + context)
        snippet = text[start:end]
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet = snippet + "..."
        return snippet
