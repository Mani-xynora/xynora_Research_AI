from __future__ import annotations

import logging

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from agents import ManagerAgent, ResearchState
from app.models.db_models import Report
from app.models.schemas import CombinedSearchResponse
from config import Settings, load_settings
from tools import SearchResponse, SearchResult

logger = logging.getLogger(__name__)


class ReportService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings: Settings = settings or load_settings()

    async def generate(
        self,
        query: str,
        db: AsyncSession,
        *,
        fact_check: bool = True,
        review: bool = True,
        web_results: CombinedSearchResponse | None = None,
        author: str | None = None,
        subtitle: str | None = None,
    ) -> Report:
        logger.info("[ReportService] generating report for: %r", query)

        manager = ManagerAgent(settings=self.settings)

        initial_state: ResearchState | None = None
        if web_results and web_results.web_results:
            results: list[SearchResult] = [
                SearchResult(title=r.title, url=r.url, content=r.content)
                for r in web_results.web_results
            ]
            state = ResearchState(query=query)
            state.search_response = SearchResponse(query=query, results=results)
            state.unique_sources = results
            initial_state = state

        final_state = await manager.run_async(
            query,
            analyze=True,
            fact_check=fact_check,
            review=review,
            pdf=False,
            author=author,
            subtitle=subtitle,
            initial_state=initial_state,
        )

        report_content = final_state.reviewed_report or final_state.markdown_report or ""
        sources_count = len(final_state.unique_sources) if final_state.unique_sources else 0

        report = Report(
            query=query,
            markdown_content=report_content,
            word_count=len(report_content.split()),
            sources_count=sources_count,
        )
        db.add(report)
        await db.commit()
        await db.refresh(report)

        logger.info(
            "[ReportService] report #%d saved (%d words, %d sources).",
            report.id, report.word_count, sources_count,
        )
        return report

    async def list_reports(
        self, db: AsyncSession, skip: int = 0, limit: int = 50
    ) -> tuple[list[Report], int]:
        count_result = await db.execute(select(func.count(Report.id)))
        total = count_result.scalar() or 0

        result = await db.execute(
            select(Report)
            .order_by(Report.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        reports = list(result.scalars().all())
        return reports, total

    async def get_report(self, report_id: int, db: AsyncSession) -> Report | None:
        result = await db.execute(select(Report).where(Report.id == report_id))
        return result.scalar_one_or_none()
