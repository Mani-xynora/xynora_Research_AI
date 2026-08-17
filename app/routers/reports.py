from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.exceptions import NotFoundError
from app.models.schemas import (
    PaginationMeta,
    ReportGenerateRequest,
    ReportListResponse,
    ReportListItem,
    ReportOut,
)
from app.routers.auth import get_current_user
from app.services.export_service import ExportService
from app.services.report_service import ReportService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/reports", tags=["Reports"])

# ── In-memory store for async report generation ──

_async_reports: dict[str, dict[str, Any]] = {}


class AsyncGenerateRequest(BaseModel):
    query: str
    max_hops: int = 2
    report_style: str = "brief"

    @field_validator("query")
    @classmethod
    def query_not_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("query must not be empty")
        return stripped

    @field_validator("report_style")
    @classmethod
    def style_valid(cls, v: str) -> str:
        if v not in ("brief", "detailed"):
            raise ValueError("report_style must be 'brief' or 'detailed'")
        return v

    @field_validator("max_hops")
    @classmethod
    def hops_in_range(cls, v: int) -> int:
        if v < 1 or v > 5:
            raise ValueError("max_hops must be between 1 and 5")
        return v


async def _run_async_report(report_id: str, query: str, style: str) -> None:
    from agents import ManagerAgent, ResearchState
    from config import load_settings

    try:
        settings = load_settings()
        manager = ManagerAgent(settings=settings)
        final_state = await manager.run_async(
            query, analyze=True, fact_check=True, review=True,
        )
        report_content = final_state.reviewed_report or final_state.markdown_report or ""
        _async_reports[report_id] = {
            "status": "done",
            "result": {
                "formatted_report": report_content,
                "answer": report_content,
                "bibliography": [],
                "conflicts": [],
            },
            "error": None,
        }
    except Exception as exc:
        logger.exception("Async report %s failed", report_id)
        _async_reports[report_id] = {"status": "error", "result": None, "error": str(exc)}


@router.post("/async-generate")
async def async_generate_report(
    body: AsyncGenerateRequest,
    current_user: Any = Depends(get_current_user),
) -> dict[str, str]:
    report_id = uuid4().hex
    _async_reports[report_id] = {"status": "processing", "result": None, "error": None}
    asyncio.create_task(_run_async_report(report_id, body.query, body.report_style))
    logger.info("Kicked off async report %s for query=%r", report_id, body.query[:80])
    return {"report_id": report_id, "status": "processing"}


@router.get("/async-status/{report_id}")
async def async_report_status(
    report_id: str,
    current_user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    entry = _async_reports.get(report_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found")
    return entry


@router.post("/generate", response_model=ReportOut, status_code=201)
async def generate_report(
    body: ReportGenerateRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> ReportOut:
    svc = ReportService()
    report = await svc.generate(
        query=body.query,
        db=db,
        fact_check=body.fact_check,
        review=body.review,
        author=body.author,
        subtitle=body.subtitle,
    )
    return ReportOut.model_validate(report)


@router.get("", response_model=ReportListResponse)
async def list_reports(
    skip: int = 0,
    limit: int = 50,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> ReportListResponse:
    svc = ReportService()
    reports, total = await svc.list_reports(db, skip=skip, limit=limit)
    items = [ReportListItem.model_validate(r) for r in reports]
    return ReportListResponse(
        reports=items,
        total=total,
        pagination=PaginationMeta(total=total, skip=skip, limit=limit),
    )


@router.get("/{report_id}/export/pdf")
async def export_report_pdf(
    report_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    svc = ReportService()
    report = await svc.get_report(report_id, db)
    if not report:
        raise NotFoundError("Report", report_id)

    export_svc = ExportService()
    output_dir = Path("output") / "exports"
    output_path = output_dir / f"report_{report_id}.pdf"

    await asyncio.to_thread(
        export_svc.export_pdf,
        f"Research Report: {report.query}",
        report.markdown_content,
        output_path,
    )

    return FileResponse(
        path=output_path,
        filename=f"report_{report_id}.pdf",
        media_type="application/pdf",
    )


@router.get("/{report_id}/export/markdown")
async def export_report_markdown(
    report_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    svc = ReportService()
    report = await svc.get_report(report_id, db)
    if not report:
        raise NotFoundError("Report", report_id)

    export_svc = ExportService()
    output_dir = Path("output") / "exports"
    output_path = output_dir / f"report_{report_id}.md"

    await asyncio.to_thread(export_svc.export_markdown, report.markdown_content, output_path)

    return FileResponse(
        path=output_path,
        filename=f"report_{report_id}.md",
        media_type="text/markdown",
    )


@router.get("/{report_id}", response_model=ReportOut)
async def get_report(
    report_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> ReportOut:
    svc = ReportService()
    report = await svc.get_report(report_id, db)
    if not report:
        raise NotFoundError("Report", report_id)
    return ReportOut.model_validate(report)


@router.delete("/{report_id}")
async def delete_report(
    report_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    svc = ReportService()
    report = await svc.get_report(report_id, db)
    if not report:
        raise NotFoundError("Report", report_id)

    await db.delete(report)
    await db.commit()
    return Response(status_code=204)
