from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, EmailStr

from tools.models import SearchResult


# ── Common ─────────────────────────────────────────────────────────────


class PaginationMeta(BaseModel):
    total: int
    skip: int
    limit: int


# ── Documents ──────────────────────────────────────────────────────────


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    original_name: str
    file_type: str
    file_size: int
    word_count: int
    uploaded_at: datetime


class DocumentDetailOut(DocumentOut):
    extracted_text: str = ""


class DocumentUpdateRequest(BaseModel):
    original_name: str | None = None
    extracted_text: str | None = None


class DocumentSearchResult(BaseModel):
    document_id: int
    original_name: str
    snippet: str = ""
    score: float = 1.0


class DocumentListResponse(BaseModel):
    documents: list[DocumentOut]
    total: int


# ── Combined Search ────────────────────────────────────────────────────


class CombinedSource(BaseModel):
    source_type: str = Field(..., description="'web' or 'document'")
    title: str = ""
    url: str = ""
    content: str = ""
    document_id: int | None = None


class CombinedSearchResponse(BaseModel):
    query: str
    web_results: list[SearchResult] = []
    document_results: list[DocumentSearchResult] = []
    combined: list[CombinedSource] = []


# ── Reports ────────────────────────────────────────────────────────────


class ReportGenerateRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    include_web: bool = True
    document_ids: list[int] = []
    fact_check: bool = True
    review: bool = True
    author: str | None = None
    subtitle: str | None = None


class ReportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    query: str
    markdown_content: str
    word_count: int
    sources_count: int
    created_at: datetime
    updated_at: datetime


class ReportListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    query: str
    word_count: int
    sources_count: int
    created_at: datetime


class ReportListResponse(BaseModel):
    reports: list[ReportListItem]
    total: int
    pagination: PaginationMeta


# ── Chat ───────────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    history: list[dict[str, str]] = []


class ChatResponse(BaseModel):
    reply: str
    sources: list[dict[str, Any]] = []


# ── Deep Search ───────────────────────────────────────────────────────


class DeepSearchSource(BaseModel):
    index: int
    url: str
    title: str


class DeepSearchResponse(BaseModel):
    answer: str
    sources: list[DeepSearchSource]


# ── Preferences ────────────────────────────────────────────────────────


class PreferenceUpdate(BaseModel):
    value: str = Field(..., max_length=10000)


class PreferenceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    key: str
    value: str
    updated_at: datetime | None = None


# ── Auth ────────────────────────────────────────────────────────────────


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    display_name: str | None = Field(None, max_length=100)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)
    remember_me: bool = False


class AuthResponse(BaseModel):
    success: bool = True
    message: str = ""
    user: "UserOut | None" = None
    redirect: str = "/"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    display_name: str | None = None
    avatar_url: str | None = None
    created_at: datetime


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str
    password: str = Field(..., min_length=8, max_length=128)


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(..., min_length=8, max_length=128)
