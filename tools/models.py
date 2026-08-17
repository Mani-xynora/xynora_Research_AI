from __future__ import annotations

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    title: str = Field(..., description="Title of the web page")
    url: str = Field(..., description="URL of the web page")
    content: str = Field(..., description="Extracted content of the web page")


class SearchResponse(BaseModel):
    query: str = Field(..., description="The original search query")
    answer: str | None = Field(default=None, description="Synthesized answer if available")
    results: list[SearchResult] = Field(default_factory=list, description="List of search results")