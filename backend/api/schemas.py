# Pydantic request and response schemas for the FastAPI endpoints.

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    # Handling input payload for `POST /api/chat/stream`.

    query: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: object) -> object:
        # Strip whitespace before min_length=1 validation so blank strings return 422
        if isinstance(value, str):
            return value.strip()
        return value


class HealthResponse(BaseModel):
    # Handling status payload returned by `GET /api/health`.

    status: Literal["ok", "degraded"]
    checks: dict[str, str]


class UploadResponse(BaseModel):
    # Handling immediate 202 response returned after queuing a PDF for indexing.

    document_id: str
    status: Literal["queued"]


class DocStatusResponse(BaseModel):
    # Indexing status payload returned by `GET /api/documents/{id}/status`.

    document_id: str
    status: Literal["queued", "processing", "indexed", "failed"]
    error: str | None = None
