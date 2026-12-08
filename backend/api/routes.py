# FastAPI endpoints: health check, SSE chat stream, and background PDF upload/status.

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from backend.api.auth import AuthDep
from backend.api.schemas import ChatRequest, DocStatusResponse, HealthResponse, UploadResponse
from backend.api.sse import stream_chat_sse
from backend.core.logging import get_logger
from backend.core.tracing import build_trace_bundle
from backend.ingestion.indexer import index_document_bytes

logger = get_logger("api.routes")
router = APIRouter(prefix="/api")

_ALLOWED_PDF_TYPES = frozenset({"application/pdf", "application/x-pdf"})


async def _run_indexing_job(
    *,
    deps: Any,
    doc_id: str,
    doc_name: str,
    storage_key: str,
    pdf_bytes: bytes,
) -> None:
    # Background task: index PDF into Qdrant, bump cache_version on success, update Redis status
    try:
        await deps.cache.set_doc_status(doc_id, "processing")
        await index_document_bytes(
            pdf_bytes,
            doc_name=doc_name,
            storage_key=storage_key,
            qdrant=deps.qdrant,
            collection_name=deps.settings.qdrant_collection,
            embedder=deps.embedder,
            sparse_embedder=deps.sparse_embedder,
            embed_dim=deps.settings.resolved_embed_dim,
            doc_id=doc_id,
        )
        await deps.cache.bump_cache_version()
        await deps.cache.set_doc_status(doc_id, "indexed")
    except Exception as exc:
        logger.warning("background_index_failed", extra={"doc_id": doc_id, "error": str(exc)[:200]})
        await deps.cache.set_doc_status(doc_id, "failed", error="Indexing failed.")


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request, response: Response) -> HealthResponse:
    # Checking Postgres, Redis, and Qdrant connectivity without requiring auth.
    deps = request.app.state.deps
    checks = await deps.health_checker()
    all_ok = all(val == "ok" for val in checks.values())
    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(status="degraded", checks=checks)
    return HealthResponse(status="ok", checks=checks)


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    _api_key: AuthDep,
) -> EventSourceResponse:
    # Streaming agent trace, plan, citation, and answer tokens over SSE.
    deps = request.app.state.deps
    session_id = payload.session_id or uuid.uuid4().hex

    # Only eligible for first-turn cache if this session has no prior messages in checkpointer
    is_first_turn = True
    if payload.session_id:
        try:
            snapshot = await deps.graph.aget_state({"configurable": {"thread_id": session_id}})
            prior_messages = (snapshot.values or {}).get("messages", []) if snapshot else []
            is_first_turn = len(prior_messages) == 0
        except Exception:
            is_first_turn = True

    tags = [
        f"planner:{'on' if deps.settings.enable_planner else 'off'}",
        f"env:{'fake' if deps.settings.fake_models else 'live'}",
    ]
    trace_bundle, lf_metadata = build_trace_bundle(
        deps.settings,
        session_id=session_id,
        tags=tags,
    )
    if hasattr(deps.mcp, "trace_ctx"):
        deps.mcp.trace_ctx = trace_bundle

    event_gen = stream_chat_sse(
        graph=deps.graph,
        query=payload.query,
        session_id=session_id,
        is_first_turn=is_first_turn,
        cache=deps.cache,
        cache_ttl_s=deps.settings.cache_ttl_s,
        callbacks=trace_bundle.callbacks,
        langfuse_metadata=lf_metadata,
        trace_id=trace_bundle.trace_id,
    )
    return EventSourceResponse(event_gen, ping=15)


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    _api_key: AuthDep,
    file: Annotated[UploadFile, File(...)],
) -> JSONResponse:
    # Accepting a PDF upload, store it, and queue background Qdrant indexing.
    deps = request.app.state.deps
    filename = Path(file.filename or "document.pdf").name
    content_type = (file.content_type or "").lower()
    if content_type not in _ALLOWED_PDF_TYPES and not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF uploads are supported.",
        )

    max_bytes = deps.settings.max_upload_mb * 1024 * 1024
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded file is empty.",
        )
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds {deps.settings.max_upload_mb} MB limit.",
        )
    if not raw_bytes.startswith(b"%PDF"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Uploaded file is not a valid PDF.",
        )

    doc_id = uuid.uuid4().hex
    storage_key = await deps.storage.save(f"uploads/{doc_id}_{filename}", raw_bytes)
    await deps.cache.set_doc_status(doc_id, "queued")

    background_tasks.add_task(
        _run_indexing_job,
        deps=deps,
        doc_id=doc_id,
        doc_name=filename,
        storage_key=storage_key,
        pdf_bytes=raw_bytes,
    )
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={"document_id": doc_id, "status": "queued"},
    )


@router.get("/documents/{document_id}/status", response_model=DocStatusResponse)
async def document_status(
    document_id: str,
    request: Request,
    _api_key: AuthDep,
) -> DocStatusResponse:
    # Returning indexing progress for an uploaded document.
    deps = request.app.state.deps
    record = await deps.cache.get_doc_status(document_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document ID not found.",
        )
    return DocStatusResponse.model_validate(record)
