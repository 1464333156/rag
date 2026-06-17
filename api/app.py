"""FastAPI application — production REST API for the RAG knowledge base system.

Endpoints:
  GET  /health          — health check with store status and config summary
  POST /upload          — upload a document file to the knowledge base
  POST /chat            — ask a question, get answer + sources + latency

Usage:
  uvicorn api.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src import config
from src.logging_config import setup_logging
from src.middleware import RequestLoggingMiddleware
from src.models import ChatRequest, ChatResponse, HealthResponse, Source, UploadResponse
from src.knowledge_base import KnowledgeBaseService
from src.rag import RagService


# ── lifespan ──

@asynccontextmanager
async def lifespan(app: FastAPI):
    config.setup()
    setup_logging(log_level=config.log_level, log_dir=config.log_dir)
    try:
        config.Settings.validate()
    except RuntimeError as e:
        logger.warning(f"API key validation: {e}")
    logger.info("FastAPI starting", config=config.Settings.summary())

    app.state.kb_service = KnowledgeBaseService()
    app.state.rag_service = RagService()
    logger.info("Services initialized")
    yield
    logger.info("FastAPI shutting down")


# ── app ──

app = FastAPI(
    title="RAG Knowledge Base API",
    version="1.0.0",
    description="Hybrid retrieval (BM25 + Vector) → Rerank → Parent-Expand → LLM",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestLoggingMiddleware)


# ── endpoints ──

@app.get("/health", response_model=HealthResponse)
async def health():
    store_status = "ready"
    try:
        kb = app.state.kb_service
        count = kb.vector_service.get_chunk_count()
    except Exception:
        store_status = "unavailable"

    return HealthResponse(
        status="ok",
        version="1.0.0",
        store_status=f"{store_status} ({count} chunks)" if store_status == "ready" else store_status,
    )


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    allowed = set(config.allowed_file_types)
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{ext}. Allowed: {', '.join(sorted(allowed))}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    result = app.state.kb_service.upload_by_file(content, file.filename)

    if result.startswith("[Repeat]"):
        return UploadResponse(status="duplicate", message=result, filename=file.filename)
    elif result.startswith("[Error]"):
        return UploadResponse(status="error", message=result, filename=file.filename)
    elif result.startswith("[Success]"):
        kb = app.state.kb_service
        count = kb.vector_service.get_chunk_count()
        return UploadResponse(
            status="success", message=result, filename=file.filename, chunk_count=count
        )
    return UploadResponse(status="error", message=result, filename=file.filename)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    t0 = time.perf_counter()

    # retrieve (with timing)
    t1 = time.perf_counter()
    sources_raw = app.state.rag_service.retrieve(req.question)
    retrieve_ms = (time.perf_counter() - t1) * 1000
    logger.bind(stage="chat_retrieve").debug(
        f"question={req.question[:60]}  sources={len(sources_raw)}  "
        f"t={retrieve_ms:.1f}ms"
    )

    # generate — inject pre-built context to skip duplicate retrieval
    t2 = time.perf_counter()
    pre_context = app.state.rag_service.sources_to_context(sources_raw)
    session_cfg = {
        "configurable": {"session_id": req.session_id or "default"},
    }
    answer = app.state.rag_service.chain.invoke(
        {"input": req.question, "context": pre_context}, session_cfg
    )
    generate_ms = (time.perf_counter() - t2) * 1000
    logger.bind(stage="chat_generate").debug(
        f"question={req.question[:60]}  answer_chars={len(answer)}  "
        f"t={generate_ms:.1f}ms"
    )

    total_ms = (time.perf_counter() - t0) * 1000

    sources = [
        Source(
            text=s["text"][:200],
            relevance_score=s.get("relevance_score", 0),
            chunk_id=s.get("parent_id"),
        )
        for s in sources_raw[:5]
    ]

    return ChatResponse(
        answer=answer,
        sources=sources,
        latency_ms=round(total_ms, 1),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.app:app",
        host=config.server_host,
        port=config.server_port,
        log_level="info",
    )
