"""Pydantic models for FastAPI request/response schemas."""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class Source(BaseModel):
    text: str = Field(..., description="Retrieved context text used to generate answer")
    relevance_score: float = Field(..., description="Rerank relevance score")
    chunk_id: Optional[str] = Field(None, description="Source chunk identifier")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="User question")
    session_id: Optional[str] = Field("default", description="Conversation session ID for multi-turn")


class ChatResponse(BaseModel):
    answer: str = Field(..., description="Generated answer")
    sources: List[Source] = Field(default_factory=list, description="Retrieved sources used")
    latency_ms: float = Field(..., description="Total response time in milliseconds")


class UploadResponse(BaseModel):
    status: str = Field(..., description="success / error / duplicate")
    message: str = Field(..., description="Human-readable status message")
    filename: Optional[str] = Field(None)
    chunk_count: Optional[int] = Field(None)


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    store_status: str = Field(..., description="Vector store readiness")
