"""FastAPI entrypoint. Vercel detects `app` in this file and runs it as one
Vercel Function; static files in `public/` are served by Vercel's CDN.

Local run:  uvicorn app:app --reload   (or: vercel dev)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from rag.config import load_settings
from rag.embeddings import EmbeddingError, RateLimited
from rag.generator import GenerationError, GeneratorUnavailable, list_generation_models
from rag.pipeline import RAGPipeline, source_payload
from rag.retriever import InvalidQuestion
from rag.security import RateLimiter, check_access_code, client_ip
from rag.vector_index import IndexCorrupt, IndexNotFound
from utils.helpers import setup_logging

settings = load_settings()
setup_logging(settings.log_level)
pipeline = RAGPipeline(settings)  # module level: reused while the instance is warm
limiter = RateLimiter(settings.rate_limit_per_minute)
PUBLIC_DIR = Path(__file__).resolve().parent / "public"

app = FastAPI(title="Drug Consumption RAG API", docs_url="/api/docs", openapi_url="/api/openapi.json")


class RetrieveRequest(BaseModel):
    question: str = Field(..., max_length=5000)
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    top_k: int | None = None
    summary_k: int | None = None
    threshold: float | None = None
    scope: str | None = None
    filters: dict[str, list[str]] | None = None


class ChatRequest(RetrieveRequest):
    model: str | None = Field(default=None, max_length=80)


def _error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse({"error": message, "code": code}, status_code=status)


def _guard(request: Request) -> JSONResponse | None:
    if not check_access_code(settings.access_code, request.headers.get("x-access-code")):
        return _error(401, "Access code required or incorrect.", "access_code")
    if not limiter.allow(client_ip(request.headers, request.client.host if request.client else "unknown")):
        return _error(429, "Too many requests. Please wait a minute.", "rate_limited")
    if not settings.has_api_key:
        return _error(503, "GEMINI_API_KEY is not configured on the server.", "no_api_key")
    return None


def _handle(exc: Exception) -> JSONResponse:
    if isinstance(exc, InvalidQuestion):
        return _error(400, str(exc), "invalid_question")
    if isinstance(exc, (IndexNotFound, IndexCorrupt)):
        return _error(503, str(exc), "index_missing")
    if isinstance(exc, RateLimited):
        return _error(429, "The Gemini API rate limit was reached. Try again in a minute.", "gemini_rate_limited")
    if isinstance(exc, (EmbeddingError, GenerationError, GeneratorUnavailable)):
        return _error(502, str(exc), "gemini_error")
    return _error(500, f"Unexpected error: {type(exc).__name__}", "server_error")


def _options(body: RetrieveRequest) -> dict[str, Any]:
    return {k: getattr(body, k) for k in ("top_k", "summary_k", "threshold", "scope", "filters")}


@app.get("/api/health")
def health() -> dict[str, Any]:
    try:
        loaded, count = True, len(pipeline.index)
    except Exception:  # noqa: BLE001
        loaded, count = False, 0
    return {"ok": loaded and settings.has_api_key, "index_loaded": loaded, "chunks": count,
            "has_api_key": settings.has_api_key}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    return pipeline.meta()


_models_cache: dict[str, Any] = {"at": 0.0, "models": []}


@app.get("/api/models")
def models(request: Request):
    base = pipeline.meta()
    if base["model_choice_locked"] or not settings.has_api_key:
        return {"models": base["models"], "default": base["default_model"], "live": False}
    if not check_access_code(settings.access_code, request.headers.get("x-access-code")):
        return {"models": base["models"], "default": base["default_model"], "live": False}
    if time.time() - _models_cache["at"] > 600:
        try:
            _models_cache.update(at=time.time(), models=list_generation_models(settings.gemini_api_key))
        except Exception:  # noqa: BLE001 - fall back to suggestions
            _models_cache.update(at=time.time(), models=[])
    live = _models_cache["models"]
    merged = list(dict.fromkeys([settings.gemini_model, *live])) if live else base["models"]
    return {"models": merged, "default": settings.gemini_model, "live": bool(live)}


@app.post("/api/retrieve")
def retrieve(body: RetrieveRequest, request: Request):
    blocked = _guard(request)
    if blocked:
        return blocked
    try:
        result = pipeline.retrieve(body.question, None, **_options(body))
    except Exception as exc:  # noqa: BLE001
        return _handle(exc)
    return {
        "query": result.query,
        "sources": source_payload(result.chunks),
        "dropped": [{"doc_id": h.doc_id, "similarity": round(h.similarity, 4)} for h in result.dropped],
        "respondent_ids": result.respondent_ids,
        "threshold": result.threshold,
        "seconds": round(result.seconds, 3),
    }


@app.post("/api/chat")
def chat(body: ChatRequest, request: Request):
    blocked = _guard(request)
    if blocked:
        return blocked
    try:
        return pipeline.ask(body.question, body.history, body.model, **_options(body))
    except Exception as exc:  # noqa: BLE001
        return _handle(exc)


@app.get("/", include_in_schema=False)
def index_page():
    # Vercel normally serves public/index.html from the CDN; this is a fallback.
    return FileResponse(PUBLIC_DIR / "index.html")
