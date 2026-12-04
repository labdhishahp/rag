"""
FastAPI application entry point.

Run locally from backend/:
    uvicorn api.main:app --reload --port 8000

The RAG core (embedding model, LLM client) is built once at startup and held
on app.state, because they are expensive to build and cheap to hold. Sessions
(one indexed document + its conversation) are addressed by a server-issued
session_id instead of a browser's session_state.
"""

import logging
import os
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import settings
from .rag_bridge import AppState
from .routers import chat, documents, health
from .storage import StorageUnavailable

class _RedactingFormatter(logging.Formatter):
    """
    Masks credential-shaped strings in every formatted record, tracebacks
    included. Provider SDKs put request details into exception messages (an
    OpenAI 401 echoes a masked fragment of the key; libpq can include a whole
    connection string), and logger.exception prints those verbatim.
    """

    _PATTERNS = (
        re.compile(r"\bsk-[A-Za-z0-9_\-*]{8,}"),           # OpenAI-style keys (sk-...)
        re.compile(r"\bhf_[A-Za-z0-9]{8,}"),                # Hugging Face tokens
        re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),          # Google API keys
        re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.I),
        re.compile(r"(postgres(?:ql)?://[^:/\s]+:)[^@\s]+(@)"),
    )

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for pattern in self._PATTERNS:
            text = pattern.sub(lambda m: (m.group(1) if m.groups() else "") + "<redacted>"
                               + (m.group(2) if m.lastindex and m.lastindex >= 2 else ""), text)
        return text


logging.basicConfig(level=logging.INFO)
for _handler in logging.getLogger().handlers:
    _handler.setFormatter(_RedactingFormatter(logging.BASIC_FORMAT))
logger = logging.getLogger("rag_api")


def _check_deployment_config() -> None:
    """
    Refuse to start misconfigured on a deployment.

    Both of these are safe to omit locally and dangerous to omit in public:
    an unauthenticated API fronting two paid quotas is an open invitation, and
    a wildcard CORS origin hands it to any website. Failing at boot makes the
    mistake obvious instead of quietly expensive.
    """
    if not os.getenv("VERCEL"):
        return
    problems = []
    if not settings.api_key:
        problems.append("API_KEY is not set — the API would be open to anyone.")
    if "*" in settings.allowed_origins:
        problems.append("ALLOWED_ORIGINS contains '*' — any site could call this API.")
    if problems:
        raise RuntimeError("Refusing to start: " + " ".join(problems))


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up...")
    _check_deployment_config()
    state = AppState.build(database_url=settings.database_url)
    app.state.rag_state = state
    logger.info(
        "Startup complete. llm_providers=%s storage=%s",
        state.available_llms or "none",
        type(state.storage).__name__,
    )
    yield
    # Hand the database connection back rather than leaving the pooler to time
    # it out. Vercel allows ~500ms for shutdown, and closing a socket is fast.
    close = getattr(state.storage, "close", None)
    if close is not None:
        try:
            close()
        except Exception:  # noqa: BLE001 - shutdown must not raise
            logger.warning("Ignoring error while closing storage", exc_info=True)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Knowledge Assistant API",
        description="HTTP API in front of the document ingestion / RAG / conversation core in src/.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Every session endpoint reaches the database, and an unreachable one used
    # to escape as Starlette's plain-text "Internal Server Error" -- not JSON,
    # so the frontend fell back to showing that raw string. One handler covers
    # all of them, because storage raises a single type for this (storage.py).
    @app.exception_handler(StorageUnavailable)
    async def _storage_unavailable(request: Request, exc: StorageUnavailable):
        logger.warning("Storage unavailable for %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=503,
            content={"detail": "The document store is unavailable."},
        )

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    return app


app = create_app()
