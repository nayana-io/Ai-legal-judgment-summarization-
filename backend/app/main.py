"""FastAPI application factory."""
from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import evaluation, judgments, meta, qa, search, summarize
from app.core.config import DISCLAIMER, get_settings
from app.core.logging import setup_logging
from app.db.models import Base
from app.db.session import get_engine
from app.llm.base import LLMError
from app.services.summarizer import SummarizationError, TranslationUnavailable

logger = logging.getLogger(__name__)
_EXPENSIVE = ("/api/summarize", "/api/qa", "/api/judgments/upload", "/api/search/upload", "/api/predict", "/api/eval/run")


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        if settings.auto_create_tables:
            Base.metadata.create_all(get_engine())
        yield

    app = FastAPI(
        title="NyayaSaar API",
        version="0.1.0",
        description="Legal judgment summarisation, similar-case retrieval and grounded Q&A for Indian courts. " + DISCLAIMER,
        lifespan=lifespan,
    )
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_methods=["*"], allow_headers=["*"])

    hits: dict[str, deque[float]] = defaultdict(deque)

    @app.middleware("http")
    async def disclaimer_and_rate_limit(request: Request, call_next):
        limit = settings.rate_limit_per_minute
        if limit and request.method == "POST" and request.url.path.startswith(_EXPENSIVE):
            key = f"{request.client.host if request.client else 'anon'}"
            now, window = time.monotonic(), hits[key]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= limit:
                return JSONResponse({"detail": "Too many requests. Please wait a minute.", "disclaimer": DISCLAIMER},
                                    status_code=429, headers={"Retry-After": "60"})
            window.append(now)
        response = await call_next(request)
        response.headers["X-Disclaimer"] = "For informational purposes only. This is not legal advice."
        return response

    def _error(status: int, message: str) -> JSONResponse:
        return JSONResponse({"detail": message, "disclaimer": DISCLAIMER}, status_code=status)

    @app.exception_handler(LLMError)
    async def _llm_error(_r: Request, exc: LLMError):
        logger.error("LLM error: %s", exc)
        return _error(502, f"The language model request failed: {exc}")

    @app.exception_handler(SummarizationError)
    async def _sum_error(_r: Request, exc: SummarizationError):
        return _error(502, str(exc))

    @app.exception_handler(TranslationUnavailable)
    async def _tr_error(_r: Request, exc: TranslationUnavailable):
        return _error(501, str(exc))

    @app.exception_handler(RuntimeError)
    async def _runtime_error(_r: Request, exc: RuntimeError):
        logger.exception("Server configuration error")
        return _error(503, f"Server configuration problem: {exc}")

    for r in (meta.router, judgments.router, summarize.router, search.router, qa.router, evaluation.router):
        app.include_router(r)
    return app


app = create_app()
