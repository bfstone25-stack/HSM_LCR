"""FastAPI serving layer for HSM-LCR.

Endpoint
--------
POST /reason  { "doc_id": "...", "query": "..." }
              → { "answer": "...", "trace": { ... } }

Wired-in production features
-----------------------------
Security     : API key auth + per-IP rate limiting (AuthRateLimitMiddleware)
Cache        : Redis — skips the full workflow when result already known
Observability: Prometheus REQUEST_COUNT metric + per-request request_id header
Resilience   : asyncio.to_thread wraps the synchronous LangGraph invoke so
               the event loop is never blocked
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict

import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from config.settings import settings
from observability.monitor import REQUEST_COUNT, get_tracer, get_langfuse, track_llm_call, start_metrics_server
from orchestrator.lcr_workflow import build_lcr_workflow
from serving.middleware.auth import AuthRateLimitMiddleware

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")


# ── Startup / shutdown ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared resources once at startup; clean up on shutdown."""
    logger.info("HSM-LCR starting up")

    # Build the LangGraph workflow (loads embedding model on first request)
    app.state.lcr_app = build_lcr_workflow()

    # Async Redis client (shared across requests)
    app.state.redis = aioredis.Redis.from_url(settings.REDIS_URL, decode_responses=True)

    # Start Prometheus scrape endpoint on a separate port
    start_metrics_server()

    # Lazy-init OpenTelemetry tracer + Langfuse
    get_tracer()
    get_langfuse()

    yield

    logger.info("HSM-LCR shutting down")
    await app.state.redis.aclose()


# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(title="HSM-LCR Inference Engine", version="1.0.0", lifespan=lifespan)

# Middleware must be registered before the first request (at import time).
# AuthRateLimitMiddleware creates its own Redis connection from settings.
app.add_middleware(AuthRateLimitMiddleware)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Attach a unique X-Request-ID header to every response."""
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


# Auth + rate limit middleware is registered after the app object exists so
# it can receive the shared Redis client.


# ── Request / response models ─────────────────────────────────────────────────

class ReasonRequest(BaseModel):
    doc_id: str
    query: str


class ReasonResponse(BaseModel):
    answer: str
    cached: bool
    trace: Dict[str, Any]


# ── Helper ────────────────────────────────────────────────────────────────────

def _cache_key(doc_id: str, query: str) -> str:
    raw = f"{doc_id}:{query}"
    return "lcr:" + hashlib.sha256(raw.encode()).hexdigest()


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/reason", response_model=ReasonResponse)
async def reason(req: ReasonRequest, request: Request):
    """Run the LCR pipeline for a given document and query."""
    tracer = get_tracer()
    redis: aioredis.Redis = request.app.state.redis
    lcr_app = request.app.state.lcr_app

    with tracer.start_as_current_span("lcr.request") as span:
        span.set_attribute("doc_id", req.doc_id)
        span.set_attribute("query_len", len(req.query))

        # ── Cache check ───────────────────────────────────────────────────
        key = _cache_key(req.doc_id, req.query)
        try:
            cached = await redis.get(key)
        except Exception:
            cached = None

        if cached:
            logger.info("Cache hit doc_id=%s", req.doc_id)
            REQUEST_COUNT.labels(status="cached").inc()
            cached_data = json.loads(cached)
            return ReasonResponse(
                answer=cached_data["answer"],
                cached=True,
                trace=cached_data["trace"],
            )

        # ── Run workflow (in thread — invoke is synchronous) ──────────────
        try:
            with track_llm_call(
                name="lcr-reason",
                prompt=req.query,
                model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                metadata={"doc_id": req.doc_id, "request_id": request.state.request_id},
            ) as llm_ctx:
                result_state = await asyncio.to_thread(
                    lcr_app.invoke,
                    {"doc_id": req.doc_id, "query": req.query},
                )
                llm_ctx["output"] = result_state.get("final_answer", "")
                llm_ctx["input_tokens"] = len(req.query.split())
                llm_ctx["output_tokens"] = len(llm_ctx["output"].split())
        except Exception as exc:
            logger.exception("LCR workflow failed for doc_id=%s: %s", req.doc_id, exc)
            REQUEST_COUNT.labels(status="error").inc()
            raise HTTPException(status_code=500, detail="LCR workflow execution failed")

        trace_info = {
            "focused_paragraphs": len(result_state.get("target_para_ids", [])),
            "evidence_chunks": len(result_state.get("retrieved_evidence", [])),
        }
        answer = result_state.get("final_answer", "")

        # ── Cache result (TTL 1 hour) ─────────────────────────────────────
        try:
            await redis.setex(key, 3600, json.dumps({"answer": answer, "trace": trace_info}))
        except Exception as exc:
            logger.warning("Failed to write result to cache: %s", exc)

        REQUEST_COUNT.labels(status="ok").inc()
        return ReasonResponse(answer=answer, cached=False, trace=trace_info)


