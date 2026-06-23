"""Observability: Prometheus metrics + OpenTelemetry tracing + Langfuse LLM logging.

Metrics
-------
Prometheus counters/histograms are always active.  Start the scrape
endpoint once at process startup:

    from observability.monitor import start_metrics_server
    start_metrics_server()

Tracing
-------
Set ENABLE_TRACING=true and OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4317
to activate Jaeger export.  Falls back to a no-op tracer if disabled or
if the opentelemetry SDK is not installed.

LLM Observability (Langfuse)
-----------------------------
Set LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY to log every
LLM prompt/response/latency to Langfuse.  Falls back silently if not configured.

    from observability.monitor import get_langfuse, track_llm_call
    langfuse = get_langfuse()
    with track_llm_call(langfuse, name="lcr-reason", prompt=query, model="TinyLlama"):
        result = llm.invoke(query)
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
import uuid
from typing import Generator

from prometheus_client import Counter, Histogram, Gauge, start_http_server

from config.settings import settings

logger = logging.getLogger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────

REQUEST_COUNT = Counter(
    "lcr_request_total",
    "Total LCR /reason requests",
    ["status"],            # "ok" | "error" | "cached"
)

STAGE_LATENCY = Histogram(
    "lcr_stage_duration_seconds",
    "Latency per LCR pipeline stage",
    ["stage"],             # "focus" | "refine" | "integrate"
)

MMF_ALPHA = Gauge(
    "hsa_mmf_alpha_value",
    "Mean alpha_t gate value from the HSA layer (LTM vs WM balance)",
)

CIRCUIT_BREAKER_STATE = Gauge(
    "storage_circuit_breaker_open",
    "1 when a storage circuit breaker is OPEN, 0 otherwise",
    ["store"],             # "neo4j" | "milvus"
)

LLM_LATENCY = Histogram(
    "llm_call_duration_seconds",
    "Latency of individual LLM inference calls",
    ["model", "operation"],
)

LLM_TOKEN_COUNT = Counter(
    "llm_tokens_total",
    "Estimated tokens processed by LLM calls",
    ["model", "direction"],  # direction: "input" | "output"
)


def start_metrics_server() -> None:
    """Start the Prometheus HTTP scrape endpoint (call once at startup)."""
    try:
        start_http_server(settings.METRICS_PORT)
        logger.info("Prometheus metrics available on port %d", settings.METRICS_PORT)
    except OSError:
        logger.warning("Metrics port %d already in use — skipping", settings.METRICS_PORT)


@contextlib.contextmanager
def track_stage(stage_name: str) -> Generator[None, None, None]:
    """Context manager: measures stage wall-time and records the histogram."""
    start = time.perf_counter()
    try:
        yield
    finally:
        STAGE_LATENCY.labels(stage=stage_name).observe(time.perf_counter() - start)


# ── OpenTelemetry tracing ─────────────────────────────────────────────────────

def _build_tracer():
    """Return an OpenTelemetry tracer, or a no-op object if tracing is off."""
    if not settings.ENABLE_TRACING:
        return _NoOpTracer()

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource

        resource = Resource({"service.name": settings.OTEL_SERVICE_NAME})
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.OTEL_ENDPOINT))
        )
        trace.set_tracer_provider(provider)
        logger.info("OpenTelemetry tracing → %s", settings.OTEL_ENDPOINT)
        return trace.get_tracer(settings.OTEL_SERVICE_NAME)
    except Exception as exc:
        logger.warning("OpenTelemetry setup failed (%s); falling back to no-op", exc)
        return _NoOpTracer()


class _NoOpTracer:
    """Drop-in replacement so call-sites never need to guard on tracing."""

    @contextlib.contextmanager
    def start_as_current_span(self, name: str, **kwargs):  # noqa: ANN001
        yield self

    def set_attribute(self, key: str, value: object) -> None:
        pass


_tracer = None


def get_tracer():
    global _tracer
    if _tracer is None:
        _tracer = _build_tracer()
    return _tracer


# ── Langfuse LLM Observability ────────────────────────────────────────────────

class _NoOpLangfuse:
    """Langfuse stub when SDK not configured — all methods are no-ops."""

    def trace(self, **kwargs):
        return self

    def generation(self, **kwargs):
        return self

    def update(self, **kwargs):
        return self

    def end(self, **kwargs):
        return self

    def flush(self):
        pass


def _build_langfuse():
    """Return a Langfuse client, or no-op if not configured."""
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "")
    host = os.getenv("LANGFUSE_HOST", "http://langfuse.infra.svc.cluster.local:3000")

    if not public_key or not secret_key:
        logger.info("Langfuse not configured (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY missing)")
        return _NoOpLangfuse()

    try:
        from langfuse import Langfuse
        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )
        logger.info("Langfuse LLM observability → %s", host)
        return client
    except Exception as exc:
        logger.warning("Langfuse init failed (%s); LLM calls will not be logged", exc)
        return _NoOpLangfuse()


_langfuse = None


def get_langfuse():
    global _langfuse
    if _langfuse is None:
        _langfuse = _build_langfuse()
    return _langfuse


@contextlib.contextmanager
def track_llm_call(
    name: str,
    prompt: str,
    model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    metadata: dict | None = None,
) -> Generator[dict, None, None]:
    """Context manager that logs an LLM call to both Prometheus and Langfuse.

    Usage:
        with track_llm_call("lcr-reason", prompt=query, model="TinyLlama") as ctx:
            result = llm.invoke(query)
            ctx["output"] = result
            ctx["input_tokens"] = len(query.split())
            ctx["output_tokens"] = len(result.split())
    """
    lf = get_langfuse()
    trace_id = str(uuid.uuid4())
    ctx: dict = {"output": None, "input_tokens": 0, "output_tokens": 0, "trace_id": trace_id}

    generation = None
    start = time.perf_counter()

    try:
        trace = lf.trace(id=trace_id, name=name, metadata=metadata or {})
        generation = trace.generation(
            name=name,
            model=model,
            input=prompt,
        )
    except Exception:
        pass

    try:
        yield ctx
    finally:
        elapsed = time.perf_counter() - start

        LLM_LATENCY.labels(model=model.split("/")[-1], operation=name).observe(elapsed)
        if ctx.get("input_tokens"):
            LLM_TOKEN_COUNT.labels(model=model.split("/")[-1], direction="input").inc(ctx["input_tokens"])
        if ctx.get("output_tokens"):
            LLM_TOKEN_COUNT.labels(model=model.split("/")[-1], direction="output").inc(ctx["output_tokens"])

        try:
            if generation is not None:
                generation.end(
                    output=ctx.get("output"),
                    usage={
                        "input": ctx.get("input_tokens", 0),
                        "output": ctx.get("output_tokens", 0),
                    },
                    metadata={"latency_seconds": round(elapsed, 3)},
                )
                lf.flush()
        except Exception as exc:
            logger.debug("Langfuse end() failed: %s", exc)
